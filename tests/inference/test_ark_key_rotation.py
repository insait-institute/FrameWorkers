"""ArkVideoService multi-account key handling.

Two ARK accounts are configured so booth submits are not stuck behind one
account's ~6-job concurrency ceiling. What must hold:
  * a comma-separated ARK_API_KEY parses into an ordered pool;
  * work spreads across accounts (least-in-flight, not blind round-robin);
  * a burst is submitted immediately and split EVENLY — ARK queues rather
    than refuses work above an account's 并发数, so the goal is equal queue
    depth, not local throttling;
  * a task is polled with the SAME key that created it (it lives in that
    account) — polling on the other key would 404;
  * a failed submit falls through to the remaining keys, and only an
    all-keys failure raises.
"""
from __future__ import annotations

import asyncio

import pytest

from inference.generation.video_generators.service import ArkVideoService

K1 = "ark-aaaaaaaa-1111"
K2 = "ark-bbbbbbbb-2222"


class _Resp:
    def __init__(self, status_code: int, payload=None, text: str = "", content: bytes = b""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text
        self.content = content

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.text)


class _FakeHttp:
    """Records the bearer token used for every call and scripts submit outcomes."""

    # LazyHttpxClientMixin.http rebuilds the client when this is truthy.
    is_closed = False

    def __init__(self, submit_fails_for: set[str] | None = None):
        self.submit_fails_for = submit_fails_for or set()
        self.submits: list[str] = []   # bearer per create-task
        self.polls: list[str] = []     # bearer per poll

    @staticmethod
    def _bearer(headers) -> str:
        return (headers or {}).get("Authorization", "").removeprefix("Bearer ")

    async def post(self, url, json=None, headers=None, timeout=None):
        key = self._bearer(headers)
        self.submits.append(key)
        if key in self.submit_fails_for:
            return _Resp(403, text="AccountOverdueError")
        return _Resp(200, {"id": f"cgt-{key[-4:]}"})

    async def get(self, url, headers=None, timeout=None):
        if "/tasks/" in url:
            self.polls.append(self._bearer(headers))
            return _Resp(200, {"status": "succeeded", "content": {"video_url": "https://x/v.mp4"}})
        return _Resp(200, content=b"MP4BYTES")


def _svc(keys: str, http: _FakeHttp) -> ArkVideoService:
    svc = ArkVideoService(api_key=keys, model="m", base_url="https://ark.test")
    svc.poll_interval = 0.0
    svc._http = http  # LazyHttpxClientMixin hands `self.http` straight back
    return svc


def _gen(svc: ArkVideoService, shot: str):
    return asyncio.run(
        svc.generate_clip(shot_id=shot, keyframe_images=[], prompt="p", duration_sec=4)
    )


def test_parse_keys_splits_and_trims():
    assert ArkVideoService._parse_keys(f" {K1} , {K2} ") == [K1, K2]
    assert ArkVideoService._parse_keys(f"{K1}\n{K2}") == [K1, K2]
    assert ArkVideoService._parse_keys(K1) == [K1]
    assert ArkVideoService._parse_keys("  ") == []


def test_single_key_is_unchanged():
    http = _FakeHttp()
    svc = _svc(K1, http)
    _gen(svc, "sh_001")
    _gen(svc, "sh_002")
    assert http.submits == [K1, K1]
    assert http.polls == [K1, K1]


def test_consecutive_calls_spread_across_keys():
    """Sequential calls alternate: each finishes before the next starts, so
    in-flight is 0/0 every time and the rotating tie-break decides."""
    http = _FakeHttp()
    svc = _svc(f"{K1},{K2}", http)
    for i in range(4):
        _gen(svc, f"sh_00{i}")
    assert http.submits == [K1, K2, K1, K2]


def test_burst_is_split_evenly_and_submitted_at_once():
    """Twelve concurrent jobs over 2 accounts: 6 each, and all twelve are
    submitted straight away — nothing is held back locally, because ARK
    queues over-cap work instead of refusing it."""
    submitted_before_any_finished = []

    class _SlowHttp(_FakeHttp):
        async def post(self, url, json=None, headers=None, timeout=None):
            r = await super().post(url, json=json, headers=headers, timeout=timeout)
            submitted_before_any_finished.append(len(self.polls))
            return r

    http = _SlowHttp()
    svc = _svc(f"{K1},{K2}", http)
    svc.poll_interval = 0.02       # long enough that all 12 submit first

    async def run_all():
        await asyncio.gather(*(
            svc.generate_clip(shot_id=f"sh_{i:03d}", keyframe_images=[],
                              prompt="p", duration_sec=4)
            for i in range(12)
        ))

    asyncio.run(run_all())
    assert len(http.submits) == 12
    assert http.submits.count(K1) == 6, http.submits
    assert http.submits.count(K2) == 6, http.submits
    # every submit happened before the first poll completed → no local throttle
    assert submitted_before_any_finished == [0] * 12
    assert svc._inflight == [0, 0]


def test_busy_key_is_skipped_for_an_idle_one():
    """A key already at work loses to an idle one, even when the rotating
    tie-break would have picked it."""
    http = _FakeHttp()
    svc = _svc(f"{K1},{K2}", http)
    svc._inflight[0] = 3          # K1 saturated
    idx = svc._pick_key(set())
    assert svc._api_keys[idx] == K2


def test_poll_uses_the_key_that_submitted():
    """The second call submits on K2, so it must poll on K2 — a task created in
    one account is invisible to the other."""
    http = _FakeHttp()
    svc = _svc(f"{K1},{K2}", http)
    _gen(svc, "sh_001")
    _gen(svc, "sh_002")
    assert http.polls == [K1, K2]


def test_submit_falls_over_to_the_other_key():
    http = _FakeHttp(submit_fails_for={K1})
    svc = _svc(f"{K1},{K2}", http)
    res = _gen(svc, "sh_001")
    assert http.submits == [K1, K2]      # tried the dead one, then the live one
    assert svc._inflight == [0, 0]       # the dead key's slot was given back
    assert http.polls == [K2]            # polled where the task actually exists
    assert res.bytes == b"MP4BYTES"


def test_raises_only_when_every_key_fails():
    http = _FakeHttp(submit_fails_for={K1, K2})
    svc = _svc(f"{K1},{K2}", http)
    with pytest.raises(RuntimeError, match="all 2 key"):
        _gen(svc, "sh_001")
    assert http.submits == [K1, K2]


def test_empty_key_list_is_rejected():
    with pytest.raises(RuntimeError, match="ARK_API_KEY"):
        ArkVideoService(api_key="   ")


# --- The privacy screen is stochastic, so it is retried, not surrendered to ---
# Measured 2026-09-11: one refused sheet was accepted on the 5th submit, another
# on the 12th, a third still refused at 12 — so per-attempt acceptance runs about
# 8-20%. A refusal is rejected at submit and bills nothing, while giving up loses
# the whole film: run b36f0b64 lost sh_004 after the generic 3 attempts and the
# visitor got nothing.

def test_privacy_refusals_are_recognised_by_their_error_code():
    from inference.generation.video_generators.service import _is_privacy_refusal

    assert _is_privacy_refusal(
        'HTTP 400: {"error":{"code":"InputImageSensitiveContentDetected.'
        'PrivacyInformation","message":"...may contain real person"}}'
    )
    # Matched on the code, not the prose — the message is localised and has
    # changed wording before.
    assert _is_privacy_refusal("inputimagesensitivecontentdetected")


def test_other_failures_are_not_treated_as_the_privacy_screen():
    """An overdue account or a rate limit must NOT spin 40 times."""
    from inference.generation.video_generators.service import _is_privacy_refusal

    assert not _is_privacy_refusal("HTTP 429 rate limited")
    assert not _is_privacy_refusal("HTTP 403 AccountOverdueError")
    assert not _is_privacy_refusal("HTTP 401 unauthorized")
    assert not _is_privacy_refusal("")


def test_the_retry_budget_is_separate_from_the_generic_asset_budget(monkeypatch):
    """DEFAULT_ASSET_RETRIES also covers slow and expensive failure modes, which
    must not be spun 40 times; this one is free and instant, so it can be."""
    from agents.base_agent import DEFAULT_ASSET_RETRIES
    from inference.generation.video_generators.service import ArkVideoService

    monkeypatch.setenv("ARK_API_KEY", "ark-test-key")
    assert ArkVideoService().privacy_retries > DEFAULT_ASSET_RETRIES
    monkeypatch.setenv("ARK_PRIVACY_REFUSAL_RETRIES", "7")
    assert ArkVideoService().privacy_retries == 7


def test_a_submit_timeout_is_named_rather_than_empty():
    """httpx timeout exceptions carry an EMPTY message, so a transport error on
    create-task used to reach the director as failed_error="" — nothing for the
    replanner to reason about, and the shot was lost outright rather than being
    retried on the other account. Observed 2026-09-11: a probe died at 61s (the
    60s POST timeout) with str(exc) == "".
    """
    import inspect

    import httpx

    from inference.generation.video_generators.service import ArkVideoService

    assert str(httpx.ReadTimeout("")) == "", "premise: httpx timeouts are message-less"
    src = inspect.getsource(ArkVideoService.generate_clip)
    # The POST is guarded, the error is given a name, and the loop rotates on.
    assert "create-task transport error" in src
    assert "no message — a timeout" in src
