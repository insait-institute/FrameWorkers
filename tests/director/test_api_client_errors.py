"""The backend's own error text must reach the director, not just the HTTP status.

The assistant answers an agent failure with HTTP 404 plus a JSON body carrying the
real reason. ``BackendAPIClient._request`` used to log that body and re-raise the
bare ``requests`` error, so ``failed_error`` — the string the replanner reads —
said only "404 Client Error: NOT FOUND". Two failures followed: the replanner
called a content refusal transient and re-ran the identical step until its budget
was gone, and REPLAN_TAIL_SYSTEM's ``[upstream_input_rejected]`` protocol, which
prefix-matches the error string, could never fire.
"""
from __future__ import annotations

import json

import pytest
import requests

from director_agent.api_client import BackendAPIClient, BackendAPIError


def _client(body: str | None, status: int = 404) -> BackendAPIClient:
    c = BackendAPIClient.__new__(BackendAPIClient)
    c.base_url = "http://backend"
    c.timeout = 5

    class Resp:
        status_code = status
        text = body or ""

        def json(self):
            return json.loads(self.text)

        def raise_for_status(self):
            err = requests.exceptions.HTTPError(
                f"{status} Client Error: NOT FOUND for url: http://backend/x"
            )
            err.response = self
            raise err

    class Session:
        headers: dict = {}

        def request(self, **_kw):
            return Resp()

    c.session = Session()
    return c


def _raise(body, status=404):
    with pytest.raises(Exception) as ei:
        _client(body, status)._request("POST", "/api/assistant/execute", {})
    return ei.value


def test_backend_error_text_leads_the_message():
    exc = _raise(json.dumps({"error": "chat_json: model returned empty content (after 4 attempts)"}))
    assert isinstance(exc, BackendAPIError)
    assert str(exc).startswith("chat_json: model returned empty content")
    assert "404" not in str(exc).split("(via")[0]


def test_upstream_rejection_protocol_can_prefix_match():
    # REPLAN_TAIL_SYSTEM keys off the error STARTING WITH this marker.
    exc = _raise(json.dumps({"error": "[upstream_input_rejected] reason=x; missing=[story]"}))
    assert str(exc).startswith("[upstream_input_rejected]")


def test_http_context_is_kept_for_debugging():
    exc = _raise(json.dumps({"error": "boom"}))
    assert "POST /api/assistant/execute" in str(exc)


@pytest.mark.parametrize("body", [None, "", "not json at all", json.dumps({"detail": "no error key"})])
def test_falls_back_to_the_raw_http_error_without_a_usable_body(body):
    exc = _raise(body)
    assert isinstance(exc, requests.exceptions.HTTPError)
