"""Upfront planner + replanner built on ``inference.clients.LLMClient.chat_json``.

``LlmSubAgentPlanner.plan_pipeline_upfront`` returns a list of
:class:`PlanStepSpec` (one ``{agent_id, intent}`` per planned step) — the director
then batch-writes them into the Plan Stack.

``merge_session_goal`` retains its prior shape; planner/replanner use JSON mode.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .config import (
    DIRECTOR_MEMORY_MODEL,
    DIRECTOR_ROUTING_MODEL,
    MAX_PIPELINE_STEPS,
)
from . import prompts

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int, *, lo: int, hi: int) -> int:
    try:
        n = int(os.getenv(name, str(default)).strip())
        return max(lo, min(n, hi))
    except ValueError:
        return default


_ROUTING_CHAT_JSON_MAX_TOKENS = _env_int(
    "DIRECTOR_ROUTING_CHAT_JSON_MAX_TOKENS", 32768, lo=256, hi=256_000
)
# After the routing model fails once, planning calls go straight to the
# fallback model for this long before the router is tried again. Bounds the
# cost of a wedged router to ONE client timeout per window — the planner's own
# 3-attempt loop would otherwise pay that timeout three times per plan.
_ROUTER_FALLBACK_COOLDOWN_SECONDS = _env_int(
    "DIRECTOR_ROUTER_FALLBACK_COOLDOWN", 120, lo=0, hi=3600
)


@dataclass(frozen=True)
class PlanStepSpec:
    """One step the planner wants on the Plan Stack.

    ``agent_id`` must be a registered sub-agent id; ``intent`` is a short
    natural-language description of what this step should do. The director
    stores ``{agent_id, intent}`` on ``PlanStep.description`` so subsequent
    stack reads can recover both without a separate lookup.
    """

    agent_id: str
    intent: str = ""


@dataclass(frozen=True)
class ReplanDecision:
    """Output of ``replan_on_failure``.

    ``new_tail`` holds the replacement for the PENDING tail. When empty, the
    director has no actionable tail and simply advances past the failed step.
    """

    new_tail: List[PlanStepSpec] = field(default_factory=list)
    rationale: str = ""


# --- Cinematic-chain visibility gating (M3) --------------------------------
# The classic story chain (StoryAgent→ScreenplayAgent→KeyFrameAgent→VideoAgent)
# and the new cinematic chain (7 story brains → KeyframeSheetAgent →
# ShotPromptAgent → ClipAgent) are MUTUALLY EXCLUSIVE in the planner's catalog,
# so the router never sees two story / keyframe / video producers at once.
#   FW_CINE_CHAIN=new (default)     → hide the classic story chain
#   FW_CINE_CHAIN=classic           → hide the new cinematic chain (legacy fallback)
# M4 soft cutover (2026-06-16): default flipped classic→new. The new chain is
# verified end-to-end through the real Assistant/InputResolver (Mock media +
# Gemini); the old chain stays in the tree as an env-reversible fallback until
# real-media render is funded + verified and the hard-delete pass runs.
_CLASSIC_CHAIN_IDS = frozenset({
    "StoryAgent", "ScreenplayAgent", "KeyFrameAgent", "VideoAgent",
})
_CINE_CHAIN_IDS = frozenset({
    "NarrativeAgent", "TravelogueAgent", "ExplainerAgent", "NewsBroadcastAgent",
    "AdvertisementAgent", "AdaptationAgent",
    # ComedyAgent retired from the registry (agents/__init__.py) — no longer a
    # registered cine brain, so nothing to hide here.
    "KeyframeSheetAgent", "ShotPromptAgent", "ClipAgent",
})


def _hidden_chain_ids() -> frozenset:
    """Agent ids to hide from the planner catalog for the active chain mode."""
    mode = os.getenv("FW_CINE_CHAIN", "new").strip().lower()
    return _CLASSIC_CHAIN_IDS if mode == "new" else _CINE_CHAIN_IDS


def _agents_catalog_for_prompt(agents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    hidden = _hidden_chain_ids()
    out: List[Dict[str, Any]] = []
    for a in agents:
        if not isinstance(a, dict):
            continue
        aid = str(a.get("id") or "").strip()
        if not aid or aid in hidden:
            continue
        out.append({"id": aid, "description": str(a.get("description") or "")})
    return out


def _allowed_ids(agents: List[Dict[str, Any]]) -> List[str]:
    return [x["id"] for x in _agents_catalog_for_prompt(agents)]


def _memory_blob(memory: List[Dict[str, Any]]) -> str:
    return json.dumps(memory or [], ensure_ascii=False, default=str)


def _attachments_blob(uploads: List[Dict[str, Any]]) -> str:
    """One line per file the user attached: name + mime, nothing else.

    The planner had no way of knowing what arrived — it planned from the
    message text alone. A file the sentence does not mention got no intake
    step, and an un-intaken upload is visible to nobody for the rest of the
    run (it stays at scope=raw_pending). Live on topic 44: the music bed was
    uploaded, the brief said only "cut it on the beat of the music", and the
    plan came back without an audio intake at all.
    """
    rows = []
    for u in uploads or []:
        name = str(u.get("filename") or "").strip()
        mime = str(u.get("mime") or "").strip() or "unknown"
        if name:
            rows.append(f"  - {name} ({mime})")
    return "\n".join(rows)


class LlmSubAgentPlanner:
    """LiteLLM via ``inference.clients.LLMClient`` — merge + upfront plan + replan."""

    def __init__(
        self,
        model: Optional[str] = None,
        llm_client: Any = None,
        *,
        schema_variant: str = "with_rationale",
        chat_extra_body: Optional[Dict[str, Any]] = None,
    ) -> None:
        raw = (model or DIRECTOR_ROUTING_MODEL or DIRECTOR_MEMORY_MODEL or "").strip()
        self._model = raw or "gpt-3.5-turbo"
        # Where a planning call goes when the routing model's call fails (router
        # LoRA dead, or queued past its client timeout — it serves one request
        # at a time). Same bare CORE prompt, only the model changes; the known
        # cost is Gemini's routing-accuracy gap on plain briefs. Equal to the
        # routing model when no LoRA is configured, i.e. no fallback needed.
        self._fallback_model = (DIRECTOR_MEMORY_MODEL or "").strip() or self._model
        self._router_down_until = 0.0
        self._llm = llm_client
        # The routing prompt is always the bare CORE (task + schema + rules +
        # full agent catalog). The scaffold layers and their toggles were
        # removed from this release — see the note in prompts.py.
        # schema_variant="no_rationale" uses the CORE variant whose output
        # schema drops rationale/intent (matches the LoRA *_no_rationale
        # training prompt byte-for-byte).
        if schema_variant == "no_rationale":
            self._core = prompts.PLAN_UPFRONT_CORE_NO_RATIONALE
        else:
            self._core = prompts.PLAN_UPFRONT_CORE
        self._chat_extra_body: Optional[Dict[str, Any]] = (
            dict(chat_extra_body) if chat_extra_body else None
        )

    # ------------------------------------------------------------------
    # LLM client plumbing
    # ------------------------------------------------------------------

    def _client(self):
        if self._llm is not None:
            return self._llm
        try:
            from inference.clients import LLMClient
        except ImportError as exc:
            raise ImportError(
                "Router requires the `inference` package on PYTHONPATH "
                "(run from repo root or install merged requirements.txt)."
            ) from exc
        self._llm = LLMClient()
        return self._llm

    def _complete_json_dict(
        self,
        system: str,
        user: str,
        *,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        import asyncio

        return asyncio.run(
            self._acomplete_json_dict(system, user, max_tokens=max_tokens)
        )

    async def _acomplete_json_dict(
        self,
        system: str,
        user: str,
        *,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Async leaf — drives chat_json directly so callers under
        asyncio.gather share one event loop (avoids cross-loop Future bug
        that ThreadPoolExecutor + asyncio.run hits with google.genai SDK).
        """
        client = self._client()
        chat_json_fn = getattr(client, "chat_json", None)
        if not callable(chat_json_fn):
            raise TypeError(
                "director_agent routing requires an LLM client with async chat_json(...) "
                "(e.g. inference.clients.LLMClient)."
            )
        cap = _ROUTING_CHAT_JSON_MAX_TOKENS if max_tokens is None else max_tokens

        async def _call(
            model: str,
            *,
            max_tokens: Optional[int],
            extra_body: Optional[Dict[str, Any]],
        ) -> Dict[str, Any]:
            kwargs: Dict[str, Any] = dict(
                system_prompt=system,
                user_prompt=user,
                model=model,
                max_tokens=max_tokens,
            )
            if extra_body:
                kwargs["extra_body"] = extra_body
            out = await chat_json_fn(**kwargs)
            if not isinstance(out, dict):
                raise ValueError(f"chat_json returned non-dict: {type(out)}")
            return out

        if self._fallback_model == self._model:
            return await _call(self._model, max_tokens=cap, extra_body=self._chat_extra_body)

        if time.monotonic() >= self._router_down_until:
            try:
                return await _call(
                    self._model, max_tokens=cap, extra_body=self._chat_extra_body
                )
            except Exception as exc:  # noqa: BLE001 — any router failure → fallback
                self._router_down_until = (
                    time.monotonic() + _ROUTER_FALLBACK_COOLDOWN_SECONDS
                )
                logger.warning(
                    "routing model %r failed (%s: %s) — redoing this call on %r; "
                    "router skipped for the next %ds",
                    self._model, type(exc).__name__, str(exc)[:200],
                    self._fallback_model, _ROUTER_FALLBACK_COOLDOWN_SECONDS,
                )
        else:
            logger.info(
                "routing model %r in fallback cooldown — planning on %r",
                self._model, self._fallback_model,
            )
        # No token cap and no router-specific extra_body on the fallback leg: the
        # cap the dispatcher sets for the LoRA (1024, its eval budget) would be
        # eaten by a Gemini thinking model's thoughts and the JSON never arrives.
        return await _call(self._fallback_model, max_tokens=None, extra_body=None)

    # ------------------------------------------------------------------
    # merge_session_goal
    # ------------------------------------------------------------------

    def merge_session_goal(
        self,
        *,
        latest_user_message: str,
        stack_memory: List[Dict[str, Any]],
        prior_user_chat_lines: Optional[List[str]] = None,
    ) -> str:
        """Merge prior context + latest line into one string; no prior → return latest."""
        line = (latest_user_message or "").strip()
        if not line:
            return ""
        prior = [p.strip() for p in (prior_user_chat_lines or []) if isinstance(p, str) and p.strip()]
        if not stack_memory and not prior:
            return line

        user = prompts.build_merge_user_prompt(
            prior_user_lines=prior,
            latest_line=line,
            mem_blob=_memory_blob(stack_memory),
        )
        try:
            data = self._complete_json_dict(prompts.MERGE_SESSION_GOAL_SYSTEM, user)
        except Exception as exc:
            logger.error("merge_session_goal LLM failed: %s", exc)
            return line
        if not isinstance(data, dict):
            return line
        merged = data.get("merged_goal")
        if not isinstance(merged, str) or not merged.strip():
            return line
        return merged.strip()

    # ------------------------------------------------------------------
    # Upfront planner
    # ------------------------------------------------------------------

    def plan_pipeline_upfront(
        self,
        *,
        user_goal: str,
        available_agents: List[Dict[str, Any]],
        stack_memory: Optional[List[Dict[str, Any]]] = None,
        max_steps: int = MAX_PIPELINE_STEPS,
        pending_uploads: Optional[List[Dict[str, Any]]] = None,
    ) -> List[PlanStepSpec]:
        """Sync wrapper around :meth:`aplan_pipeline_upfront`.

        Returns ``[]`` on LLM / validation failure (caller should fall back or
        log-and-stop; director posts a chat error on empty plan).
        """
        import asyncio

        return asyncio.run(
            self.aplan_pipeline_upfront(
                user_goal=user_goal,
                available_agents=available_agents,
                stack_memory=stack_memory,
                max_steps=max_steps,
                pending_uploads=pending_uploads,
            )
        )

    async def aplan_pipeline_upfront(
        self,
        *,
        user_goal: str,
        available_agents: List[Dict[str, Any]],
        stack_memory: Optional[List[Dict[str, Any]]] = None,
        max_steps: int = MAX_PIPELINE_STEPS,
        pending_uploads: Optional[List[Dict[str, Any]]] = None,
    ) -> List[PlanStepSpec]:
        """Plan the full pipeline ONCE for this user turn.

        Async canonical implementation. Use directly under ``asyncio.gather``
        / ``Semaphore`` for concurrent eval (single event loop avoids the
        cross-loop Future bug that ThreadPoolExecutor + ``asyncio.run`` hits
        with google.genai's async client). Sync callers go through
        :meth:`plan_pipeline_upfront`.

        ``pending_uploads``: the files the user attached (``{filename, mime}``
        rows). Pass the real list — an EMPTY list when nothing was attached —
        so the intake/upload invariant can be checked; ``None`` means
        "unknown" and skips that check.
        """
        allowed = _allowed_ids(available_agents)
        if not allowed:
            return []
        catalog = _agents_catalog_for_prompt(available_agents)
        system = prompts.build_plan_system_prompt(
            core=self._core,
            allowed=allowed,
            catalog=catalog,
            max_plan_steps=max_steps,
        )
        user = prompts.build_plan_user_prompt(
            user_goal=user_goal,
            mem_blob=_memory_blob(stack_memory or []),
            attachments_blob=_attachments_blob(pending_uploads or []),
        )
        # Unified retry budget covering BOTH failure modes:
        #   (a) LLM samples `{"plan":[]}` despite the "never empty" prompt rule
        #   (b) LLM emits malformed JSON (missing `}` between array elements is a
        #       known gemini-2.5-flash flake under json_object mode), causing
        #       chat_json to raise ValueError. Earlier code returned [] on the
        #       initial exception without ever entering the retry loop.
        plan: List[PlanStepSpec] = []
        last_data: Dict[str, Any] = {}
        attempts = 3
        for attempt in range(attempts):
            try:
                data = await self._acomplete_json_dict(system, user)
                last_data = data
                plan = _parse_plan(data, allowed, max_steps=max_steps)
            except Exception as exc:
                logger.error(
                    "aplan_pipeline_upfront attempt %d/%d failed: %s",
                    attempt + 1, attempts, exc,
                )
                plan = []
            if plan:
                violations = _plan_invariant_violations(plan, pending_uploads, allowed)
                if violations and attempt + 1 < attempts:
                    logger.warning(
                        "aplan_pipeline_upfront attempt %d/%d rejected — %s; retrying",
                        attempt + 1, attempts, "; ".join(violations),
                    )
                    plan = []
                elif violations:
                    plan = _repair_plan_invariants(plan, allowed, violations, pending_uploads)
            if plan:
                break
            if attempt + 1 < attempts:
                logger.warning(
                    "aplan_pipeline_upfront attempt %d/%d empty/failed, retrying",
                    attempt + 1, attempts,
                )
        try:
            from inference import trace as _fw_trace
            _fw_trace.dump_director_plan(
                {
                    "user_goal": user_goal,
                    "stack_memory": stack_memory or [],
                    "system_prompt": system,
                    "user_prompt": user,
                    "planner_raw_output": last_data,
                    "rationale": (
                        last_data.get("rationale")
                        if isinstance(last_data, dict)
                        else ""
                    ),
                    "parsed_plan": [
                        {"agent_id": s.agent_id, "intent": s.intent} for s in plan
                    ],
                }
            )
        except Exception:
            pass
        return plan

    # ------------------------------------------------------------------
    # Replanner
    # ------------------------------------------------------------------

    def replan_on_failure(
        self,
        *,
        user_goal: str,
        available_agents: List[Dict[str, Any]],
        failed_step: Dict[str, Any],
        pending_tail: List[Dict[str, Any]],
        completed_tail: List[Dict[str, Any]],
        max_steps: int = MAX_PIPELINE_STEPS,
    ) -> ReplanDecision:
        """Produce a replacement tail for a failed step.

        Internally retries up to 3 times to absorb transient LLM noise
        (network errors, malformed JSON, empty plan samples) — matching the
        ``aplan_pipeline_upfront`` pattern. After exhausting these internal
        retries the method returns an empty ``new_tail`` and the director
        halts the pipeline (skip-on-failure was retired in favor of explicit
        halt). Director-level ``MAX_REPLAN_ROUNDS`` caps how many *logical*
        replan rounds a single user turn may consume.
        """
        allowed = _allowed_ids(available_agents)
        if not allowed:
            return ReplanDecision(rationale="empty catalog")
        catalog = _agents_catalog_for_prompt(available_agents)
        user = prompts.build_replan_user_prompt(
            allowed=allowed,
            catalog=catalog,
            user_goal=user_goal,
            failed_step_blob=_memory_blob([failed_step]),
            pending_tail_blob=_memory_blob(pending_tail),
            completed_blob=_memory_blob(completed_tail),
        )
        last_rationale = "replan exhausted internal retries"
        attempts = 3
        for attempt in range(attempts):
            try:
                data = self._complete_json_dict(prompts.REPLAN_TAIL_SYSTEM, user)
            except Exception as exc:
                logger.error(
                    "replan_on_failure attempt %d/%d LLM failed: %s",
                    attempt + 1, attempts, exc,
                )
                last_rationale = f"replan LLM error: {exc}"
                continue
            if not isinstance(data, dict):
                last_rationale = "non-object replan JSON"
                logger.warning(
                    "replan_on_failure attempt %d/%d returned non-object",
                    attempt + 1, attempts,
                )
                continue
            new_tail = _parse_plan(data, allowed, max_steps=max_steps)
            rationale = str(data.get("rationale") or "").strip()
            # Uploads are unknown here (and already intaken by now) — rule 4 is skipped.
            violations = _plan_invariant_violations(new_tail, None, allowed) if new_tail else []
            if violations and attempt + 1 < attempts:
                logger.warning(
                    "replan_on_failure attempt %d/%d rejected — %s; retrying",
                    attempt + 1, attempts, "; ".join(violations),
                )
                last_rationale = "; ".join(violations)
                continue
            if violations:
                new_tail = _repair_plan_invariants(new_tail, allowed, violations)
            if new_tail:
                return ReplanDecision(new_tail=new_tail, rationale=rationale)
            last_rationale = rationale or "replan produced empty plan"
            if attempt + 1 < attempts:
                logger.warning(
                    "replan_on_failure attempt %d/%d empty plan, retrying",
                    attempt + 1, attempts,
                )
        return ReplanDecision(rationale=last_rationale)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Structural invariants, enforced in CODE rather than pleaded for in the prompt
# (so they hold for the LoRA and Gemini alike and never touch the LoRA's bare
# CORE prompt). Each is a framework fact the catalog already states, not a
# routing preference — the router is free to pick agents; these only reject /
# repair plans that cannot execute as intended:
#
#   1. A plan that produces a visual track must END with CompositorAgent - the
#      step that turns it into the file the visitor watches. That covers
#      ClipAgent and VideoExtendAgent, and equally IllustrationAgent, whose
#      stills are only a slideshow once composited (146/146 training chains and
#      45/45 eval ground-truth chains containing it end at CompositorAgent), and
#      the classic chain's VideoAgent. Gemini-routed booth plans dropped the
#      compositor in 2 of 34 runs (2026-09).
#   2. CompositorAgent, when present, is the final step. Gemini occasionally
#      emits "... CompositorAgent > UpscaleAgent" (upscaling the final cut after
#      it was declared final) — 2 of 130 on the hard routing set (2026-09-09).
#   3. VoiceoverAgent must be followed by AudioMixAgent: the catalog says the
#      voice-over "feed[s] the audio-mix and compositor steps" and AudioMixAgent
#      is what merges the narrator wav with the clips' baked audio. Without it
#      the film is wordless or loses its foley. Gemini skipped the mix in 10 of
#      236 clean / 6 of 130 hard routing cases (2026-09-09).
#   4. Uploads and intake steps agree: every attached image / video / audio has
#      its Intake step (an un-intaken upload stays invisible for the whole run),
#      and no Intake step is planned for a kind of file nobody attached (that
#      step FAILs at execution — seen live on the 2026-09-03 "rate probe" runs,
#      which planned IntakeVideoAgent with nothing uploaded). Checked only when
#      the caller knows the uploads (upfront planning); replan skips it.
#   5. A creative head implies its render tail. A story brain's output is an
#      INTERMEDIATE planning artifact ("Shot-rich story: 3 shot(s) - drives
#      keyframe/storyboard/audio"), so a plan that stops at one leaves the user
#      holding a JSON file, not a film. This is not a booth preference: across
#      the 1475-sample v5 training set and all 458 v5 eval ground-truth chains,
#      ZERO chains terminate at a story brain, ZERO contain a cine brain without
#      ClipAgent, and ZERO contain NarrationAgent without Illustration+Narrator.
#      Gemini truncates exactly this way on thin briefs - a bare noun ("a dog",
#      "yi zhi mao") or a greeting routed to a lone NarrativeAgent in 11 of the
#      2026-09-09 booth probe submissions, every one of which shipped no video.
#      A booth-side prompt prefix ("Make a short film: ...") also fixes it, but
#      it leaks onto the projector, contaminates the [creative_brief] artifact
#      every content agent reads, and overrides stated intent on uploads (an
#      "illustrated audiobook from my voice memo" became a cine chain, 3/3).
#      The invariant has none of those costs and is prompt-free.
#   6. A plan must do something with what was uploaded. A plan whose every step
#      merely INGESTS - registers a file (Intake*), folds it into the brief
#      (BriefEnricher), or turns it into text (Transcription / Translation) -
#      hands the visitor nothing: the material is in the workspace and no step
#      ever renders it. Across the v5 training set and all v5 eval ground truth,
#      ZERO chains consist solely of ingest steps. Gemini answers this way when a
#      visitor attaches a file and types something that is not a task ("好看吗"
#      next to a photo, "这个" next to a clip) - 17 of 246 held-out booth samples,
#      all of them upload cases. The repair appends the most conservative head
#      the corpus uses for that upload kind and lets rule 5 finish the tail.
#      NOT triggered by a plan ending at VideoAnalysisAgent: analysis IS a
#      deliverable there and a corpus-valid terminal (28 training + 4 GT chains).
#      Upfront planning only - a replan TAIL is legitimately a fragment.
#
# Flow: the first attempts REJECT a violating plan and re-sample; the last
# attempt REPAIRS it and logs a warning (a logged repair, never a silent fix).
# Demo-first: a repaired plan beats a failed film.
_VIDEO_PRODUCERS = frozenset({
    "ClipAgent", "VideoExtendAgent",
    # The illustrated chain's stills are a video only after compositing.
    "IllustrationAgent",
    # Classic chain (FW_CINE_CHAIN=classic).
    "VideoAgent",
})
_TERMINAL_AGENT = "CompositorAgent"
_VOICEOVER_AGENT = "VoiceoverAgent"
# Rule 7 — the booth floor is loud enough that the spoken track cannot be heard
# at all, so a film without burned-in captions delivers only half of itself.
# CompositorAgent already burns them (compositor_service: "FFmpeg-based
# video+audio mux with subtitle burn-in", subtitle_tracks label, per-track
# style) — nothing upstream was ever producing the cues, so it burned none.
# TranscriptionAgent is the source: it takes the assembled clip and returns
# timestamped segments, which is what the compositor's subtitle_tracks label
# asks for, and it reads what was ACTUALLY said rather than what the story
# planned (Seedance's delivery drifts from the panel's time_range).
_TRANSCRIPTION_AGENT = "TranscriptionAgent"
_AUDIO_MIX_AGENT = "AudioMixAgent"
# Creative head -> the ordered render tail its output exists to feed (rule 5).
# Keys are the heads whose artifact is a planning document, not a deliverable.
_CINE_BRAINS = frozenset({
    "NarrativeAgent", "TravelogueAgent", "ExplainerAgent",
    "NewsBroadcastAgent", "AdvertisementAgent", "AdaptationAgent",
    # classic chain (registered only under FW_CINE_CHAIN=classic)
    "StoryAgent",
})
_CINE_TAIL = ("KeyframeSheetAgent", "ShotPromptAgent", "ClipAgent")
_CLASSIC_TAIL = ("ScreenplayAgent", "KeyFrameAgent", "VideoAgent")
_ILLUSTRATED_HEAD = "NarrationAgent"
_ILLUSTRATED_TAIL = ("IllustrationAgent", "NarratorAgent")
# Steps that only ingest material - none of them produces a deliverable (rule 6).
_INGEST_ONLY = frozenset({
    "IntakeImageAgent", "IntakeVideoAgent", "IntakeAudioAgent",
    "BriefEnricherAgent", "TranscriptionAgent", "TranslationAgent",
})
# The most conservative complete treatment of a bare upload, by kind, using the
# shape the training corpus actually uses. Each entry is (prerequisite, head);
# rule 5 then appends the head's render tail and rule 1 the compositor.
#   audio -> the audiobook shape  IntakeAudio > Transcription > Narration > ...
#   image -> the img-brief shape  IntakeImage > BriefEnricher > Narrative > ...
#   video -> the highlight shape  IntakeVideo > VideoAnalysis > Highlight
# Audio outranks image (the corpus pairs a photo WITH a recording as an
# illustrated audiobook, not as a cine short).
_BARE_UPLOAD_TREATMENT = (
    ("audio", ("TranscriptionAgent", "NarrationAgent")),
    ("image", ("BriefEnricherAgent", "NarrativeAgent")),
    ("video", ("VideoAnalysisAgent", "HighlightAgent")),
)


def _render_tail_for(head: str, allowed_set: Optional[set]) -> tuple:
    """The ordered tail that ``head``'s planning artifact exists to feed."""
    if head == _ILLUSTRATED_HEAD:
        return _ILLUSTRATED_TAIL
    if head == "StoryAgent":
        return _CLASSIC_TAIL
    # Cine brains feed the new chain; fall back to the classic tail only when the
    # catalog is known AND lacks the new one (FW_CINE_CHAIN=classic hides
    # KeyframeSheetAgent). An unknown catalog means the FW_CINE_CHAIN=new default.
    if allowed_set is None or _CINE_TAIL[0] in allowed_set:
        return _CINE_TAIL
    return _CLASSIC_TAIL
# mime top-level type -> the intake agent that registers that kind of upload.
_INTAKE_BY_KIND = {
    "image": "IntakeImageAgent",
    "video": "IntakeVideoAgent",
    "audio": "IntakeAudioAgent",
}
_KIND_BY_INTAKE = {v: k for k, v in _INTAKE_BY_KIND.items()}


def _upload_kinds(pending_uploads: Optional[List[Dict[str, Any]]]) -> set:
    """Top-level mime kinds ({'image','video','audio'}) among the attachments."""
    kinds: set = set()
    for u in pending_uploads or []:
        mime = str((u or {}).get("mime") or "").strip().lower()
        kind = mime.split("/", 1)[0]
        if kind in _INTAKE_BY_KIND:
            kinds.add(kind)
    return kinds


def _plan_invariant_violations(
    plan: List[PlanStepSpec],
    pending_uploads: Optional[List[Dict[str, Any]]] = None,
    allowed: Optional[List[str]] = None,
) -> List[str]:
    """Every structural rule the plan breaks (empty list = plan is sound).

    ``pending_uploads=None`` means "uploads unknown" (replan) and skips rule 4;
    pass an empty list when it is known that nothing was attached. ``allowed``
    is the catalog, used by rule 5 to pick the render tail that is actually
    registered under the active ``FW_CINE_CHAIN`` mode.
    """
    ids = [s.agent_id for s in plan]
    out: List[str] = []
    producers = [a for a in ids if a in _VIDEO_PRODUCERS]
    if producers and _TERMINAL_AGENT not in ids:
        out.append(
            f"plan renders video ({', '.join(producers)}) but has no "
            f"{_TERMINAL_AGENT}: {ids}"
        )
    elif _TERMINAL_AGENT in ids and ids[-1] != _TERMINAL_AGENT:
        out.append(f"{_TERMINAL_AGENT} is not the final step: {ids}")
    if _VOICEOVER_AGENT in ids and _AUDIO_MIX_AGENT not in ids:
        out.append(f"{_VOICEOVER_AGENT} without {_AUDIO_MIX_AGENT}: {ids}")
    if (producers or _TERMINAL_AGENT in ids) and _TRANSCRIPTION_AGENT not in ids:
        out.append(
            f"plan delivers a film with no {_TRANSCRIPTION_AGENT}, so "
            f"{_TERMINAL_AGENT} has no cues to burn and the dialogue is lost "
            f"wherever the room is loud: {ids}"
        )
    if pending_uploads is not None:
        kinds = _upload_kinds(pending_uploads)
        intaken = {_KIND_BY_INTAKE[a] for a in ids if a in _KIND_BY_INTAKE}
        for k in sorted(kinds - intaken):
            out.append(f"{k} upload attached but {_INTAKE_BY_KIND[k]} not planned: {ids}")
        for k in sorted(intaken - kinds):
            out.append(f"{_INTAKE_BY_KIND[k]} planned but no {k} upload attached: {ids}")
    allowed_set = set(allowed) if allowed else None
    for head in ids:
        if head not in _CINE_BRAINS and head != _ILLUSTRATED_HEAD:
            continue
        missing = [a for a in _render_tail_for(head, allowed_set) if a not in ids]
        if missing:
            out.append(
                f"{head} without its render tail (missing {', '.join(missing)}) - its "
                f"output is a planning artifact, not a deliverable: {ids}"
            )
    if pending_uploads is not None and ids and set(ids) <= _INGEST_ONLY:
        out.append(
            f"every step only ingests material ({', '.join(ids)}) - nothing is "
            f"produced for the user"
        )
    return out


def _repair_plan_invariants(
    plan: List[PlanStepSpec],
    allowed: List[str],
    violations: List[str],
    pending_uploads: Optional[List[Dict[str, Any]]] = None,
) -> List[PlanStepSpec]:
    """Minimal edit that makes ``plan`` satisfy every rule; logged, never silent.

    Order matters, head of the plan to tail: intake steps first, then each
    creative head's render tail, then the voice-over mix (right after
    VoiceoverAgent), then the terminal CompositorAgent (moved or appended
    last) — so every earlier insertion is already in place when the terminal
    rule decides what the final step is.
    """
    allowed_set = set(allowed)
    steps = list(plan)

    if pending_uploads is not None:
        kinds = _upload_kinds(pending_uploads)
        steps = [
            s for s in steps
            if not (s.agent_id in _KIND_BY_INTAKE and _KIND_BY_INTAKE[s.agent_id] not in kinds)
        ]
        present = {_KIND_BY_INTAKE[s.agent_id] for s in steps if s.agent_id in _KIND_BY_INTAKE}
        for k in sorted(kinds - present):
            aid = _INTAKE_BY_KIND[k]
            if aid not in allowed_set:
                logger.error("cannot repair plan: %s not in catalog", aid)
                continue
            steps.insert(0, PlanStepSpec(
                agent_id=aid,
                intent=f"Register the attached {k} upload(s) as caption-rich workspace "
                       "artifacts. (Inserted by the director: every attached file needs "
                       "its intake step before anything else can read it.)",
            ))

    # Rule 6 - a plan that only ingests gets the corpus's most conservative
    # complete treatment for whatever was uploaded. Only the HEAD (plus its one
    # prerequisite) is added here; rule 5 below appends the render tail and the
    # terminal rule the compositor, so the shape stays the corpus's.
    ids = [s.agent_id for s in steps]
    if pending_uploads is not None and ids and set(ids) <= _INGEST_ONLY:
        kinds = _upload_kinds(pending_uploads)
        for kind, (prereq, head) in _BARE_UPLOAD_TREATMENT:
            if kind not in kinds:
                continue
            wanted = [a for a in (prereq, head) if a not in ids]
            if not all(a in allowed_set for a in wanted):
                logger.error(
                    "cannot repair plan: %s not in catalog",
                    [a for a in wanted if a not in allowed_set],
                )
                break
            steps.extend(
                PlanStepSpec(
                    agent_id=a,
                    intent=f"Turn the attached {kind} into something the user can "
                           "actually watch. (Appended by the director: the plan "
                           "only ingested the upload and produced nothing.)",
                )
                for a in wanted
            )
            break

    # Rule 5 - put the render tail back directly after its head. A tail agent
    # that survived elsewhere in the plan is MOVED, so the canonical order
    # (sheet -> prompt -> clip) is restored rather than merely completed.
    ids = [s.agent_id for s in steps]
    for head in list(ids):
        if head not in _CINE_BRAINS and head != _ILLUSTRATED_HEAD:
            continue
        tail = _render_tail_for(head, allowed_set)
        if all(a in ids for a in tail):
            continue
        if not all(a in allowed_set for a in tail):
            logger.error("cannot repair plan: render tail %s not fully in catalog", list(tail))
            continue
        kept = {x.agent_id: x for x in steps if x.agent_id in tail}
        steps = [x for x in steps if x.agent_id not in tail]
        at = [x.agent_id for x in steps].index(head) + 1
        steps[at:at] = [
            kept.get(a) or PlanStepSpec(
                agent_id=a,
                intent=f"Continue the {head} plan through to a finished film. "
                       "(Inserted by the director: a creative head's output is a "
                       "planning artifact and cannot be delivered on its own.)",
            )
            for a in tail
        ]
        ids = [x.agent_id for x in steps]

    ids = [s.agent_id for s in steps]
    if _VOICEOVER_AGENT in ids and _AUDIO_MIX_AGENT not in ids:
        if _AUDIO_MIX_AGENT in allowed_set:
            steps.insert(ids.index(_VOICEOVER_AGENT) + 1, PlanStepSpec(
                agent_id=_AUDIO_MIX_AGENT,
                intent="Mix the narrator voice-over with the rendered clips' baked audio "
                       "into one final track. (Inserted by the director: a voice-over "
                       "must be mixed before composition.)",
            ))
        else:
            logger.error("cannot repair plan: %s not in catalog", _AUDIO_MIX_AGENT)

    # Rule 7 - the captions the compositor burns. Appended here, just before the
    # terminal rule moves CompositorAgent to the end, so the order lands as
    # ... -> Transcription -> Compositor and the transcript describes the
    # finished cut rather than an intermediate one.
    ids = [s.agent_id for s in steps]
    if ((any(a in _VIDEO_PRODUCERS for a in ids) or _TERMINAL_AGENT in ids)
            and _TRANSCRIPTION_AGENT not in ids):
        if _TRANSCRIPTION_AGENT in allowed_set:
            steps.append(PlanStepSpec(
                agent_id=_TRANSCRIPTION_AGENT,
                intent="Transcribe the assembled cut into timestamped segments so the "
                       "final film carries burned-in subtitles. (Inserted by the "
                       "director: the room the film is watched in is loud, and the "
                       "compositor can only burn cues something upstream produced.)",
            ))
        else:
            logger.error("cannot repair plan: %s not in catalog", _TRANSCRIPTION_AGENT)

    ids = [s.agent_id for s in steps]
    if any(a in _VIDEO_PRODUCERS for a in ids) or _TERMINAL_AGENT in ids:
        if _TERMINAL_AGENT in allowed_set:
            existing = [s for s in steps if s.agent_id == _TERMINAL_AGENT]
            steps = [s for s in steps if s.agent_id != _TERMINAL_AGENT]
            steps.append(existing[0] if existing else PlanStepSpec(
                agent_id=_TERMINAL_AGENT,
                intent="Assemble the rendered clips into the final film. (Appended by the "
                       "director: every plan that renders video must end here.)",
            ))
        else:
            logger.error("cannot repair plan: %s not in catalog", _TERMINAL_AGENT)

    logger.warning(
        "plan repaired — %s; result: %s",
        "; ".join(violations), [s.agent_id for s in steps],
    )
    return steps


def _parse_plan(
    data: Dict[str, Any],
    allowed: List[str],
    *,
    max_steps: int,
) -> List[PlanStepSpec]:
    plan_raw = data.get("plan")
    if not isinstance(plan_raw, list) or not plan_raw:
        logger.error("Plan JSON missing or empty `plan` list: %s", data)
        return []
    allowed_set = set(allowed)
    out: List[PlanStepSpec] = []
    for i, entry in enumerate(plan_raw):
        if not isinstance(entry, dict):
            logger.warning("Plan step %d not a dict, skipping: %r", i, entry)
            continue
        aid = entry.get("agent_id")
        if not isinstance(aid, str):
            logger.warning("Plan step %d missing agent_id, skipping", i)
            continue
        aid = aid.strip()
        if aid not in allowed_set:
            logger.warning("Plan step %d agent_id=%r not in catalog, skipping", i, aid)
            continue
        intent = str(entry.get("intent") or "").strip()
        out.append(PlanStepSpec(agent_id=aid, intent=intent))
        if len(out) >= max_steps:
            break
    return out
