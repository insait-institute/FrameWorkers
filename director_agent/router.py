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
                violation = _terminal_invariant_violation(plan)
                if violation and attempt + 1 < attempts:
                    logger.warning(
                        "aplan_pipeline_upfront attempt %d/%d rejected — %s; retrying",
                        attempt + 1, attempts, violation,
                    )
                    plan = []
                elif violation:
                    plan = _repair_terminal_invariant(plan, allowed, violation)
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
            violation = _terminal_invariant_violation(new_tail) if new_tail else None
            if violation and attempt + 1 < attempts:
                logger.warning(
                    "replan_on_failure attempt %d/%d rejected — %s; retrying",
                    attempt + 1, attempts, violation,
                )
                last_rationale = violation
                continue
            if violation:
                new_tail = _repair_terminal_invariant(new_tail, allowed, violation)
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


# Structural invariant, enforced in CODE rather than pleaded for in the prompt
# (so it holds for the LoRA and Gemini alike and never touches the LoRA's bare
# CORE prompt): a plan that renders video must END with CompositorAgent — the
# step that turns clips into the film the visitor scans for. Gemini-routed
# booth plans dropped it in 2 of 34 runs (2026-09). A retry usually fixes it;
# on the last attempt the director appends it, loudly, rather than ship a run
# with no final cut. Demo-first: a logged repair beats a failed film.
_VIDEO_PRODUCERS = frozenset({"ClipAgent", "VideoExtendAgent"})
_TERMINAL_AGENT = "CompositorAgent"


def _terminal_invariant_violation(plan: List[PlanStepSpec]) -> Optional[str]:
    ids = [s.agent_id for s in plan]
    producers = [a for a in ids if a in _VIDEO_PRODUCERS]
    if producers and ids[-1] != _TERMINAL_AGENT:
        return (
            f"plan renders video ({', '.join(producers)}) but does not end with "
            f"{_TERMINAL_AGENT}: {ids}"
        )
    return None


def _repair_terminal_invariant(
    plan: List[PlanStepSpec], allowed: List[str], violation: str
) -> List[PlanStepSpec]:
    if _TERMINAL_AGENT not in set(allowed):
        logger.error("cannot repair plan (%s): %s not in catalog", violation, _TERMINAL_AGENT)
        return plan
    fixed = [s for s in plan if s.agent_id != _TERMINAL_AGENT]
    fixed.append(PlanStepSpec(
        agent_id=_TERMINAL_AGENT,
        intent="Assemble the rendered clips into the final film. (Appended by the "
               "director: every plan that renders video must end here.)",
    ))
    logger.warning("plan repaired — %s; appended %s as the final step", violation, _TERMINAL_AGENT)
    return fixed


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
