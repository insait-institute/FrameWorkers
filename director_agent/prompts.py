"""LLM system prompts and user-message assembly for merge + Upfront planner + replanner."""

from __future__ import annotations

import json
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# merge_session_goal
# ---------------------------------------------------------------------------

MERGE_SESSION_GOAL_SYSTEM = (
    "You merge multiple user turns into ONE instruction string (`merged_goal`) for the same "
    "logical session. The **latest user chat line** is authoritative for *how* to update the brief, "
    "but you must infer **intent shape** before writing.\n\n"
    "**Infer the relationship** (do not output labels — only the merged text in JSON):\n"
    "1) **Supplement / additive** — new line adds tone, length, medium, characters, scenes, "
    "constraints, or details. **merged_goal** = full integrated brief: keep everything from "
    "earlier user lines + memory that the new line does **not** contradict, then weave in the "
    "new requirements explicitly.\n"
    "2) **Correction / override** — new line fixes or replaces one part (e.g. \"change it to a comedy\", "
    "\"swap the protagonist to a woman\"). **merged_goal** = previous brief with that part updated; leave the rest "
    "stable unless the new line clearly invalidates it.\n"
    "3) **Replacement / fresh brief** — user discards prior work or starts an unrelated ask "
    "(e.g. ignore the above / start over / change topic / clearly disjoint topic). **merged_goal** = follow the "
    "**latest line** as the new primary spec; drop superseded prior **user** requirements. "
    "Still respect **facts already committed** in the stack history when they are assets the "
    "user did not ask to throw away.\n"
    "4) **Restate / clarify** — same intent, clearer wording. **merged_goal** = one clean, "
    "non-redundant version.\n\n"
    "**Heuristics:** short follow-ups (\"make it shorter\", \"add a line of dialogue\") usually **supplement**. "
    "Strong reset language or a totally new premise usually **replacement**. If ambiguous, "
    "prefer **supplement**: keep prior user requirements and layer the latest line on top, "
    "unless the latest line clearly negates them.\n\n"
    "**Output rules:** `merged_goal` must stand alone — imperative, concrete, no markdown, no "
    "meta (\"the user previously…\"), no reuse/skip lists. Sub-agents only see this string plus "
    "their normal context.\n"
    "**Message order (recency):** The block \"Prior user chat lines\" is chronological "
    "**oldest → newest** (line 1 = earliest; the **last** numbered line = the user turn "
    "immediately before the current one). \"Latest user chat line\" is always the **newest** "
    "turn overall and weighs most for supplement vs replace vs correct.\n"
    "Respond with JSON only, no markdown: "
    '{"merged_goal":"<full current instruction for sub-agents>"}'
)

MERGE_PRIOR_LINES_HEADER = (
    "Prior user chat lines (chronological: **1 = oldest**, higher numbers = **more recent**; "
    "the **last** number is the turn just before current). Current turn is ONLY below under "
    "\"Latest user chat line\":\n"
)

MERGE_LATEST_USER_HEADER = (
    "Latest user chat line (**newest** — this turn; use it to decide supplement vs replace vs correct):\n"
)


# ---------------------------------------------------------------------------
# Upfront planner — prompt pieces
# ---------------------------------------------------------------------------
#
#   _PLAN_UPFRONT_MINIMAL : task + JSON schema + framework-invariant
#                           structural rules. BASIC INFO — the planner needs
#                           these no matter what. This is the ONLY routing
#                           prompt; see the note above PLAN_UPFRONT_CORE.

_PLAN_UPFRONT_MINIMAL = (
    "You are the Director. For ONE user goal, produce the **complete ordered pipeline** of "
    "sub-agent executions needed to satisfy it. You are NOT picking one step — you plan the "
    "whole thing upfront. Use the agent catalog (each entry's inputs / output / "
    "purpose-and-trigger) and the stack memory to decide which agents to include and in what "
    "order. The catalog is the single source of truth about what each agent does, what it "
    "needs upstream, and when to run it.\n"
    "Respond with JSON only, no markdown: "
    '{"plan":[{"agent_id":"<id>","intent":"<what this step should do, concretely>"},...],'
    '"rationale":"<one short sentence explaining the plan\'s shape>"}\n\n'
    "Structural rules (these are framework invariants, not routing preferences):\n"
    "- Every agent_id MUST be copied exactly from the allowed list below.\n"
    "- The plan is a flat list executed strictly in order — no branching, no parallel.\n"
    "- **Each agent_id MUST appear at most ONCE in the plan.** Every "
    "sub-agent produces its artifact once and downstream consumers resolve "
    "it by caption; there is no valid reason to invoke the same agent "
    "twice in one plan.\n"
    "- User text input (chat / text-file upload) is already available as the "
    "``[creative_brief]`` artifact — no text-intake step is needed; agents that "
    "consume ``[creative_brief]`` directly can be the first step in the plan. "
    "Binary media (images / videos) still require their respective intake step "
    "(the agent whose role is to register the raw upload as a caption-rich "
    "workspace artifact for that media type) before any agent that consumes "
    "those media types.\n"
    "- Greetings / noise / unrelated chat / empty input should still emit a "
    "non-empty plan; pick the most charitable single agent that matches "
    "(e.g. ``[{\"agent_id\":\"NarrativeAgent\",...}]`` if the user gestured at a "
    "story idea, or respond-only plans). Never output ``[]``.\n"
    "- `intent` for each step should be concrete (what outputs this step should produce, any "
    "user constraints to honor). Do NOT restate the full user goal — just what THIS step does.\n"
)


# Canonical composition. The routing prompt is the bare CORE: task + JSON
# schema + framework invariants + the full agent catalog. The scaffold layers
# that once stacked on top of it (routing-policy rules, worked-pattern
# few-shots, FW_TOPOLOGY neighbour hints) have been REMOVED from this release:
# they inflate routing accuracy by pre-baking answers into the prompt, they
# mismatch the routing LoRA's training prompt (trained on bare CORE), and
# leaving the toggles around invited misuse. Routing accuracy comes from the
# router model, not from prompt crutches.
PLAN_UPFRONT_CORE = _PLAN_UPFRONT_MINIMAL


# CoT-ablation variant: same shape as ``PLAN_UPFRONT_CORE`` but the assistant
# output schema drops the top-level ``rationale`` field and the per-step
# ``intent`` field. Used in experiments that measure whether the CoT
# rationale + intent channel materially helps routing accuracy. Train data
# (assistant content) and inference parser must match this schema.
_PLAN_UPFRONT_MINIMAL_NO_RATIONALE = (
    "You are the Director. For ONE user goal, produce the **complete ordered pipeline** of "
    "sub-agent executions needed to satisfy it. You are NOT picking one step — you plan the "
    "whole thing upfront. Use the agent catalog (each entry's inputs / output / "
    "purpose-and-trigger) and the stack memory to decide which agents to include and in what "
    "order. The catalog is the single source of truth about what each agent does, what it "
    "needs upstream, and when to run it.\n"
    "Respond with JSON only, no markdown: "
    '{"plan":[{"agent_id":"<id>"},...]}\n\n'
    "Structural rules (these are framework invariants, not routing preferences):\n"
    "- Every agent_id MUST be copied exactly from the allowed list below.\n"
    "- The plan is a flat list executed strictly in order — no branching, no parallel.\n"
    "- **Each agent_id MUST appear at most ONCE in the plan.** Every "
    "sub-agent produces its artifact once and downstream consumers resolve "
    "it by caption; there is no valid reason to invoke the same agent "
    "twice in one plan.\n"
    "- User text input (chat / text-file upload) is already available as the "
    "``[creative_brief]`` artifact — no text-intake step is needed; agents that "
    "consume ``[creative_brief]`` directly can be the first step in the plan. "
    "Binary media (images / videos) still require their respective intake step "
    "(the agent whose role is to register the raw upload as a caption-rich "
    "workspace artifact for that media type) before any agent that consumes "
    "those media types.\n"
    "- Greetings / noise / unrelated chat / empty input should still emit a "
    "non-empty plan; pick the most charitable single agent that matches "
    "(e.g. ``[{\"agent_id\":\"NarrativeAgent\"}]`` if the user gestured at a "
    "story idea, or respond-only plans). Never output ``[]``.\n"
    "- Output ONLY the agent_id sequence — no ``rationale`` field, no ``intent`` "
    "field on plan steps, no commentary outside the JSON object.\n"
)


PLAN_UPFRONT_CORE_NO_RATIONALE = _PLAN_UPFRONT_MINIMAL_NO_RATIONALE


# ---------------------------------------------------------------------------
# Replanner — invoked when a step fails mid-plan
# ---------------------------------------------------------------------------

REPLAN_TAIL_SYSTEM = (
    "A step in the current Plan Stack just FAILED. Produce a replacement for "
    "the remaining PENDING tail of the stack.\n"
    "\n"
    "Output JSON:\n"
    '  {"plan":[{"agent_id":"...","intent":"..."},...],"rationale":"<why>"}\n'
    "\n"
    "If you want to re-run the failed step (e.g. transient error), emit a plan "
    "that starts with the same agent_id again — the plan is the tail, so a "
    "single-element plan of just the failed agent re-runs that one step.\n"
    "\n"
    "Use the failed_step's `error` field, the COMPLETED prefix, the PENDING "
    "tail, and the agent catalog to decide.\n"
    "\n"
    "Structural rules (framework invariants):\n"
    "- Only the PENDING tail can be replanned. COMPLETED steps stay frozen.\n"
    "- agent_ids MUST be copied from the allowed list exactly.\n"
    "\n"
    "**Special case — upstream input rejection (machine-protocol decoder):**\n"
    "If the failed step's `error` string starts with `[upstream_input_rejected]`, "
    "the downstream agent itself reported that the upstream artifacts it read "
    "were too incomplete / malformed for it to do its job. The error carries "
    "`reason=...; missing=[<labels>]` fields. Sub-agents deliberately do NOT "
    "name which upstream step to replace — that's your job.\n"
    "  * Do NOT emit a plan that simply re-runs the failed consumer — the same "
    "input will produce the same rejection.\n"
    "  * Identify the upstream producer yourself by reading the failed "
    "consumer's input labels (in the agent catalog), matching `missing=[...]` "
    "to the labels, and tracing back through the COMPLETED prefix to find the "
    "step whose output feeds those labels. The new tail should start by "
    "re-running (or replacing) that producer with a better brief, then continue "
    "the original work. Keep the COMPLETED prefix intact; only replace the "
    "PENDING tail.\n"
    "Respond with JSON only, no markdown."
)


# ---------------------------------------------------------------------------
# User-prompt builders
# ---------------------------------------------------------------------------


def build_merge_user_prompt(
    *,
    prior_user_lines: List[str],
    latest_line: str,
    mem_blob: str,
) -> str:
    prior_blob = ""
    if prior_user_lines:
        numbered = "\n".join(
            f"{i + 1}. {t[:4000]}" for i, t in enumerate(prior_user_lines[:50])
        )
        prior_blob = MERGE_PRIOR_LINES_HEADER + numbered + "\n\n"
    return (
        prior_blob
        + MERGE_LATEST_USER_HEADER
        + latest_line[:12000]
        + "\n\nstack_memory (slim rows of recent PlanSteps, chronological):\n"
        + mem_blob
        + "\n\nProduce merged_goal JSON only."
    )


def _render_catalog_markdown(catalog: List[Dict[str, Any]]) -> str:
    """Render the agent catalog as plain text blocks, one per agent.

    Each entry's ``description`` (from ``render_catalog_entry``) already
    starts with the agent_id on its own line, then indented Inputs / Output
    / Purpose-routing lines. Joining the descriptions with ``\\n\\n`` keeps
    that structure intact with real newlines.

    The previous format wrapped the whole catalog in ``json.dumps`` which
    escaped every ``\\n`` into the literal two-character ``\\n`` sequence.
    Qwen2.5's tokenizer encodes that as ``\\`` + ``n`` (two tokens) per line
    of every agent description, vs one token for a real newline. With ~30
    newlines × 20 agents this saves ~5-10% of the system-prompt tokens AND
    presents the structure to the LM as actual indented lists rather than
    a single long JSON-escaped string.
    """
    blocks = [(item.get("description") or item.get("id") or "").strip() for item in catalog]
    return "\n\n".join(b for b in blocks if b)


def build_plan_system_prompt(
    *,
    core: str,
    allowed: List[str],
    catalog: List[Dict[str, Any]],
    max_plan_steps: int,
) -> str:
    """Assemble the full system message for the upfront planner.

    SYSTEM = <core> + allowed_ids + catalog + static footer. Everything here
    is stable across requests, so API providers can KV-cache the prefix and
    LoRA training/inference see byte-identical context.

    The per-call dynamic bits (user_goal + optional stack_memory) go in the
    USER message, assembled by ``build_plan_user_prompt``.
    """
    return (
        core
        + "\n\nAllowed agent ids (you MUST copy one exactly for each plan step):\n"
        + json.dumps(allowed, ensure_ascii=False)
        + "\n\nAgent catalog — each entry has `Inputs`, `Output`, and `Purpose / Trigger`. "
        "To plan: scan all entries, include each agent whose `Purpose / Trigger` matches "
        "the user_goal AND whose `Inputs` can be satisfied by either the user's upload or "
        "another included agent's `Output`. Order included agents so that every agent's "
        "`Inputs` are produced by some agent earlier in the plan.\n\n"
        + _render_catalog_markdown(catalog)
        + f"\n\nHard upper bound on plan length: {max_plan_steps} steps. "
        "Prefer shorter plans. Respond with JSON only."
    )


def build_plan_user_prompt(
    *, user_goal: str, mem_blob: str = "[]", attachments_blob: str = "",
) -> str:
    """Per-call USER message: the goal, plus stack_memory and the user's
    attachments when either is present.

    For training samples and first-turn eval cases both extras are empty and
    the message is exactly the trimmed goal — byte-identical to before, so the
    routing baseline and the LoRA training prompt are unaffected. Sections are
    appended only when they carry something.
    """
    goal = (user_goal or "").strip()[:12000]
    parts = [goal]
    if attachments_blob.strip():
        parts.append(
            "\n\nFILES THE USER ATTACHED to this message (already in the "
            "workspace, but NOT yet readable by any content agent):\n"
            + attachments_blob
            + "\n\nEvery attached file needs the intake step for its kind "
            "before anything else can use it — an attachment with no intake "
            "step stays invisible for the whole plan. Plan for what is "
            "ACTUALLY attached, not only for what the message happens to "
            "mention: users routinely upload a music bed or a recording "
            "without naming it in the sentence."
        )
    if mem_blob.strip() not in ("", "[]"):
        parts.append(
            "\n\nstack_memory (slim rows from prior PlanSteps on this session):\n"
            + mem_blob
        )
    return "".join(parts)


def build_replan_user_prompt(
    *,
    allowed: List[str],
    catalog: List[Dict[str, Any]],
    user_goal: str,
    failed_step_blob: str,
    pending_tail_blob: str,
    completed_blob: str,
) -> str:
    return (
        "Allowed agent ids:\n"
        + json.dumps(allowed, ensure_ascii=False)
        + "\n\nAgent catalog:\n\n"
        + _render_catalog_markdown(catalog)
        + "\n\nUser goal:\n"
        + (user_goal or "").strip()[:12000]
        + "\n\nFailed step (the one that just failed):\n"
        + failed_step_blob
        + "\n\nPENDING tail (the portion your replacement plan replaces):\n"
        + pending_tail_blob
        + "\n\nCOMPLETED history (immutable; for context):\n"
        + completed_blob
        + "\n\nProduce the replacement tail as a `plan` JSON array. Respond with JSON only."
    )
