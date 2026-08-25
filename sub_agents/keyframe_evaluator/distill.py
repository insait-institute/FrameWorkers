"""Self-improvement: distill a newly-observed keyframe failure into a Rule DRAFT.

The point of the registry is to GROW — every new failure mode we hit (manually
spotted, or surfaced by a residual open pass) should become a permanent check so
it never silently recurs. This module turns a described failure into a draft
``Rule`` (the same fields as ``rules.py``) and appends it to ``_rule_drafts.md``
for human review.

Why drafts (not auto-live): a bad auto-added rule poisons every future audit
(false blocks / wasted repairs). So distillation lowers the friction of adding a
rule but keeps a human gate — review a draft, then paste the ``Rule(...)`` snippet
into ``rules.py`` (the registry stays a single reviewed declarative source).

    draft = await distill_rule("the relic grows a humanoid body across panels",
                               examples=["sorting_hat sh_002 p2/p4"])
    save_draft(draft)   # -> appends a ready-to-paste Rule(...) to _rule_drafts.md
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from inference.clients import LLMClient

from .. import DEFAULT_LLM_MODEL

_DRAFTS_PATH = Path(__file__).resolve().parent / "_rule_drafts.md"

_DISTILL_SYSTEM = """You distill a newly-observed keyframe image defect into ONE reusable audit RULE for an image-generation pipeline.

Do NOT describe the single instance — ABSTRACT it into an invariant that must hold for ALL renders. Output ONE JSON object with these fields:
{
  "id": "Rxx_short_slug",
  "scope": "A_anchor" | "B_cross" | "C_world" | "D_physical",
      // A=panel vs its identity/location anchor; B=cross-panel consistency within a shot;
      // C=conformance to story/world facts; D=intrinsic plausibility (physics/anatomy/orientation)
  "applies_to": ["anchor"] | ["panel"] | ["anchor","panel"],   // which artifact the check fires on
  "severity": "blocking" | "warning",                          // blocking = breaks recognizability/world-logic
  "invariant": "the property that MUST hold, stated abstractly (not the one instance)",
  "check_question": "the POINTED question the detector asks (not 'find issues') — guide it to the exact thing to verify, with any normalization (e.g. convert viewer-side to anatomical-side)",
  "evidence": [ ... subset of "target_panel","sibling_panels","character_anchor","location_anchor","story_text","planner_note" ... ],
  "repair_directive": "a LOCALIZED i2i edit instruction template that fixes ONLY the offending panel/anchor (use {placeholders}); never re-roll the whole sheet",
  "flip_eligible": false,   // true only if a coherent whole-panel horizontal flip is a valid repair (laterality-type)
  "truth_source": "where 'expected' comes from"
}
Output ONLY the JSON, no prose, no code fences."""


async def distill_rule(
    observed_failure: str,
    examples: Optional[list[str]] = None,
    *,
    llm: Optional[LLMClient] = None,
) -> dict:
    """LLM-draft a Rule from a described failure (+ optional run/sheet examples)."""
    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)
    user = (
        f"OBSERVED FAILURE:\n{observed_failure}\n\n"
        f"EXAMPLES (where it was seen):\n" + "\n".join(f"- {e}" for e in (examples or [])) +
        "\n\nDistill this into one reusable Rule per the schema."
    )
    return await llm.chat_json(system_prompt=_DISTILL_SYSTEM, user_prompt=user)


def render_rule_code(draft: dict) -> str:
    """Render a draft dict as a ready-to-paste ``Rule(...)`` snippet for rules.py."""
    ev = ", ".join(f'"{e}"' for e in draft.get("evidence", []))
    applies = draft.get("applies_to", ["panel"])
    applies_const = (
        "_BOTH" if set(applies) == {"anchor", "panel"}
        else "_ANCHOR" if applies == ["anchor"] else "_PANEL"
    )
    scope_const = {
        "A_anchor": "SCOPE_ANCHOR", "B_cross": "SCOPE_CROSS",
        "C_world": "SCOPE_WORLD", "D_physical": "SCOPE_PHYSICAL",
    }.get(draft.get("scope", ""), "SCOPE_WORLD")

    def q(s: str) -> str:
        return '"' + str(s).replace('"', '\\"') + '"'

    return (
        f"    Rule(\n"
        f'        id="{draft.get("id", "Rxx_unnamed")}", scope={scope_const}, applies_to={applies_const},\n'
        f'        severity="{draft.get("severity", "warning")}",'
        + (f" flip_eligible=True," if draft.get("flip_eligible") else "") + "\n"
        f"        invariant={q(draft.get('invariant', ''))},\n"
        f"        check_question={q(draft.get('check_question', ''))},\n"
        f"        evidence=({ev},),\n"
        f"        truth_source={q(draft.get('truth_source', ''))},\n"
        f"        repair_directive={q(draft.get('repair_directive', ''))},\n"
        f"    ),"
    )


def save_draft(draft: dict, *, path: Path = _DRAFTS_PATH) -> Path:
    """Append a reviewed-ready draft (human-readable + paste-able code) to the drafts file."""
    block = (
        f"\n## DRAFT: {draft.get('id', 'Rxx')}  (scope={draft.get('scope')}, severity={draft.get('severity')})\n\n"
        f"**invariant:** {draft.get('invariant','')}\n\n"
        f"```python\n{render_rule_code(draft)}\n```\n\n"
        f"<details><summary>raw</summary>\n\n```json\n{json.dumps(draft, ensure_ascii=False, indent=2)}\n```\n</details>\n"
    )
    with open(path, "a", encoding="utf-8") as f:
        f.write(block)
    return path
