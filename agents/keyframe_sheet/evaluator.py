"""Evaluator for KeyframeSheetAgent output (sheet-model keyframe package).

Output-internal structural checks only (no cross-validation against upstream
artifacts — loose-in, per CLAUDE.md §7). The structural gate enforces the
producer-obligation join the agent's system prompt requires:

  - shot_visuals has a pack per shot_id, and the dict key == pack.shot_id
  - shot_id matches ^sh_NNN$ and is globally sequential starting at sh_001
  - referential integrity: every panel's characters_present id is a declared
    character ∪ prop anchor id (the anchor↔entity binding guard)
  - every shot's primary_location is a declared location anchor id
  - panel count per shot ∈ 1..6
  - non-empty storyboard_prompt per shot
  - non-empty prompt_summary per anchor; anchor entity_ids unique within kind

Drift surfaces here as a rework error (rather than a silent Python patch-up).
"""

from __future__ import annotations

import re

from ..base_evaluator import BaseEvaluator
from .schema import KeyframeSheetOutput


_SHOT_ID_PATTERN = re.compile(r"^sh_\d{3}$")


class KeyframeSheetEvaluator(BaseEvaluator[KeyframeSheetOutput]):

    creative_dimensions = [
        (
            "identity_consistency",
            "Do the anchor prompt_summaries describe each entity as ONE "
            "canonical look, and do the per-shot storyboard_prompts reference "
            "the right characters / location so identity stays consistent "
            "across panels and shots?",
        ),
        (
            "composition",
            "Are the storyboard_prompts specific about per-panel composition "
            "(shot size, placement, action, environment) so the sheet renders "
            "as distinct readable beats rather than a flat repeat?",
        ),
    ]

    def check_structure(self, output: KeyframeSheetOutput) -> list[str]:
        errors: list[str] = []
        c = output.content
        a = c.anchors

        # --- Anchor ids: collect + non-empty prompt_summary + per-kind uniqueness ---
        char_ids: set[str] = set()
        prop_ids: set[str] = set()
        loc_ids: set[str] = set()

        for kind, lst, idset in (
            ("character", a.character_anchors, char_ids),
            ("prop", a.prop_anchors, prop_ids),
            ("location", a.location_anchors, loc_ids),
        ):
            seen: set[str] = set()
            for an in lst:
                eid = (an.entity_id or "").strip()
                if not eid:
                    errors.append(f"{kind} anchor has empty entity_id")
                    continue
                if eid in seen:
                    errors.append(f"duplicate {kind} anchor entity_id {eid!r}")
                seen.add(eid)
                idset.add(eid)
                if not (an.prompt_summary or "").strip():
                    errors.append(
                        f"{kind} anchor {eid} has empty prompt_summary"
                    )

        subject_ids = char_ids | prop_ids  # in-frame subjects (characters_present)

        # --- shot_visuals: a pack per shot_id, key == pack.shot_id ---
        if not c.shot_visuals:
            errors.append("shot_visuals is empty (no storyboard sheets)")

        for key, pack in c.shot_visuals.items():
            if (pack.shot_id or "").strip() != str(key).strip():
                errors.append(
                    f"shot_visuals key {key!r} does not match pack.shot_id "
                    f"{pack.shot_id!r}"
                )

        # --- shot_id format + global-sequential numbering ---
        # Order by the pack.shot_id so the sequence check is over the declared
        # ids, not dict insertion order.
        ordered_ids = sorted(
            ((p.shot_id or "").strip() for p in c.shot_visuals.values())
        )
        format_ok = True
        for sid in ordered_ids:
            if not _SHOT_ID_PATTERN.match(sid):
                errors.append(
                    f"shot_id {sid!r} does not match required format ^sh_NNN$ "
                    "(e.g. sh_001, sh_002, sh_012)"
                )
                format_ok = False
        if format_ok and ordered_ids:
            expected = [f"sh_{i:03d}" for i in range(1, len(ordered_ids) + 1)]
            if ordered_ids != expected:
                errors.append(
                    "shot_ids must be globally sequential starting at sh_001 "
                    f"with no gaps or restarts; got {ordered_ids!r}"
                )

        # --- per-shot: panel count, storyboard_prompt, referential integrity ---
        for key, pack in c.shot_visuals.items():
            sid = (pack.shot_id or key)
            n_panels = len(pack.panels)
            if not (1 <= n_panels <= 6):
                errors.append(
                    f"shot {sid} has {n_panels} panels, expected 1..6"
                )
            if not (pack.storyboard_prompt or "").strip():
                errors.append(f"shot {sid} has empty storyboard_prompt")

            # primary_location ∈ declared location anchors
            ploc = (pack.primary_location or "").strip()
            if not ploc:
                errors.append(f"shot {sid} has empty primary_location")
            elif ploc not in loc_ids:
                errors.append(
                    f"shot {sid} primary_location {ploc!r} is not a declared "
                    f"location anchor id"
                )

            # every panel's characters_present ∈ character ∪ prop anchor ids
            for panel in pack.panels:
                for cid in panel.characters_present:
                    cid = (cid or "").strip()
                    if not cid:
                        continue
                    if cid not in subject_ids:
                        errors.append(
                            f"shot {sid} panel {panel.panel_index} "
                            f"characters_present id {cid!r} is not a declared "
                            f"character or prop anchor id"
                        )

        # --- required content ---
        if not (char_ids or loc_ids or prop_ids):
            errors.append("no anchors declared (character/location/prop all empty)")

        return errors
