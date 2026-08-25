"""Declarative rule registry for the keyframe-sheet VLM audit.

SCOPED (deliberately) to the TWO dimensions that matter most:
  1. ``R_anchor_fidelity``      — each identity ANCHOR matches its own
     look_description AND fits the story's cultural / setting background
     (era / region / genre / ethnicity). A wrong or culturally-off anchor
     poisons every downstream panel, so this is checked + repaired first.
  2. ``R_shot_follows_anchor``  — every character / location in a storyboard
     PANEL follows its attached anchor (identity consistency across the shot).

The full sub_agents/keyframe_evaluator set (R01-R18: laterality, anatomy, prop
continuity, etc.) is intentionally NOT carried here for now — it was more than
this stage needs. The source remains in ``sub_agents/keyframe_evaluator`` if a
specific failure mode later justifies re-absorbing another rule.

Each ``Rule`` is DATA the engine renders into a pointed VLM checklist + hands
back as a localized i2i repair. Neither rule is ``flip_eligible`` (the laterality
whole-panel-flip case was dropped with the rest), so repair is always a single
target re-render / panel i2i edit.
"""
from __future__ import annotations

from dataclasses import dataclass

# ─── vocab ───────────────────────────────────────────────────────────────
SCOPE_ANCHOR = "A_anchor"      # artifact vs its own identity/location anchor / spec

# evidence tokens the engine knows how to gather + attach
EV_TARGET = "target_panel"          # the panel/anchor under judgement
EV_SIBLINGS = "sibling_panels"      # the other panels of the same shot (full sheet)
EV_CHAR_ANCHOR = "character_anchor"  # identity anchor(s) of character(s) present
EV_LOC_ANCHOR = "location_anchor"   # the shot's location anchor
EV_STORY = "story_text"             # setting / look_description / panel.moment


@dataclass(frozen=True)
class Rule:
    id: str
    scope: str
    applies_to: frozenset           # subset of {"anchor", "panel"}
    severity: str                   # "blocking" | "warning"
    invariant: str                  # the property that MUST hold (abstract)
    check_question: str             # the POINTED question the detector asks
    evidence: tuple                 # which EV_* tokens to attach for a reliable read
    repair_directive: str           # localized i2i edit template
    truth_source: str = ""          # where "expected" comes from (doc)
    flip_eligible: bool = False     # whole-panel mirror flip is a valid repair
    detector: str = "pointed_vlm"   # "pointed_vlm" | "deterministic"


_ANCHOR = frozenset({"anchor"})
_PANEL = frozenset({"panel"})


RULES: tuple[Rule, ...] = (
    Rule(
        id="R_anchor_fidelity", scope=SCOPE_ANCHOR, applies_to=_ANCHOR,
        severity="blocking",
        invariant=(
            "Each identity anchor must (a) match its own look_description — the "
            "stated face / hair / build / clothing / materials / markings — AND "
            "(b) fit the story's cultural / setting background: era, region, genre "
            "world, and the ethnicity the setting fixes. The anchor is the single "
            "source of truth every downstream panel copies, so a wrong or "
            "culturally-off anchor poisons the whole film."
        ),
        check_question=(
            "Compare this anchor image to its look_description and to the story "
            "SETTING + STYLE. Does it depict the described subject (face / hair / "
            "build / clothing / materials / markings), AND does it fit the era / "
            "region / genre / ethnicity the setting fixes (NOT a Western / "
            "contemporary default)? Flag any concrete mismatch with the "
            "description or with the cultural setting."
        ),
        evidence=(EV_TARGET, EV_STORY),
        truth_source="entity.look_description + story.setting/style_anchor",
        repair_directive=(
            "Re-render this anchor to match its look_description AND the story's "
            "cultural setting (era / region / ethnicity / genre), keeping the card "
            "layout. Fix the specific mismatch named; change nothing else."
        ),
    ),
    Rule(
        id="R_shot_follows_anchor", scope=SCOPE_ANCHOR, applies_to=_PANEL,
        severity="blocking",
        invariant=(
            "Every character / location appearing in a panel must match its "
            "attached anchor reference — face / hair / build / costume / markings "
            "for characters; architecture / materials / layout for locations — so "
            "identity stays consistent across the whole shot and film. A panel must "
            "not re-invent, swap, or drift an entity away from its anchor."
        ),
        check_question=(
            "For EACH panel, for each character / location present, compare it to "
            "that entity's attached anchor (the Image refs). Does the panel "
            "reproduce the anchor's identity — face / hair / costume / markings "
            "(characters) or architecture / materials (locations)? Flag any panel "
            "where an entity does NOT follow its anchor (re-invented, swapped, or "
            "drifted face / costume / build / architecture). target = the panel to "
            "edit (e.g. \"p3\")."
        ),
        evidence=(EV_TARGET, EV_CHAR_ANCHOR, EV_LOC_ANCHOR, EV_SIBLINGS, EV_STORY),
        truth_source="character_anchor + location_anchor",
        repair_directive=(
            "On {panel} only: bring {entity} back to its anchor identity (face / "
            "hair / costume / markings, or architecture / materials), using the "
            "attached anchor as ground truth. Keep pose / framing / other entities "
            "unchanged. Edit this panel in place."
        ),
    ),
)


RULES_BY_ID: dict[str, Rule] = {r.id: r for r in RULES}


def rules_for(target: str) -> list[Rule]:
    """The rules applicable to an artifact kind ('anchor' | 'panel')."""
    return [r for r in RULES if target in r.applies_to]
