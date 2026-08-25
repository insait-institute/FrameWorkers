"""Rule engine — runs the registry against a rendered keyframe with the RIGHT
evidence attached, and returns ``RuleViolation``s carrying localized repairs.

Two entry points, mirroring the two artifact kinds:
  • ``evaluate_anchor``     — one identity/location anchor vs its SPEC.
  • ``evaluate_storyboard`` — a whole sheet (all panels visible at once, so the
    cross-panel rules can actually compare panels) + the present characters'
    anchors + the location anchor.

Why one call per artifact (not one per rule): the rules are an EXPLICIT checklist
attached with reference images — guaranteed coverage + relational evidence in a
single pointed pass, vs the old "VLM, self-pick axes, judge vs free text". The
laterality rule (R01) is run with an explicit facing-first instruction (the #1
source of false reads is viewer-side vs anatomical-side confusion).

Anchors are evaluated (and repaired) BEFORE panels by the caller — a wrong anchor
poisons every downstream panel — and an anchor is judged against the SPEC, never
assumed correct.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from inference.clients import LLMClient

from .. import DEFAULT_LLM_MODEL
from .rules import Rule, rules_for
from .schema import EvalResult, RuleViolation


# Output contract the VLM fills (validated against the registry afterwards).
_OUT_INSTR = (
    'Return ONE JSON object: {"violations": [{"rule_id": <id from the checklist>, '
    '"target": <panel like "p3", or the anchor id>, "observed": <the concrete deviation '
    'you SEE>, "severity": "blocking"|"warning", "repair": <a concrete localized edit '
    'instruction for THIS target, following that rule\'s repair style>, "flip_panel": '
    '<bool, only meaningful for the laterality rule>}]}. Only report breaches you can '
    'VISUALLY confirm against the attached references/spec — do NOT speculate. If a check '
    'is ambiguous, either omit it or mark severity "warning". If nothing is wrong, return '
    '{"violations": []}. Output ONLY the JSON, no prose, no code fences.'
)

_SYSTEM = (
    "You are a rigorous keyframe QA evaluator for an image-generation pipeline. You are "
    "given (a) a fixed CHECKLIST of rules, each with a pointed question, (b) GROUND-TRUTH "
    "text (story setting / character & location specs / per-panel beats), and (c) attached "
    "reference images (the artifact under judgement, plus its anchors / sibling panels). "
    "Go through EVERY rule on the checklist against the attached evidence and report only "
    "the breaches you can visually confirm. Be precise about WHICH panel and WHAT is wrong. "
    + _OUT_INSTR
)


def _render_checklist(rules: list[Rule]) -> str:
    lines = []
    for r in rules:
        lines.append(
            f"- [{r.id}] (severity={r.severity}) {r.check_question}\n"
            f"    repair style: {r.repair_directive}"
        )
    return "\n".join(lines)


def _char_lookup(story) -> dict:
    return {c.id: getattr(c, "look_description", "") for c in getattr(story, "characters", [])}


def _loc_lookup(story) -> dict:
    return {l.id: getattr(l, "look_description", "") for l in getattr(story, "locations", [])}


def _validate(raw, rules: list[Rule], artifact: str) -> EvalResult:
    by_id = {r.id: r for r in rules}
    out: list[RuleViolation] = []
    for v in (raw or {}).get("violations", []) or []:
        if not isinstance(v, dict):
            continue
        rid = v.get("rule_id")
        rule = by_id.get(rid)
        if rule is None:
            continue  # VLM invented a rule id not on this artifact's checklist — drop
        sev = v.get("severity") if v.get("severity") in ("blocking", "warning") else rule.severity
        out.append(RuleViolation(
            rule_id=rid,
            severity=sev,
            target=str(v.get("target", artifact)),
            observed=str(v.get("observed", "")).strip(),
            repair=str(v.get("repair", rule.repair_directive)).strip(),
            flip_panel=bool(v.get("flip_panel", False)) if rule.flip_eligible else False,
        ))
    return EvalResult(artifact=artifact, violations=out)


# ─── anchor ────────────────────────────────────────────────────────────────

async def evaluate_anchor(
    entity,
    kind: str,                       # "character" | "location" | "product"
    story,
    anchor_path: str | Path,
    *,
    llm: Optional[LLMClient] = None,
) -> EvalResult:
    """Evaluate ONE anchor against its spec (setting + look_description + style)."""
    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)
    # Anchor-applicable rules (those with "anchor" in applies_to), minus the ones that
    # don't make sense for this anchor KIND: R15 (location vantage) is location-only;
    # cast/ethnicity/character-distance are character-only; a PRODUCT/object card has no
    # people, no scene, and its OWN logo/markings are identity (not "stray text").
    _CHAR_DROP = {"R15_location_vantage_state"}
    _LOC_DROP = {"R07_prop_spec_mounting", "R11_cast_gender_subject_type",
                 "R16_anchor_distance_treatment", "R17_cast_ethnicity"}
    _PROD_DROP = {"R11_cast_gender_subject_type", "R17_cast_ethnicity",
                  "R15_location_vantage_state", "R16_anchor_distance_treatment",
                  "R10_setting_authenticity"}
    drop = {"character": _CHAR_DROP, "product": _PROD_DROP}.get(kind, _LOC_DROP)
    rules = [r for r in rules_for("anchor") if r.id not in drop]
    facts = (
        f"=== STORY SETTING ===\n{story.setting}\n\n"
        f"=== STYLE / MEDIUM (style_anchor) ===\n{getattr(story, 'style_anchor', '')}\n\n"
        f"=== THIS {kind.upper()} ANCHOR SPEC ===\n"
        f"id: {entity.id}\nlook_description: {getattr(entity, 'look_description', '')}\n\n"
        + (
            "HARD RULE: a CHARACTER anchor on a neutral/studio background is CORRECT — do not "
            "flag a missing scene. The setting governs the character (ethnicity/costume/era), not "
            "the anchor background.\n" if kind == "character" else
            "HARD RULE: a PRODUCT anchor is a clean studio OBJECT card (hero + front views) on a "
            "neutral background — NO people, NO scene. The product's OWN real logo / markings ARE "
            "part of its identity (do NOT flag them as stray/unrequested text). Verify shape / colour "
            "/ material / proportions / logo fidelity vs the look_description.\n" if kind == "product" else
            "HARD RULE: a LOCATION anchor is an establishing shot with NO people — flag any stray "
            "figures; verify architecture/vantage/state vs the setting + look_description.\n"
        )
    )
    media = [{"type": "image", "path": str(anchor_path)}]
    user = (
        f"ARTIFACT: {kind} anchor '{entity.id}' (Image #1).\n\n"
        f"{facts}\n=== CHECKLIST (go through every rule) ===\n{_render_checklist(rules)}\n\n"
        f"Report breaches of the above for this anchor. target = \"{entity.id}\"."
    )
    raw = await llm.chat_json(system_prompt=_SYSTEM, user_prompt=user, media_attachments=media)
    return _validate(raw, rules, entity.id)


# ─── storyboard sheet ────────────────────────────────────────────────────────

async def evaluate_storyboard(
    shot,
    story,
    storyboard_path: str | Path,
    *,
    character_anchors: dict,          # id -> png path
    location_anchors: dict,           # id -> png path
    planner_notes: Optional[list[str]] = None,
    llm: Optional[LLMClient] = None,
) -> EvalResult:
    """Evaluate a whole storyboard SHEET (all numbered panels visible) against the
    panel-applicable rules, with the present characters' + location anchors attached
    so cross-panel and panel-vs-anchor checks have their evidence in-frame."""
    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)
    rules = rules_for("panel")

    char_look = _char_lookup(story)
    loc_look = _loc_lookup(story)
    present = []
    for p in shot.panels:
        for cid in getattr(p, "characters_present", []) or []:
            if cid not in present:
                present.append(cid)

    notes = planner_notes or [""] * len(shot.panels)
    panel_lines = []
    for i, p in enumerate(shot.panels):
        chars = ", ".join(getattr(p, "characters_present", []) or []) or "(none)"
        note = f" | planner note: {notes[i]}" if i < len(notes) and notes[i] else ""
        panel_lines.append(
            f"  panel p{i+1}: characters_present=[{chars}] | moment: "
            f"{getattr(p, 'moment_description', '')}{note}"
        )

    # Attach: Image #1 = the sheet; then one image per present character anchor; then location.
    media = [{"type": "image", "path": str(storyboard_path)}]
    legend = ["Image #1 = the storyboard SHEET (a numbered grid of panels p1..pN, read left-to-right, top row first)."]
    img_n = 2
    char_specs = []
    for cid in present:
        if cid in character_anchors:
            media.append({"type": "image", "path": str(character_anchors[cid])})
            legend.append(f"Image #{img_n} = ANCHOR (ground-truth identity) of character '{cid}'.")
            img_n += 1
        char_specs.append(f"  {cid}: {char_look.get(cid, '')}")
    loc_id = getattr(shot, "primary_location", "")
    if loc_id in location_anchors:
        media.append({"type": "image", "path": str(location_anchors[loc_id])})
        legend.append(f"Image #{img_n} = ANCHOR of location '{loc_id}'.")

    user = (
        f"ARTIFACT: storyboard sheet for shot {shot.shot_id} ({len(shot.panels)} panels).\n\n"
        + "\n".join(legend) + "\n\n"
        f"=== STORY SETTING ===\n{story.setting}\n\n"
        f"=== STYLE / MEDIUM ===\n{getattr(story, 'style_anchor', '')}\n\n"
        f"=== CHARACTER SPECS (present in this shot) ===\n" + "\n".join(char_specs) + "\n\n"
        f"=== LOCATION '{loc_id}' SPEC ===\n{loc_look.get(loc_id, '')}\n\n"
        f"=== PANELS (in order) ===\n" + "\n".join(panel_lines) + "\n\n"
        f"=== CHECKLIST (go through EVERY rule across ALL panels; compare panels to each other "
        f"and to the anchors) ===\n{_render_checklist(rules)}\n\n"
        f"For laterality (R01): FIRST state each figure's facing per panel, THEN convert to "
        f"anatomical side before comparing. target = the panel to edit (e.g. \"p3\")."
    )
    raw = await llm.chat_json(system_prompt=_SYSTEM, user_prompt=user, media_attachments=media)
    return _validate(raw, rules, f"{shot.shot_id} sheet")
