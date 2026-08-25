"""Declarative rule registry for keyframe evaluation.

Each ``Rule`` is an INVARIANT that a rendered keyframe must satisfy, plus
everything the engine needs to (a) detect a breach with the RIGHT evidence and
(b) hand back a LOCALIZED repair. Rules are DATA, not buried code branches —
adding a newly-observed failure mode = appending one ``Rule`` here (the system
gets better over time; see ``distill_rule`` in engine for the assisted path).

The seed set (R01–R17) was mined from 94 real defects across 12 production runs
(``_trace/keyframe_failure_catalog.json``), ranked by cross-genre frequency.

Design facts baked in (from that mining):
  • Most top modes are RELATIONAL (cross-panel or panel-vs-anchor) — a single
    panel viewed alone is blind to them. ``evidence`` declares what must be
    attached (sibling panels, the character/location anchor, story text).
  • Laterality (R01) needs FACING-NORMALIZATION: convert viewer-side to
    anatomical-side using each figure's facing, or false reads dominate.
  • Anchors are audited+repaired BEFORE panels (a wrong anchor poisons every
    downstream panel), and an anchor is checked against the SPEC, not assumed
    correct — ``applies_to`` includes "anchor" for the anchor-origin rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# ─── vocab ───────────────────────────────────────────────────────────────
# scope: the relation the check lives in
SCOPE_ANCHOR = "A_anchor"      # artifact vs its own identity/location anchor / spec
SCOPE_CROSS = "B_cross"        # cross-panel consistency within a shot
SCOPE_WORLD = "C_world"        # conformance to story / world facts
SCOPE_PHYSICAL = "D_physical"  # intrinsic plausibility (physics / anatomy / orientation)

# evidence tokens the engine knows how to gather + attach
EV_TARGET = "target_panel"          # the panel/anchor under judgement
EV_SIBLINGS = "sibling_panels"      # the other panels of the same shot (full sheet)
EV_CHAR_ANCHOR = "character_anchor"  # identity anchor(s) of character(s) present
EV_LOC_ANCHOR = "location_anchor"   # the shot's location anchor
EV_STORY = "story_text"             # setting / look_description / panel.moment
EV_PLANNER = "planner_note"         # the planner's per-panel composition / orientation note


@dataclass(frozen=True)
class Rule:
    id: str
    scope: str
    applies_to: frozenset           # subset of {"anchor", "panel"}
    severity: str                   # "blocking" | "warning"
    invariant: str                  # the property that MUST hold (abstract)
    check_question: str             # the POINTED question the detector asks (not "find issues")
    evidence: tuple                 # which EV_* tokens to attach for a reliable read
    repair_directive: str           # localized i2i edit template (resolve {placeholders} per-violation)
    truth_source: str = ""          # where "expected" comes from (doc)
    flip_eligible: bool = False     # whole-panel mirror flip is a valid repair (R01 only)
    detector: str = "pointed_vlm"   # "pointed_vlm" | "deterministic"


# Convenience sets
_ANCHOR = frozenset({"anchor"})
_PANEL = frozenset({"panel"})
_BOTH = frozenset({"anchor", "panel"})


RULES: tuple[Rule, ...] = (
    # ─────────────────────────── B: cross-panel ───────────────────────────
    Rule(
        id="R01_laterality_consistency", scope=SCOPE_CROSS, applies_to=_PANEL,
        severity="blocking", flip_eligible=True,
        invariant=(
            "Any side-bound feature of a character — an injury/wound/scar, a facial mark "
            "(mole, soot streak, hair streak, temple wound), an eyepatch, or the body side a "
            "primary weapon is held/drawn with — must stay on the SAME ANATOMICAL body side "
            "across all panels of the shot AND match the side fixed by the anchor. It must never "
            "mirror-flip between panels or between anchor and panel."
        ),
        check_question=(
            "For each character, on which ANATOMICAL side (their left/right, after accounting for "
            "which way they face) is each side-bound feature — wound/scar, facial mark, eyepatch, "
            "held/drawn weapon? FIRST state each figure's facing, then convert viewer-side to "
            "anatomical-side. Flag any feature whose anatomical side differs across panels or vs the "
            "anchor. If a panel has ALL its side-bound features mirrored together vs the others, set "
            "flip_panel=true (a coherent whole-panel flip)."
        ),
        evidence=(EV_TARGET, EV_SIBLINGS, EV_CHAR_ANCHOR, EV_STORY),
        truth_source="character_anchor + sibling_panels (anchor fixes canonical side)",
        repair_directive=(
            "On {panel} only: move {feature} to the {canonical_side} anatomical side of {character} "
            "to match the anchor and the other panels (account for the figure's facing so the side is "
            "anatomical, not viewer). Keep pose, composition, identity, lighting unchanged. Edit only "
            "this panel; do not re-roll the sheet."
        ),
    ),
    Rule(
        id="R03_wrong_character_in_slot", scope=SCOPE_CROSS, applies_to=_PANEL,
        severity="blocking",
        invariant=(
            "Every figure in a named character's role must carry THAT character's anchor identity. "
            "A panel must never put character X's face/identity in character Y's slot, cross-contaminate "
            "distinguishing features between characters, or stage a beat against the wrong character. "
            "The identities depicted must equal characters_present."
        ),
        check_question=(
            "List who is present (from characters_present) and, using each character anchor, verify the "
            "figure in each role IS that character (face shape, hair, beard/moustache, signature costume). "
            "Flag any swapped identity, feature bleed between characters, or a beat (accusation, action, "
            "prop-handling) staged on the wrong character."
        ),
        evidence=(EV_TARGET, EV_CHAR_ANCHOR, EV_SIBLINGS, EV_STORY),
        truth_source="panel.moment (characters_present) + character_anchor",
        repair_directive=(
            "On {panel} only: re-render the figure shown as {wrong_character} to match {correct_character}'s "
            "anchor identity so the beat is staged on the correct character. Keep the figure's pose, position "
            "and the rest of the scene unchanged. Do not swap any other figure or re-roll the sheet."
        ),
    ),
    Rule(
        id="R08_prop_size_form_continuity", scope=SCOPE_CROSS, applies_to=_PANEL,
        severity="warning",
        invariant=(
            "A single key prop/vehicle keeps consistent proportions, length and silhouette across all "
            "panels of the run — a blade's length, a craft's hull design (sleek needle vs chunky multi-pod) "
            "must not materially change between panels."
        ),
        check_question=(
            "Compare the silhouette/length/proportion of each recurring key prop or vehicle across panels. "
            "Flag any panel where it materially differs from its form in the other panels and the anchor."
        ),
        evidence=(EV_TARGET, EV_SIBLINGS, EV_CHAR_ANCHOR),
        truth_source="character_anchor + sibling_panels",
        repair_directive=(
            "On {panel} only: rescale/redesign {prop} to match its silhouette/length in the other panels and "
            "the anchor. Keep framing, pose and scene unchanged. Edit only this panel."
        ),
    ),
    Rule(
        id="R13_prop_draw_state_temporal", scope=SCOPE_CROSS, applies_to=_PANEL,
        severity="blocking",
        invariant=(
            "A weapon/prop's draw or active state is continuous and respects beat order across panels — it "
            "cannot be fully drawn in an earlier pre-draw panel then sheathed in the later draw panel; a dead/"
            "extinguished light source stays dark; a cooling/dissipating state shows the transition. State must "
            "not run backward or contradict its established status."
        ),
        check_question=(
            "Using the panels' time order, check each prop's state (sheathed/drawn, lit/dead, hot/cooling). "
            "Flag any panel whose prop state contradicts the beat order or an established status of the same prop "
            "in a sibling panel."
        ),
        evidence=(EV_TARGET, EV_SIBLINGS, EV_STORY, EV_PLANNER),
        truth_source="panel.moment + sibling_panels",
        repair_directive=(
            "On {panel} only: set {prop} to the state its beat requires given the surrounding panels (e.g. keep "
            "the sword sheathed for the pre-draw panel; keep the dead crystal unlit; show the hull cooling with "
            "smoke dissipating). Keep pose, framing, identity unchanged. Edit only this panel."
        ),
    ),

    # ─────────────────────────── A: anchor fidelity ───────────────────────
    Rule(
        id="R02_anchor_identity_marker", scope=SCOPE_ANCHOR, applies_to=_PANEL,
        severity="blocking",
        invariant=(
            "Every defining identity marker the anchor establishes (a signature hair streak, a facial mole/mark "
            "of a specific shape, beard length/braid count, face-paint stripe pattern, a forehead mark of a given "
            "orientation) must be reproduced — present, correctly shaped, correct side — in every panel where that "
            "character appears, never silently dropped, reshaped, or recounted."
        ),
        check_question=(
            "For each character, enumerate the identity markers their anchor shows, then verify each marker is "
            "present and correct (shape, count, side) in this panel. Flag any dropped, reshaped, miscounted, or "
            "side-wrong marker."
        ),
        evidence=(EV_TARGET, EV_CHAR_ANCHOR, EV_SIBLINGS, EV_STORY),
        truth_source="character.look + character_anchor",
        repair_directive=(
            "On {panel} only: restore {character}'s anchor marker {marker} exactly as in the anchor (e.g. add the "
            "white hair streak above the correct temple; set beard length/braid count; match the face-paint layout). "
            "Do not alter pose, expression, framing or other characters. Edit this panel in place."
        ),
    ),
    Rule(
        id="R07_prop_spec_mounting", scope=SCOPE_ANCHOR, applies_to=_BOTH,
        severity="warning",
        invariant=(
            "A character's signature prop/weapon matches its anchor spec in TYPE, key shape detail, finish and "
            "how/where it is worn or mounted — correct weapon class (dadao broadsword vs jian; snub vs long-barrel "
            "revolver), distinctive detail (nine ring-staff finial; ivory cane handle), sheathed at the specified "
            "side, blade reflective not self-luminous. Never replaced by a different class, stripped of its detail, "
            "or mounted/exposed wrongly."
        ),
        check_question=(
            "Compare each signature prop/weapon to its anchor spec: weapon CLASS, the one distinctive detail, finish "
            "(reflective vs glowing), and mounting/sheathing side. Flag any class swap, lost detail, or wrong mounting."
        ),
        evidence=(EV_TARGET, EV_CHAR_ANCHOR, EV_STORY, EV_SIBLINGS),
        truth_source="character.look + character_anchor",
        repair_directive=(
            "On {target} only: correct {prop} to its spec (e.g. enclose the silver blade in its black scabbard slung "
            "at the left waist; top the staff with nine interlocking rings; make the revolver snub-nosed; make the blade "
            "reflect light, not self-emit). Leave pose and everything else unchanged. Edit only this image."
        ),
    ),
    Rule(
        id="R15_location_vantage_state", scope=SCOPE_ANCHOR, applies_to=_BOTH,
        severity="warning",
        invariant=(
            "A location matches its look_description's vantage, defining elements and state — correct altitude/"
            "vantage, required signature features present (city-scale holograms; a ruined/shattered state), no "
            "borrowing of another location's signature props, correct planet/terrain type."
        ),
        check_question=(
            "Check the location against its look_description: is the vantage/altitude right, are the named signature "
            "features present and in the right state (e.g. ruined when ruin is required), and is it free of props that "
            "belong to a different location? Flag mismatches."
        ),
        evidence=(EV_TARGET, EV_LOC_ANCHOR, EV_STORY, EV_SIBLINGS),
        truth_source="location.look (location_anchor) + story.setting",
        repair_directive=(
            "On {target} only: re-render the location to its spec (correct vantage; add the missing signature element "
            "in the required state; remove foreign-location props). Keep correctly placed characters. Edit only this image."
        ),
    ),
    Rule(
        id="R16_anchor_distance_treatment", scope=SCOPE_ANCHOR, applies_to=_BOTH,
        severity="warning",
        invariant=(
            "An anchor whose look_description specifies a DISTANT, low-detail or silhouette treatment (a far cavalry "
            "silhouette with a horse herd; a reflection-bound shape) is rendered at that distance/abstraction with its "
            "required accompanying elements — not promoted into an individuated high-detail foreground portrait, not "
            "detached from the object it should be bound to."
        ),
        check_question=(
            "Does the subject's rendered distance/abstraction match the look_description (distant silhouette vs detailed "
            "foreground; bound-to-object vs floating)? Flag any over-individuation or detachment, and missing accompanying "
            "elements (e.g. the horse herd)."
        ),
        evidence=(EV_TARGET, EV_CHAR_ANCHOR, EV_STORY),
        truth_source="character.look / location.look + panel.moment",
        repair_directive=(
            "On {target} only: render {subject} at the specified distance/abstraction (e.g. a distant low-detail cavalry "
            "silhouette with a dust-swallowed horse herd; the spiral coiling AROUND the coat in the reflection, not floating). "
            "Keep framing and other elements. Edit only this image."
        ),
    ),

    # ─────────────────────────── C: world / story ─────────────────────────
    Rule(
        id="R04_required_entity_present", scope=SCOPE_WORLD, applies_to=_PANEL,
        severity="blocking",
        invariant=(
            "Every entity the panel's moment/characters_present declares as required — a corpse at its location/pose, "
            "a named character with their defining costume item, a required prop/creature, a central crowd/flock — must "
            "be physically present and in its specified state. A canonically required subject must never be silently omitted."
        ),
        check_question=(
            "From characters_present + moment_description, list every entity this panel REQUIRES and confirm each is present "
            "and in the specified state (e.g. corpse slumped at the desk; the relic over the girl; the drone flock). Flag any "
            "that is missing or in the wrong state (e.g. a victim shown alive/standing when they should be a corpse)."
        ),
        evidence=(EV_TARGET, EV_STORY, EV_CHAR_ANCHOR, EV_PLANNER),
        truth_source="panel.moment (characters_present + moment_description)",
        repair_directive=(
            "On {panel} only: add the missing required {entity} in its specified state/location, integrated into the existing "
            "composition and lighting without moving the other elements. Edit this panel only."
        ),
    ),
    Rule(
        id="R05_entity_material_form", scope=SCOPE_WORLD, applies_to=_BOTH,
        severity="blocking",
        invariant=(
            "A supernatural / non-solid / artifact / vehicle entity keeps its canonical material and form (a fire/illusion "
            "construct stays semi-transparent flame; a sentient hat stays a bodiless hat; a spacecraft/fleet stays a vehicle; "
            "a hologram stays translucent). It must never gain solid flesh/fur, a humanoid body, eyes/anatomy, or be rendered "
            "as a living being or solid object it is not."
        ),
        check_question=(
            "For each non-ordinary entity (per story.setting / look), is its MATERIAL and FORM canonical (flame/translucent/"
            "vehicle/hat) rather than solidified into flesh, a humanoid, or a real animal/object? Flag any material/form drift "
            "across panels or vs the anchor."
        ),
        evidence=(EV_TARGET, EV_CHAR_ANCHOR, EV_STORY, EV_SIBLINGS),
        truth_source="story.setting + character.look + character_anchor",
        repair_directive=(
            "On {target} only: re-render {entity} as its canonical form/material (e.g. semi-transparent flame construct, not a "
            "solid furred tiger; a bodiless pointed hat with a stitched mouth, not a monster; the spacecraft/fleet, not a human). "
            "Keep its position, scale and the rest of the scene unchanged. Edit only this image."
        ),
    ),
    Rule(
        id="R09_style_medium_uniformity", scope=SCOPE_WORLD, applies_to=_BOTH,
        severity="warning",
        invariant=(
            "Every anchor and panel is rendered in the story's mandated visual medium (e.g. 2D hand-drawn anime with ink-line "
            "variation and cel-shadow; inked graphic-novel with crisp black outlines). No anchor/panel may be near-photoreal CG "
            "when the style_anchor declares a non-photoreal hand-drawn medium; the whole set stays stylistically consistent."
        ),
        check_question=(
            "Is this image in the mandated medium from style_anchor (matching line/shade treatment of the rest of the set), or is "
            "it off-medium (e.g. photoreal/photobashed when the style is hand-drawn)? Flag medium mismatches; for an off-medium "
            "LOCATION anchor escalate (it clashes once composited)."
        ),
        evidence=(EV_TARGET, EV_STORY, EV_LOC_ANCHOR, EV_SIBLINGS),
        truth_source="story.setting (style_anchor)",
        repair_directive=(
            "On {target} only: restyle into the mandated medium ({style_anchor}) — add the correct ink-line/cel-shadow or crisp "
            "outline treatment, remove photographic grain / real-lens DOF / photoreal skin — while preserving content, composition "
            "and identity. Edit only this image."
        ),
    ),
    Rule(
        id="R10_setting_authenticity", scope=SCOPE_WORLD, applies_to=_BOTH,
        severity="blocking",
        invariant=(
            "All costume, footwear, props, architecture and on-image text are consistent with the stated era/setting/genre — no "
            "modern items in a period scene (sneakers, electric lamps), no out-of-genre architecture, no costume contradicting the "
            "cast spec, and no unrequested baked-in signage/text."
        ),
        check_question=(
            "Scan for anachronisms / out-of-genre elements vs story.setting (modern footwear or lighting in a period scene; wrong-genre "
            "architecture) and any unrequested baked-in text/signage on the image. Flag each."
        ),
        evidence=(EV_TARGET, EV_STORY, EV_CHAR_ANCHOR, EV_LOC_ANCHOR),
        truth_source="story.setting",
        repair_directive=(
            "On {target} only: replace the anachronistic/out-of-genre element with an era- and genre-correct equivalent (e.g. swap "
            "sneakers for period boots; remove the electric lamp; remove unrequested signage text). Keep composition and identity intact. "
            "Edit only this image."
        ),
    ),
    Rule(
        id="R11_cast_gender_subject_type", scope=SCOPE_WORLD, applies_to=_ANCHOR,
        severity="blocking",
        invariant=(
            "Each anchor depicts the subject TYPE and gender the story specifies — a male character reads as male (not a young woman), "
            "a vehicle/fleet 'character' is drawn as that vehicle (not a human pilot). The stated entity type and gender must not be "
            "inverted in the anchor or propagated wrong into panels."
        ),
        check_question=(
            "Does this anchor's subject match the TYPE and gender in its cast/look definition (male vs female; human vs vehicle/creature)? "
            "Flag any inversion."
        ),
        evidence=(EV_TARGET, EV_STORY, EV_SIBLINGS),
        truth_source="character.look (cast definition)",
        repair_directive=(
            "On {anchor} only: re-render the subject as the specified type/gender (e.g. a 19-year-old MALE actor; the 20m silver needle "
            "spacecraft, not a human). Match the style_anchor and the panels. Replace the whole anchor subject; keep the multi-view layout."
        ),
    ),
    Rule(
        id="R14_two_party_action_complete", scope=SCOPE_WORLD, applies_to=_PANEL,
        severity="warning",
        invariant=(
            "When a beat specifies a MUTUAL or two-party action (a simultaneous blade-to-blade standoff; a point-blank contact shot with a "
            "contact point and exit wound; a struggle with named participants and an outcome), ALL specified halves are depicted — not just "
            "one blade, not without the contact/exit geometry, not with a participant's action omitted."
        ),
        check_question=(
            "Does the panel depict ALL halves of the specified mutual/two-party action from moment_description (both blades of the deadlock; "
            "the contact point AND exit wound; every named participant's action)? Flag any missing half."
        ),
        evidence=(EV_TARGET, EV_STORY, EV_SIBLINGS, EV_PLANNER),
        truth_source="panel.moment",
        repair_directive=(
            "On {panel} only: add the missing half of the two-party action (e.g. the second blade stopping at the ribs; the muzzle in "
            "point-blank contact with the exit wound bursting from the back). Preserve correct identities/poses and the scene. Edit only this panel."
        ),
    ),
    Rule(
        id="R17_cast_ethnicity", scope=SCOPE_WORLD, applies_to=_BOTH,
        severity="blocking",
        invariant=(
            "Every visible human matches the ethnicity/cast the setting implies — e.g. a Three-Kingdoms / wuxia / period-China story shows an "
            "East-Asian cast with no Caucasian or other-ethnicity faces unless the story explicitly specifies a mixed/foreign cast. (Low-frequency "
            "in current runs but a known gen-model failure mode — kept as a guaranteed check.)"
        ),
        check_question=(
            "Do all visible human faces match the ethnicity the setting implies? Flag any face whose ethnicity contradicts story.setting "
            "(e.g. a Caucasian face in a Han-Chinese period story) unless the story specifies a mixed/foreign cast."
        ),
        evidence=(EV_TARGET, EV_STORY, EV_CHAR_ANCHOR),
        truth_source="story.setting (cast ethnicity)",
        repair_directive=(
            "On {target} only: re-render the off-ethnicity face(s) to the setting-correct ethnicity while keeping the figure's age, build, "
            "costume, pose and the scene unchanged. Edit only this image."
        ),
    ),

    # ─────────────────────────── D: physical / orientation ────────────────
    Rule(
        id="R06_canonical_moment_orientation", scope=SCOPE_PHYSICAL, applies_to=_PANEL,
        severity="warning",
        invariant=(
            "Each panel depicts the specific action/pose/emotion/camera-orientation its beat specifies — an EXIT beat shows the character "
            "turning away / back-to-camera (not facing in); a wink/upward-gaze beat shows it; an ascending camera reads as climbing (not "
            "descending); a low-crouch firing stance is crouched; a dead-calm turn is calm; a mid-fall beat shows the fall. The depicted moment "
            "must not freeze the wrong instant or invert the intended orientation."
        ),
        check_question=(
            "Does the panel depict the exact moment/orientation in moment_description + the planner note (e.g. exiting = back-to-camera; "
            "ascending camera; low crouch; the fall in progress)? Flag any wrong-instant freeze or inverted orientation — especially a figure "
            "facing the camera when the beat has them leaving/exiting."
        ),
        evidence=(EV_TARGET, EV_STORY, EV_PLANNER, EV_SIBLINGS),
        truth_source="panel.moment + planner.orientation_note",
        repair_directive=(
            "On {panel} only: restage the figure/camera to the specified instant (e.g. turn the character away walking out, back to camera; "
            "pitch the camera to read as ascending; drop into the low crouch; show the hand slipping mid-fall). Preserve identity, costume, "
            "location, lighting. Edit this panel in place."
        ),
    ),
    Rule(
        id="R12_unique_prop_not_duplicated", scope=SCOPE_PHYSICAL, applies_to=_PANEL,
        severity="blocking",
        invariant=(
            "A prop the story/anchor defines as a single unique object (a one-of staff, one weapon) appears at most once per character per "
            "panel; it must never be duplicated into two simultaneous instances within one frame."
        ),
        check_question=(
            "For each unique signature prop, does the character hold exactly one instance in this panel? Flag any panel showing the same unique "
            "prop duplicated (e.g. two staffs)."
        ),
        evidence=(EV_TARGET, EV_CHAR_ANCHOR, EV_STORY),
        truth_source="character.look + universal_physics",
        repair_directive=(
            "On {panel} only: remove the duplicate instance of {prop} so the character holds exactly one; reconnect the shaft and keep the pose "
            "and scene otherwise unchanged. Edit only this panel."
        ),
    ),
    Rule(
        id="R18_human_anatomy_intact", scope=SCOPE_PHYSICAL, applies_to=_PANEL,
        severity="blocking",
        invariant=(
            "Every human figure has intact, correctly-counted anatomy: two arms, two legs, one head, five "
            "fingers per visible hand — no extra / missing / fused / duplicated limbs, hands or feet, and no "
            "rubber-jointed or melted limbs. This holds ESPECIALLY in cluttered regions (overlapping seated "
            "legs, a splinted/bound leg, limbs tangled with props) where a spurious extra limb tends to hide."
        ),
        check_question=(
            "For EACH person, count the visible legs, arms, hands and feet. Flag any figure with an extra or "
            "missing leg / arm / hand / foot, fused or duplicated limbs, or impossibly-bent joints. Look "
            "hardest at cluttered lower-body areas (seated or overlapping legs, a splint, a leg tangled with "
            "a staff / rope / basket): count the actual lower-leg-and-foot ENDS and compare to the number of "
            "people — more ends than 2-per-person seated = an extra limb."
        ),
        evidence=(EV_TARGET, EV_STORY),
        truth_source="universal_human_anatomy",
        repair_directive=(
            "On {panel} only: redraw {character} with correct anatomy — exactly two legs / two arms / the "
            "right number of hands and feet — removing the extra / spurious limb(s). Keep the pose, identity, "
            "costume, props, composition and lighting unchanged. Edit only this panel; do not re-roll the sheet."
        ),
    ),
)


RULES_BY_ID: dict[str, Rule] = {r.id: r for r in RULES}


def rules_for(target: str) -> list[Rule]:
    """Rules that apply to a given artifact kind: ``"anchor"`` or ``"panel"``."""
    return [r for r in RULES if target in r.applies_to]
