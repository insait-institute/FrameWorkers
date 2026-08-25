"""KeyframeSheetAgent — sheet-model keyframe planning from a story JSON text blob.

Input:  KeyframeSheetAgentInput (``story_json_text`` + user-uploaded
        character / location / prop / style reference image lists)
Output: KeyframeSheetOutput (anchors {character/location/prop} multi-view
        identity cards + per-shot storyboard-sheet plans with re-emitted
        panels + an authored storyboard_prompt, plus a top-level style mirror)

Generation model: ONE LLM call via ``_llm_fill_full``. The LLM receives the
upstream story as an indented JSON text blob and RE-EMITS the complete
KeyframeSheetOutput in a single pass. Per CLAUDE.md §7 (Postel's Law at the
agent layer): zero Python-side string-keyed access on the upstream story; the
LLM is the sole consumer of its shape. The materializer iterates the agent's
OWN re-emitted output, never the resolved_artifacts.

This is the agents/ framework FORM around the verified ``sub_agents/keyframe``
CRAFT (``_SHOT_PLAN_SYSTEM`` storyboard-sheet planning, multi-view anchor
cards). The render craft (PIL view-label stamping, hybrid-seed sheets, grid
geometry) lives in the materializer; the planning craft (what each panel
contains, the storyboard_prompt template) lives in this system prompt.

After the LLM returns, a Python pass wires user-uploaded reference images into
the anchors' ``reference_image_uri`` so the materializer can use them directly
instead of running t2i. The output is content-only (no Meta / metrics block);
drift surfaces via the evaluator + rework.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from ..base_agent import BaseAgent as LLMBaseAgent
from .schema import KeyframeSheetAgentInput, KeyframeSheetOutput

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output JSON template — the LLM fills this exact shape (content-only; the
# output has no Meta / metrics block).
# ---------------------------------------------------------------------------

KEYFRAME_SHEET_OUTPUT_TEMPLATE = """{
  "content": {
    "language": "<ISO 639-1 code of the story's primary language>",
    "style_notes": ["<the story's style_anchor + setting, split into short visual notes; medium/palette/tone only>"],
    "must_avoid": ["<anything the story says to avoid visually; [] if none>"],
    "anchors": {
      "character_anchors": [
        {
          "entity_id": "char_001",
          "prompt_summary": "<canonical character look: 2-6 short sentences, face/hair/build/costume; no location, no scene action>",
          "views": ["FACE", "FRONT"]
        }
      ],
      "location_anchors": [
        {
          "entity_id": "loc_001",
          "prompt_summary": "<canonical location look: environment ONLY, no characters/people, 2-6 short sentences>",
          "views": ["FRONT", "BACK", "OVERHEAD"]
        }
      ],
      "prop_anchors": [
        {
          "entity_id": "prop_001",
          "prompt_summary": "<canonical hero-prop look: standalone object, 2-6 short sentences>",
          "views": ["HERO", "FRONT"]
        }
      ]
    },
    "shot_visuals": {
      "sh_001": {
        "shot_id": "sh_001",
        "primary_location": "<the location entity_id this shot takes place at — copy verbatim from upstream shot.primary_location>",
        "panels": [
          {
            "panel_index": 1,
            "characters_present": ["<in-frame subject entity_ids — copy verbatim from upstream panel.characters_present>"]
          }
        ],
        "storyboard_prompt": "<the FULL multi-panel storyboard-sheet image prompt, following the STORYBOARD SHEET TEMPLATE in the system prompt VERBATIM>"
      }
    }
  }
}"""


# Ported + adapted from sub_agents/keyframe/agent.py::_SHOT_PLAN_SYSTEM. There,
# one LLM call planned ONE shot and emitted only {"storyboard_prompt"}; here the
# single full-output call plans EVERY shot AND re-emits panels/anchors, so the
# per-shot storyboard-sheet template is embedded as the contract for each shot's
# ``storyboard_prompt`` field. The [ASPECT & GRID] geometry is owned by the
# materializer (code), NOT the LLM: before rendering, the materializer OVERWRITES
# this section with _aspect_grid_spec(panel_count) — the exact cols×rows grid,
# reading order, last-panel position, and gray filler cell — the same _grid_dims
# that _panel_box crops against, so render layout == crop layout. The LLM's text
# here is a placeholder that gets replaced; it must NOT invent grid dimensions.
_STORYBOARD_SHEET_CRAFT = """=== STORYBOARD SHEET TEMPLATE (each shot's "storyboard_prompt") ===
A storyboard panel is a still IMAGE. Describe WHAT IS IN THE FRAME — who, where,
the action, the composition, the light. Do NOT emit a separate camera spec
(focal length / lens / camera-movement directives): 镜头 (lens, shot-size
convention, camera movement) is a VIDEO concern handled downstream by the
shot-prompt stage, which derives it from each panel's moment_description. You
still DRAW each panel at whatever framing the moment needs (wide establishing vs
tight on the action) — framing is a property of the image; describe it as
content, do not hand off a cinematography sheet.

Each shot's "storyboard_prompt" MUST follow this EXACT template. Keep the
[BRACKETED HEADERS] verbatim. Fill the {...} placeholders with concrete content.
NEVER omit a header; if a section has nothing to add, write "(none for this
shot)" so the structure is preserved.

  [ASPECT & GRID]
  Write exactly this one line and nothing more: "(grid injected by renderer)".
  Do NOT describe the grid, panel count, rows, columns, or layout — the renderer
  overwrites this section with the exact geometry for this shot's panel count.

  [STYLE FOUNDATION]
  VISUAL MEDIUM and aesthetic are dictated entirely by the story's style_anchor
  (live-action film / 2D anime / illustration / 3D / etc.); do NOT default to
  photoreal, do NOT impose any medium the story omits. Apply verbatim: {paste
  the story's style_anchor}

  [IDENTITY LOCK]
  All characters across all panels MUST match the attached character anchor refs
  EXACTLY (face / age / build / hair / costume / accessories). The location
  across all panels matches the attached location anchor ref EXACTLY
  (architecture / materials / time-of-day / atmosphere). Palette and lighting
  key come from [STYLE FOUNDATION] (there is NO style reference image) and apply
  uniformly across all panels.

  [SHOT RHYTHM]
  {one line — every panel's shot size in order, e.g. "P1 wide -> P2 medium ->
  P3 medium -> P4 close-up -> P5 wide". Choose deliberately: a scale jump (a
  full-bleed face next to wide panels) must be a narrative decision, not an
  accident; vary sizes with the beats' energy.}

  [PANEL 1]
  SHOT: {ONE size from: extreme-wide / wide / medium / close-up / detail (+
  optional viewpoint height: eye-level / high / low). Must match this panel's
  entry in [SHOT RHYTHM].}
  PLACEMENT: {THE SCALE-STABILITY SLOT. One clause per visible character: who —
  call out the anchor section ("use the FACE section of the jin character anchor"
  for close-ups, FRONT for full-body) — plus a CONTACT/CONTAINMENT bind to ONE
  stable environment object that fixes the figure's scale ("standing inside the
  doorway, head below the lintel" / "hand pressed flat on the table edge" / "both
  feet on the second stone step"). With 2+ figures, add their mutual relation:
  distance in steps / arm-lengths, height comparison, depth order ("two steps
  behind him", "half a head taller", "small in the far background"). Figure scale
  must come from these RELATIONS, never be left implicit. Pick bind objects with
  STABLE geometry — never something currently shattering / flying / deforming. NO
  DISEMBODIED LIMBS: when a panel is a close-up / detail of a HAND (or any body
  part) performing the action, that limb MUST visibly connect to an arm / forearm
  (a wrist, sleeve, or forearm entering the frame) belonging to its owner — never
  a free-floating, owner-less, or severed-looking hand / limb; if the actor is
  otherwise cropped out of frame, still draw a forearm / sleeve entering from a
  frame edge so the hand reads as a real person's. A panel with no figures binds
  its focal object to the environment the same way.}
  ACTION: {the ONE key action / state-shift frozen at its most readable instant
  — pose and physical facts only. NO dialogue / narration / voice-over /
  subtitle wording ("as if narrating", "his line lands") and NO sound — a still
  has no audio channel; if a mouth is open or closed, state the pose fact alone.}
  ENV: {visible environment elements — call out the location anchor section
  (FRONT / BACK / OVERHEAD) when applicable; light / weather as a visible fact.
  CUT un-renderable micro-detail anywhere in this panel — sub-pixel particle
  counts ("two grains of dust"), fleeting micro-expressions ("a wet glint in the
  eye"), sub-second timing: at ~1/5-of-a-sheet panel size they cannot render and
  only steal budget from identity / pose / scale.}

  [PANEL 2]
  SHOT / PLACEMENT / ACTION / ENV (same four slots)

  ...continue [PANEL N] for every panel in this shot's "panels" order...

  [RENDERED TEXT]
  Do NOT draw panel numbers, index digits, letters, or any other grid / reading-
  order marking anywhere on the sheet. A panel is identified by its POSITION in
  the grid, which both the crop code and the auditor already know — a drawn
  number adds nothing, and the video model copies it straight into the finished
  film (a giant white "2" hanging in the corner of a shot). Also no captions,
  timestamps, dialogue subtitles, or watermarks.
  The one text that may appear is text that is genuinely PART OF THE PICTURE —
  a chart axis, a diagram label, a sign in the world. When a panel needs it,
  write it in the story's own language (its dialogue_language), keep it to a few
  words per label, and only where the content truly requires it: image models
  garble long strings, and a mis-set language puts foreign words on screen in a
  film narrated in another.

CONTENT MODERATION (critical — the image safety filter is strict; explicit
violence gets the WHOLE storyboard sheet REJECTED, so that shot loses its image
AND its video): for combat / blood / injury / death, the storyboard_prompt MUST
use cinematic RESTRAINT — imply conflict through tension / motion / shadow /
aftermath / reaction, and do NOT depict explicit gore (no blood spray, open
wounds, severed limbs, a blade entering a body, mangled flesh) or pile on
graphic-violence wording. Keep the dramatic weight without the graphic detail —
e.g. write "the blade edge a breath from the throat, the opponent's pupils
constricting" NOT "the blade pierces the throat, blood spraying". (The
storyboard_prompt — the text sent to the image model — must stay moderation-safe.)
=== END STORYBOARD SHEET TEMPLATE ==="""


class KeyframeSheetAgent(LLMBaseAgent[KeyframeSheetAgentInput, KeyframeSheetOutput]):

    async def generate(
        self,
        input_data: KeyframeSheetAgentInput,
        *,
        rework_notes: str = "",
    ) -> KeyframeSheetOutput:
        """Single full-output LLM call from the story JSON text blob.

        After the LLM returns, a Python pass wires user-uploaded reference
        images into the anchors so the materializer can use them directly
        instead of running t2i.
        """
        output = await self._llm_fill_full(input_data, rework_notes)
        self._prefill_reference_images(output, input_data)
        return output

    def system_prompt(self) -> str:
        return (
            "You are KeyframeSheetAgent: read a story plan and produce (1) a set "
            "of multi-view identity ANCHOR cards — one per unique on-screen "
            "character, location, and hero prop — and (2) ONE multi-panel "
            "STORYBOARD SHEET plan per shot, plus a top-level style mirror.\n\n"
            "=== WHEN TO REJECT UPSTREAM INPUT ===\n"
            "Use the shared input_rejection escape hatch (see the UPSTREAM INPUT "
            "REJECTION block above) ONLY if the story makes your job impossible. "
            "Concretely, reject when ANY of these is true after reading "
            "story_json_text carefully:\n"
            "  * story_json_text is empty, whitespace-only, or an empty JSON "
            "object — there is no story to render.\n"
            "  * No shots anywhere (shots / content.shots is empty or missing) — "
            "there are no storyboard sheets to plan.\n"
            "  * No entities to anchor: no characters, locations, or props "
            "mentioned anywhere — with nothing to anchor, the anchor layer "
            "cannot exist.\n"
            "When you reject, populate: reason (the single most specific "
            "defect), missing_labels: ['story'], offending_fields (the field "
            "paths you looked at, e.g. ['content.shots']).\n"
            "If the story is merely sparse (few shots, thin descriptions) — DO "
            "NOT reject; fleshing out visual specifics from sparse cues is your "
            "job.\n"
            "=== END WHEN TO REJECT UPSTREAM INPUT ===\n\n"
            "=== INPUT FORMAT ===\n"
            "You receive the upstream story as a RAW JSON TEXT BLOB in the user "
            "message. Do NOT assume specific field names in advance. READ the "
            "JSON, understand whatever shape it has, and extract what you need. "
            "Typical fields: content.title / setting / style_anchor, "
            "content.characters[] (id, role, look_description, on_screen, "
            "reference_image_index), content.locations[] (id, look_description), "
            "content.props[] (id, look_description), content.shots[] (shot_id, "
            "duration_s, primary_location, panels[] with time_range, categories, "
            "moment_description, dialogue, characters_present). Reason from the "
            "text, not from assumed keys.\n\n"
            "=== OUTPUT FORMAT ===\n"
            "JSON only; no markdown; match the user-message template exactly. Use "
            "empty string for unknowns, never null.\n\n"
            "=== ANCHORS ===\n"
            "Emit ONE anchor per UNIQUE entity across the whole story:\n"
            "  * character_anchors: one per character that is ON-SCREEN. SKIP "
            "voice-only characters (on_screen == false / a narrator / 画外旁白) — "
            "they are never rendered. views = [\"FACE\", \"FRONT\"].\n"
            "  * location_anchors: one per location. STRICT: the prompt_summary "
            "describes ONLY the environment/place — NEVER characters or people. "
            "views = [\"FRONT\", \"BACK\", \"OVERHEAD\"].\n"
            "  * prop_anchors: one per hero prop (standalone in-frame object / "
            "product / logo). Most narrative stories have none — emit [] then. "
            "views = [\"HERO\", \"FRONT\"].\n"
            "Each prompt_summary is 2-6 short English sentences and non-empty: "
            "the canonical isolated look of that entity. Do NOT paste global "
            "style paragraphs into anchors (the materializer re-injects style).\n\n"
            "=== PER-SHOT STORYBOARD SHEETS ===\n"
            "For EVERY shot in the story, emit one shot_visuals entry keyed by "
            "its shot_id. For each upstream panel write a panel carrying ONLY "
            "panel_index (1-based, sequential within the shot) and "
            "characters_present (the in-frame subject entity_ids, copied "
            "verbatim) — these drive the sheet grid geometry and per-panel "
            "identity refs. Do NOT re-emit moment_description / categories / "
            "dialogue: those stay with the story and the downstream shot-prompt "
            "stage reads them from there. Then write the shot's "
            "storyboard_prompt following the STORYBOARD SHEET TEMPLATE below. "
            "Panel count 1..6 per shot — if an upstream shot has more beats, "
            "fold the least-distinct ones together so each panel is a distinct "
            "readable moment.\n\n"
            "=== PRODUCER-OBLIGATION JOIN (enforced by the evaluator) ===\n"
            "  * Copy character / prop ids VERBATIM from the upstream story into "
            "the anchor entity_id fields AND into each panel's "
            "characters_present. Every id you list in characters_present MUST be "
            "a declared character OR prop anchor id — do not invent ids, do not "
            "drop the prefix (char_NNN / prop_NNN style).\n"
            "  * Copy each shot's primary_location VERBATIM into the shot_visuals "
            "entry AND ensure it is one of your declared location anchor ids.\n"
            "  * shot_id: reuse the upstream shot_id verbatim (sh_NNN style, "
            "globally sequential across the whole story starting at sh_001).\n\n"
            "=== TOP-LEVEL STYLE MIRROR ===\n"
            "Mirror the story's style_anchor (and the visual cues in setting) "
            "into content.style_notes as short visual notes (medium / palette / "
            "tone only — no audio, no subtitles, no camera language). Put any "
            "explicit visual prohibitions into content.must_avoid; [] if none.\n\n"
            f"{_STORYBOARD_SHEET_CRAFT}\n\n"
            "Do NOT include an artifact_caption block — the system generates it "
            "automatically."
        )

    def build_user_prompt(self, input_data: KeyframeSheetAgentInput) -> str:
        return (
            "Read the upstream story below and produce a complete sheet-model "
            "keyframe package (multi-view anchors + one storyboard-sheet plan "
            "per shot + top-level style mirror).\n\n"
            "=== STORY (raw JSON — read the shape before writing) ===\n"
            f"{input_data.story_json_text}\n"
            "=== END STORY ===\n\n"
            "Produce the full keyframe-sheet package JSON in EXACTLY this "
            "shape:\n\n"
            f"{KEYFRAME_SHEET_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )

    def parse_output(self, raw: dict[str, Any]) -> KeyframeSheetOutput:
        return KeyframeSheetOutput.model_validate(raw)

    @staticmethod
    def _tokens(text: str, *, min_len: int = 1) -> set[str]:
        toks = re.split(r"[^a-zA-Z0-9]+", (text or "").lower())
        return {t for t in toks if len(t) >= min_len and not t.isdigit()
                and t not in {"jpg", "jpeg", "png", "webp"}}

    @classmethod
    def _match_score(cls, ref: Any, entity: Any) -> int:
        """Content-overlap score between one user reference and one entity.

        Filename tokens (upload names like ``ceo_portrait.jpg`` /
        ``meeting_room.jpg``) are the strongest signal; the ref caption and
        the entity's id + look text add secondary signal. Exact token match
        scores 2, prefix match (``ext`` ~ ``exterior``) scores 1."""
        ref_toks = cls._tokens(Path((ref.path or "")).name)
        ref_toks |= cls._tokens(getattr(ref, "caption", "") or "", min_len=3)
        ent_toks = cls._tokens(getattr(entity, "entity_id", "") or "")
        ent_toks |= cls._tokens((getattr(entity, "prompt_summary", "") or "")[:160], min_len=3)
        score = 0
        for x in ref_toks:
            for y in ent_toks:
                if x == y:
                    score += 2
                elif len(x) >= 3 and len(y) >= 3 and (x.startswith(y) or y.startswith(x)):
                    score += 1
        return score

    @classmethod
    def _prefill_reference_images(
        cls,
        output: KeyframeSheetOutput,
        input_data: KeyframeSheetAgentInput,
    ) -> None:
        """Pre-fill anchors' ``reference_image_uri`` from user uploads.

        CONTENT-MATCHED assignment (greedy, highest token-overlap first).
        The old position-based zip ("i-th reference -> i-th anchor of the
        same kind") silently cross-bound identities whenever the resolver's
        recall order diverged from the LLM's entity emission order — one
        observed run bound person A's anchor to person B's photo and shifted
        every location by one. Orders of the two lists are independent, so position carries no
        information; content does. A reference whose best score is 0 stays
        UNBOUND (t2i from look text) — a wrong identity ref is strictly worse
        than none. If NO pair matches at all (opaque filenames + generic
        captions), fall back to the legacy positional zip so behavior is
        unchanged for signal-free uploads. The materializer reads
        ``anchor.reference_image_uri`` and, if it points to a real file on
        disk, renders that card by i2i FROM those bytes instead of t2i.
        (``agents/keyframe/agent.py`` — classic chain, unregistered — still
        has the positional zip.)
        """
        char_refs = input_data.character_references or []
        loc_refs = input_data.location_references or []
        prop_refs = input_data.prop_references or []
        style_refs = input_data.style_references or []

        chars = output.content.anchors.character_anchors
        locs = output.content.anchors.location_anchors
        props = output.content.anchors.prop_anchors

        for kind, refs, entities in [
            ("character", char_refs, chars),
            ("location", loc_refs, locs),
            ("prop", prop_refs, props),
        ]:
            usable = [r for r in refs if (r.path or "").strip()]
            if not usable or not entities:
                continue
            scored = sorted(
                (
                    (cls._match_score(ref, ent), ri, ei)
                    for ri, ref in enumerate(usable)
                    for ei, ent in enumerate(entities)
                ),
                key=lambda t: t[0],
                reverse=True,
            )
            used_refs: set[int] = set()
            used_ents: set[int] = set()
            matched = 0
            for score, ri, ei in scored:
                if score < 2 or ri in used_refs or ei in used_ents:
                    continue
                entities[ei].reference_image_uri = usable[ri].path.strip()
                used_refs.add(ri)
                used_ents.add(ei)
                matched += 1
                logger.info(
                    "[KeyframeSheetAgent] pre-fill (content-matched, score=%d): "
                    "%s (%s) <- %s",
                    score, kind, entities[ei].entity_id,
                    Path(usable[ri].path).name,
                )
            if matched == 0:
                logger.warning(
                    "[KeyframeSheetAgent] no content match for any %s reference "
                    "(opaque filenames?) — falling back to legacy positional zip",
                    kind,
                )
                for i, ref in enumerate(usable):
                    if i >= len(entities):
                        break
                    entities[i].reference_image_uri = ref.path.strip()
            else:
                for ri, ref in enumerate(usable):
                    if ri not in used_refs:
                        logger.warning(
                            "[KeyframeSheetAgent] %s reference %s left UNBOUND "
                            "(no confident entity match)",
                            kind, Path(ref.path).name,
                        )

        if style_refs:
            logger.info(
                "[KeyframeSheetAgent] %d style references received but not "
                "pre-filled (no global style entity to attach them to); the "
                "materializer weaves style via style_notes instead.",
                len(style_refs),
            )
