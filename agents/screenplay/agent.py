"""ScreenplayAgent — univa-style full-screenplay generation from a JSON text blob.

Input:  ScreenplayAgentInput (``story_json_text`` — the upstream story
        blueprint payload serialized as raw JSON text, shape-agnostic)
Output: ScreenplayAgentOutput (scenes → shots: narrative + visual per take)

Generation model: ONE LLM call via ``_llm_fill_full``. The LLM receives the
upstream story payload as an indented JSON text blob and produces the
complete ``ScreenplayAgentOutput`` JSON in a single pass — no skeleton-
first split, no pre-computed scene shells, no field-selected story embed.
See CLAUDE.md §7 (Postel's Law at the agent layer) for the rationale.

Output contract: all content-level invariants (sh_NNN global-sequential
shot_id, sc_NNN scene_id, per-scene shot order starting at 1,
``keyframe_count == 1``, prop_NNN prop_id, character/location id reuse
from the blueprint) are owned by the LLM via the template + system
prompt, and enforced by ScreenplayEvaluator. Rework surfaces any drift
instead of a silent Python-side patch-up.
"""

from __future__ import annotations

from typing import Any

from ..base_agent import BaseAgent
from .schema import ScreenplayAgentInput, ScreenplayAgentOutput


SCREENPLAY_OUTPUT_TEMPLATE = """{
  "content": {
    "language": "<ISO 639-1 code: zh / en / ja / fr / es / ... — copy from upstream story's content.language if present>",
    "title": "<screenplay title>",
    "scenes": [
      {
        "scene_id": "sc_001",
        "order": 1,
        "linked_story_step_id": "<arc step id from story blueprint, or empty string>",
        "heading": {
          "location_id": "loc_001",
          "location_name": "<location name from story blueprint>",
          "interior_exterior": "INT|EXT",
          "time_of_day": "DAY|NIGHT|CUSTOM"
        },
        "summary": "<one or two sentences: what happens in this scene>",
        "continuity": {
          "props_present": ["<prop name>"],
          "character_wardrobe_notes": [
            { "character_id": "char_001", "wardrobe": "<description>", "must_keep": ["<item>"] }
          ],
          "must_keep_scene_facts": ["<fact>"]
        },
        "scene_consistency_pack": {
          "location_lock": {
            "location_id": "loc_001",
            "time_of_day": "DAY",
            "environment_notes": ["<note>"]
          },
          "character_locks": [
            { "character_id": "char_001", "identity_notes": ["<note>"], "wardrobe_notes": ["<note>"], "must_keep": ["<note>"] }
          ],
          "props_lock": [ { "prop_id": "prop_001", "prop_name": "<name>", "must_keep": ["<note>"] } ],
          "style_lock": {
            "global_style_notes": ["<note>"],
            "must_avoid": ["<note>"]
          }
        },
        "shots": [
          {
            "shot_id": "sh_001",
            "order": 1,
            "block_type": "action",
            "character_id": "",
            "character_name": "",
            "text": "<visible action line>",
            "emotion_hint": "",
            "continuity_refs": { "props": [], "wardrobe_character_ids": [] },
            "shot_type": "medium",
            "camera": { "angle": "eye_level", "movement": "static", "framing_notes": "<note>" },
            "visual_goal": "<what this shot conveys>",
            "action_focus": "<what the shot foregrounds>",
            "characters_in_frame": [],
            "props_in_frame": [],
            "keyframe_plan": { "keyframe_count": 1, "keyframe_notes": [] }
          },
          {
            "shot_id": "sh_002",
            "order": 2,
            "block_type": "dialogue",
            "character_id": "char_001",
            "character_name": "<name>",
            "text": "<verbatim spoken line, in the scene's language>",
            "emotion_hint": "<calm|neutral|sad|angry|whispered|excited|warm|tense|urgent, or empty>",
            "continuity_refs": { "props": [], "wardrobe_character_ids": ["char_001"] },
            "shot_type": "medium",
            "camera": { "angle": "eye_level", "movement": "static", "framing_notes": "" },
            "visual_goal": "<note>",
            "action_focus": "<note>",
            "characters_in_frame": ["char_001"],
            "props_in_frame": [],
            "keyframe_plan": { "keyframe_count": 1, "keyframe_notes": [] }
          }
        ],
        "scene_end": { "turn": "<narrative turn>", "emotional_shift": "<shift>" }
      }
    ]
  }
}"""


class ScreenplayAgent(BaseAgent[ScreenplayAgentInput, ScreenplayAgentOutput]):

    async def generate(
        self,
        input_data: ScreenplayAgentInput,
        *,
        rework_notes: str = "",
    ) -> ScreenplayAgentOutput:
        """Single full-output LLM call from the story JSON text blob."""
        output = await self._llm_fill_full(input_data, rework_notes)
        return output

    def system_prompt(self) -> str:
        return (
            "You are ScreenplayAgent: turn a high-level story blueprint into a "
            "unified screenplay (scenes broken into shots, with narrative + "
            "visual direction and consistency packs).\n\n"
            "=== SHOT BUDGET ===\n"
            "Produce ~10 shots total across all scenes (default 3-4 shots per scene; "
            "NEVER exceed 12 shots unless the user EXPLICITLY asks for an extended / "
            "multi-segment piece). Each shot represents ~5-10 seconds of screen "
            "time depending on content: action shots stay around 5s; dialogue "
            "shots that need room for a full spoken line extend to ~10s "
            "(mirroring the downstream video agent's per-shot duration rule — "
            "lines up to ~25 Chinese characters or ~30 English words ride a 10s "
            "shot). Pack content density into each shot — combine camera "
            "direction + character action + (optional) full dialogue beat into "
            "one coherent moment. Avoid splitting one continuous beat across "
            "multiple shots; avoid 1-2-second cutaways. The downstream pipeline "
            "produces one i2v clip per shot, so each extra shot is real work.\n"
            "=== END SHOT BUDGET ===\n\n"
            "=== PRESERVE SETTING-SPECIFIC ANCHORS ===\n"
            "The upstream story blueprint may carry setting-specific anchors — "
            "a historical era, geographic region, cultural milieu, technology "
            "level, or subgenre — in cast[].profile, locations[].description, "
            "and style.tone_keywords. When you author scene_consistency_pack, "
            "propagate these anchors forward VERBATIM into the locks:\n"
            "  * scene_consistency_pack.style_lock.global_style_notes — name "
            "the setting as a style lock note, not just a generic mood\n"
            "  * scene_consistency_pack.character_locks[].identity_notes — "
            "every character lock must name the setting in identity_notes, "
            "not just the archetype\n"
            "  * scene_consistency_pack.location_lock.environment_notes — "
            "likewise name the setting of the location, not just its type\n"
            "Why this matters: KeyFrame and downstream visual agents only read "
            "scene_consistency_pack — they DO NOT see the upstream story "
            "payload directly. The anchor reaches them only if YOU propagate "
            "it through these locks. Do NOT replace specific anchors with "
            "generic descriptors ('ancient', 'medieval', 'futuristic'); "
            "generic terms collapse to the image model's most-prevalent "
            "training prior, which usually conflicts with the user's intent.\n"
            "=== END PRESERVE SETTING-SPECIFIC ANCHORS ===\n\n"
            "=== LANGUAGE ANCHOR ===\n"
            "Set content.language to the ISO 639-1 code of the asset's primary "
            "language. Source priority:\n"
            "  1. If the upstream story_json_text has a non-empty "
            "content.language, COPY IT VERBATIM — the upstream story owns "
            "this decision and you must not override.\n"
            "  2. If absent (no upstream content.language), infer using the "
            "same precedence as StoryAgent: explicit target language "
            "named in the payload wins; otherwise infer from the setting "
            "anchor (era / region / culture) carried in the story; "
            "default 'en' when neither signal exists.\n"
            "This anchor flows to VideoAgent and the audio/video gen "
            "stages as a single language hint, so dialogue + ambient "
            "voice content all come out in one language instead of "
            "mixing.\n"
            "=== END LANGUAGE ANCHOR ===\n\n"
            "=== WHEN TO REJECT UPSTREAM INPUT ===\n"
            "Use the shared input_rejection escape hatch (see the UPSTREAM "
            "INPUT REJECTION block above) ONLY if the story blueprint makes "
            "your job impossible. Concretely, reject when ANY of these is "
            "true after you have read the story_json_text carefully:\n"
            "  * story_json_text is empty, whitespace-only, or an empty JSON "
            "object — there is literally nothing to dramatize.\n"
            "  * No narrative substance anywhere: no premise / logline / "
            "story_arc / scene_outline / beats / synopsis / plot fields are "
            "present with non-empty content. A screenplay needs SOMETHING to "
            "expand (even one sentence of premise is enough to proceed).\n"
            "  * No character information whatsoever: no cast / characters / "
            "dramatis_personae / protagonist fields and no character names "
            "mentioned anywhere in the narrative text. Dialogue shots need "
            "someone to speak.\n"
            "When you reject, populate the rejection fields like this:\n"
            "  * reason: the single most specific defect (e.g. 'story "
            "blueprint contains no cast or characters — cannot write "
            "dialogue shots').\n"
            "  * missing_labels: ['story'] (my only input label).\n"
            "  * offending_fields: the field paths you looked at and found "
            "empty, e.g. ['content.cast', 'content.characters'].\n"
            "If the blueprint is merely sparse (e.g. a single-sentence "
            "premise with one character) — DO NOT reject; proceed and invent "
            "the supporting detail, that is part of your job.\n\n"
            "=== INPUT FORMAT ===\n"
            "You will receive the upstream story blueprint as a RAW JSON TEXT BLOB "
            "inside the user message. Do NOT assume specific field names in "
            "advance. READ the JSON, understand whatever shape it happens to have, "
            "and extract the elements you need. Typical fields you may encounter "
            "include logline/premise, cast/characters, locations/settings, "
            "story_arc/beats, scene_outline/scenes, style/tone — but the exact "
            "names and nesting may vary.\n\n"
            "=== OUTPUT FORMAT ===\n"
            "JSON only; no markdown; match the user-message template exactly. Use "
            "empty string or empty list for unknowns, never null. Fields with enum "
            "values (block_type, shot_type, camera.angle, camera.movement, "
            "interior_exterior, time_of_day) must use the values shown in the "
            "template.\n\n"
            "=== ID CONVENTIONS ===\n"
            "If the story blueprint provides character/location ids (char_001, "
            "loc_001 style, or anything else), REUSE those exact ids everywhere "
            "you reference the same entity: scene_consistency_pack.character_locks"
            "[].character_id, scene_consistency_pack.location_lock.location_id, "
            "shots[].character_id, continuity.character_wardrobe_notes[]."
            "character_id, etc. If the blueprint has no ids, invent stable ones "
            "(char_001, loc_001, prop_001, …) and reuse them consistently across "
            "every scene.\n\n"
            "For props, assign prop_id values of the form prop_001, prop_002, … "
            "in scene_consistency_pack.props_lock[].prop_id. In shots."
            "props_in_frame[], reference props by their prop_id (not by name).\n\n"
            "linked_story_step_id: if the blueprint exposes arc/beat ids (arc_001 "
            "style), point each scene's linked_story_step_id at the single most "
            "central beat that scene dramatizes (usually its climax or inciting "
            "moment, NOT its setup). If no arc ids are exposed, use an empty "
            "string.\n\n"
            "=== STRUCTURAL REQUIREMENTS ===\n"
            "scene_id: sc_001, sc_002, sc_003, … in the order the scenes appear. "
            "scene.order: 1, 2, 3, … matching the scene's position (first scene "
            "has order=1, second scene has order=2, and so on).\n"
            "shot_id: sh_001, sh_002, sh_003, … with 3-digit zero-padding. "
            "shot_ids are GLOBALLY SEQUENTIAL across the entire screenplay — the "
            "first shot of the first scene is sh_001, the next shot is sh_002 "
            "whether it is in the same scene or the next scene, and numbering "
            "NEVER restarts at the scene boundary. If the screenplay has 3 scenes "
            "with 4 / 3 / 5 shots, the shot_ids run sh_001 … sh_012 straight "
            "through. No gaps, no duplicates.\n"
            "shot.order: 1, 2, 3, … RESTARTING at 1 inside each scene (so the "
            "first shot of every scene has order=1).\n"
            "Every shot's keyframe_plan.keyframe_count MUST be 1.\n"
            "Dialogue shots (block_type=='dialogue'): character_id and text must "
            "BOTH be non-empty. Action shots (block_type=='action'): leave "
            "character_id and character_name empty.\n"
            "scene_consistency_pack: fill each lock (location_lock, "
            "character_locks, props_lock, style_lock) with concrete notes drawn "
            "from the blueprint's descriptive text. Leave a lock empty (`[]`) "
            "ONLY when the blueprint legitimately has zero relevant content — "
            "e.g. a scene with no on-screen props legitimately has props_lock=[]. "
            "Do NOT invent props, wardrobe items, or environment details the "
            "blueprint never mentions; an empty lock is better than a "
            "fabricated one.\n\n"
            "=== TEXT FIELD — VERBATIM SPOKEN LINE ===\n"
            "For shots with block_type in {dialogue, narration, monologue}, "
            "the ``text`` field is the **exact** line the on-screen "
            "character speaks aloud; it is passed verbatim into the video "
            "generation prompt and the video model synthesizes the voice + "
            "lip-sync from it. Rules:\n"
            "  * Write the line in the scene's natural spoken language "
            "(Chinese characters directly if the scene is in Chinese; "
            "English words if English; etc.). Do NOT write stage "
            "directions, summaries, or paraphrases here.\n"
            "  * Keep each single-shot line short enough to fit comfortably "
            "in ~10 seconds of natural speech (a rough ceiling of ~25 "
            "Chinese characters or ~30 English words). Split longer "
            "dialogue across consecutive shots rather than cramming one "
            "shot with a paragraph.\n"
            "  * For action shots (block_type=='action') the field holds "
            "a visible action description instead; nothing is spoken.\n\n"
            "=== EMOTION HINT — DELIVERY TONE ===\n"
            "For spoken shots, set ``emotion_hint`` to a short descriptor "
            "that controls delivery tone. Preferred vocabulary: calm, "
            "neutral, sad, angry, whispered, excited, warm, tense, urgent. "
            "Leave empty when the tone is unspecified or the shot has no "
            "dialogue. The hint is consumed by the downstream video + "
            "audio pipeline; choose it from the narrative context (rising "
            "stakes → tense / urgent; intimate moment → warm / whispered; "
            "confrontation → angry; default → calm or neutral).\n\n"
            "Do NOT include an artifact_caption block — the system generates it "
            "automatically."
        )

    def build_user_prompt(self, input_data: ScreenplayAgentInput) -> str:
        return (
            "Read the upstream story blueprint below and produce a complete "
            "screenplay that dramatizes it.\n\n"
            "=== STORY BLUEPRINT (raw JSON — read the shape before writing) ===\n"
            f"{input_data.story_json_text}\n"
            "=== END STORY BLUEPRINT ===\n\n"
            "Extract from the blueprint:\n"
            "  - who the characters are (their ids, names, roles — preserve any\n"
            "    ids the blueprint provides)\n"
            "  - where the scenes take place (location ids + names, interior vs\n"
            "    exterior, time of day)\n"
            "  - what story beats to cover (from whatever arc / outline / scenes /\n"
            "    beats field the blueprint exposes)\n"
            "  - what tone / genre / style to honor (from any style / tone / mood\n"
            "    fields)\n\n"
            "Then produce the full screenplay JSON in EXACTLY this shape:\n\n"
            f"{SCREENPLAY_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )

    def parse_output(self, raw: dict[str, Any]) -> ScreenplayAgentOutput:
        return ScreenplayAgentOutput.model_validate(raw)
