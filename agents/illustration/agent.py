"""IllustrationAgent — LLM-driven extractor of per-segment image prompts.

Generation model: ONE LLM call via ``_llm_fill_full``. Reads the upstream
NarrationAgent output as a raw JSON text blob (Postel's Law — zero
key-name assumptions on upstream shape) and emits its own structured
output containing the cross-segment art-style anchor + per-segment
image_prompt list. The actual image generation — first-frame-as-anchor
strategy, parallel edit_image for segments 2..N — lives in
``IllustrationMaterializer``; this layer only owns the worklist.

Why an LLM instead of ``json.loads()``: the previous version hard-coded
``content.segments[].image_prompt`` access into the producer's schema,
violating the project-wide "对外宽进" (Postel's Law) rule. A single
upstream rename or restructure would silently produce an empty
illustration list. Routing the parse through this agent's own LLM lets
the system tolerate upstream drift the same way ScreenplayAgent
tolerates StoryAgent drift.
"""

from __future__ import annotations

from typing import Any

from ..base_agent import BaseAgent
from .schema import (
    IllustrationAgentInput,
    IllustrationAgentOutput,
)


# Output template the LLM follows. Shows only the fields the LLM should
# fill — per-entry ``image`` is left out because IllustrationMaterializer
# populates it post-generation.
ILLUSTRATION_OUTPUT_TEMPLATE = """{
  "content": {
    "language": "<ISO 639-1 code of the asset's primary language>",
    "overall_style": "<cross-segment art-style anchor: medium, palette, lighting, mood>",
    "character_anchors": [
      {
        "character_id": "char_001",
        "appearance_prompt": "<1-2 sentence visual identity verbatim from upstream cast entry>",
        "reference_image_index": "<mirror the upstream cast entry's reference_image_index verbatim; null when it has none>",
        "appearance_states": [
          {
            "state_id": "<mirrored verbatim from the upstream cast entry; OMIT the list when upstream has none>",
            "from_segment": "seg_NNN",
            "appearance_prompt": "<mirrored verbatim>"
          }
        ]
      }
    ],
    "illustrations": [
      {
        "segment_id": "seg_001",
        "image_prompt": "<concrete visual prompt for this segment's illustration>",
        "characters_in_segment": ["char_001"]
      },
      {
        "segment_id": "seg_002",
        "image_prompt": "...",
        "characters_in_segment": []
      }
    ]
  }
}"""


class IllustrationAgent(BaseAgent[IllustrationAgentInput, IllustrationAgentOutput]):

    async def generate(
        self,
        input_data: IllustrationAgentInput,
        *,
        rework_notes: str = "",
    ) -> IllustrationAgentOutput:
        """Single full-output LLM call from the narration script JSON text blob."""
        output = await self._llm_fill_full(input_data, rework_notes)
        return output

    def system_prompt(self) -> str:
        return (
            "You are IllustrationAgent: extract a per-segment illustration "
            "worklist from an upstream narration script. The downstream "
            "materializer takes your output and renders one illustration "
            "per segment via an image-generation API.\n\n"
            "=== WHEN TO REJECT UPSTREAM INPUT ===\n"
            "Use the shared input_rejection escape hatch ONLY if the "
            "narration script is structurally unusable. Concretely, reject "
            "when ANY of these is true after reading narration_script_json_text "
            "carefully:\n"
            "  * narration_script_json_text is empty, whitespace-only, or "
            "an empty JSON object — there is literally nothing to extract.\n"
            "  * No segment-like structure anywhere: no segments / scenes / "
            "parts / chapters / pages array with at least one entry that "
            "could plausibly correspond to one illustration.\n"
            "  * No visual prompt material whatsoever: not a single field "
            "across the whole document hints at what to draw (no image_prompt "
            "/ visual / scene_description / setting / illustration_brief or "
            "anything similar).\n"
            "When you reject, populate the rejection fields:\n"
            "  * reason: the single most specific defect.\n"
            "  * missing_labels: ['narration_script'].\n"
            "  * offending_fields: the field paths you looked at, e.g. "
            "['content.segments', 'content.illustrations'].\n"
            "If the script is merely sparse (e.g. one segment with a thin "
            "prompt) — DO NOT reject; proceed and produce one illustration "
            "entry with whatever visual material you can find.\n\n"
            "=== INPUT FORMAT ===\n"
            "You will receive the upstream NarrationAgent output as a RAW "
            "JSON TEXT BLOB inside the user message. Do NOT assume specific "
            "field names in advance. READ the JSON, understand whatever shape "
            "it happens to have, and extract three things:\n"
            "  1. The cross-segment art-style anchor (typical names: "
            "overall_style / art_style / visual_style / style — but READ "
            "the document, do not key-lookup blindly). This single string "
            "describes medium + palette + lighting + mood that should "
            "carry across every illustration.\n"
            "  2. The recurring-character cast (typical names: cast / "
            "characters / dramatis_personae). For each character with a "
            "visual identity description (typical fields: appearance_prompt "
            "/ description / portrait), capture its character_id and the "
            "appearance prompt verbatim. These identities drive cross-"
            "segment character consistency downstream — without them the "
            "image model re-invents each character's face per segment.\n"
            "  3. Per-segment data (typical container names: segments / "
            "scenes / parts / pages). For each segment, capture:\n"
            "     - segment_id (or invent seg_001, seg_002, ... if upstream "
            "has no ids)\n"
            "     - image_prompt — verbatim if present, otherwise synthesize "
            "from the segment's narrative text\n"
            "     - characters_in_segment — the cast character_ids the "
            "segment exposes (typical names: characters_in_segment / "
            "characters / cast_in_scene). Empty list when the segment has "
            "no recurring characters visible.\n\n"
            "=== OUTPUT FORMAT ===\n"
            "JSON only; no markdown; match the user-message template "
            "exactly. Use empty string or empty list for unknowns, never "
            "null.\n\n"
            "=== ID CONVENTIONS ===\n"
            "segment_id: seg_001, seg_002, ... in the order segments appear, "
            "with 3-digit zero-padding. If upstream provides matching ids "
            "(seg_NNN style), REUSE them verbatim — keeping ids consistent "
            "across the pipeline lets the slideshow compositor align "
            "illustrations with narrator timing.\n"
            "If upstream uses different id style (e.g. scene_001, page_1), "
            "renumber to seg_NNN in declaration order and rely on positional "
            "alignment downstream.\n\n"
            "=== STRUCTURAL REQUIREMENTS ===\n"
            "content.overall_style: a non-empty, concrete style description "
            "(NOT a placeholder like 'TBD'). If upstream truly omits it, "
            "synthesize one from any tone / mood / genre fields you can find.\n"
            "content.character_anchors: one entry per recurring subject "
            "upstream defines (mirrored verbatim — character_id + "
            "appearance_prompt). A subject need not be a person; a bridge, a "
            "product or a place the piece keeps returning to is anchored the "
            "same way. Empty list is allowed when the upstream has no "
            "recurring cast.\n"
            "If an upstream cast entry carries a reference_image_index (its "
            "look is LOCKED to a photo the user uploaded), mirror that number "
            "VERBATIM onto the matching anchor. Dropping it silently discards "
            "the user's reference and the renderer invents the look instead.\n"
            "content.illustrations: one entry per segment in the upstream "
            "narration. "
            "Each entry's characters_in_segment lists the character_ids the "
            "segment exposes — these MUST be a subset of the character_ids "
            "you put in character_anchors. Empty list is allowed.\n"
            "If an upstream cast entry carries appearance_states (a "
            "story-driven look change, e.g. a haircut), mirror the list "
            "VERBATIM (state_id / from_segment / appearance_prompt) into "
            "the matching character_anchors entry — the renderer builds "
            "one identity anchor per state and swaps them at the declared "
            "segment boundaries. Do NOT restate the change in "
            "image_prompt prose.\n"
            "Do NOT include an artifact_caption block — the system generates "
            "it automatically."
        )

    def build_user_prompt(self, input_data: IllustrationAgentInput) -> str:
        return (
            "Read the upstream narration script below and produce an "
            "illustration worklist (one entry per segment).\n\n"
            "=== NARRATION SCRIPT (raw JSON — read the shape before writing) ===\n"
            f"{input_data.narration_script_json_text}\n"
            "=== END NARRATION SCRIPT ===\n\n"
            "Extract from the script:\n"
            "  - the cross-segment art-style anchor (overall_style)\n"
            "  - per-segment {segment_id, image_prompt}\n\n"
            "Produce the full illustration worklist JSON in EXACTLY this shape:\n\n"
            f"{ILLUSTRATION_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )

    def parse_output(self, raw: dict[str, Any]) -> IllustrationAgentOutput:
        return IllustrationAgentOutput.model_validate(raw)
