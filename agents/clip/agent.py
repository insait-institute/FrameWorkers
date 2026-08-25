"""ClipAgent — LIGHT assembly planner for the terminal video stage.

Input:  ClipAgentInput (``keyframes_json_text`` — opaque JSON text blob giving
        the shot list + intended durations, shape-agnostic; ``storyboard_sheets``
        + ``shot_prompt_files`` — typed image/file reference lists the
        MATERIALIZER consumes, not the LLM)
Output: ClipAgentOutput (ClipPackage: per-shot ClipPlan{shot_id, duration_sec,
        scene_id} + an overall AssemblyPlan)

Generation model: ONE LLM call via ``_llm_fill_full``. The LLM receives the
keyframe JSON text blob and produces the complete ClipAgentOutput in a single
pass. See CLAUDE.md §7 (Postel's Law at the agent layer): no Python-side
upstream dict walk, no shape assumption, zero string-keyed coupling between
this agent and the producer stages' schemas.

LIGHT stage (MEMORY:project_optimize_keyframe_not_video — the video stage is
pass-through; prompt tuning lives upstream in shot_prompt). The per-shot VIDEO
TEXT PROMPT is AUTHORED UPSTREAM and rides the FILE/PATH channel as a per-shot
``.txt`` artifact — the ClipMaterializer reads it straight off disk, so the LLM
here NEVER touches the prompt text (no paraphrase / drift risk). The LLM only
decides:
  * duration_sec per shot,
  * scene grouping (which consecutive shots cut into one scene),
  * inter-shot transitions.
"""

from __future__ import annotations

from typing import Any

from ..base_agent import BaseAgent
from .schema import ClipAgentInput, ClipAgentOutput


CLIP_OUTPUT_TEMPLATE = """{
  "content": {
    "language": "<ISO 639-1 code of the asset's primary language>",
    "clips": [
      {
        "shot_id": "sh_001",
        "duration_sec": 15,
        "scene_id": "sc_001"
      }
    ],
    "assembly": {
      "shot_order": ["sh_001", "sh_002"],
      "scene_order": ["sc_001"],
      "transitions": [
        {"from_shot_id": "sh_001", "to_shot_id": "sh_002", "transition_type": "cut"}
      ]
    }
  }
}"""


class ClipAgent(BaseAgent[ClipAgentInput, ClipAgentOutput]):

    async def generate(
        self,
        input_data: ClipAgentInput,
        *,
        rework_notes: str = "",
    ) -> ClipAgentOutput:
        """Single full-output LLM call from the two JSON text blobs."""
        output = await self._llm_fill_full(input_data, rework_notes)
        return output

    def system_prompt(self) -> str:
        return (
            "You are ClipAgent: the TERMINAL video-assembly planner. You read "
            "the upstream keyframe-sheet planning document and you produce a "
            "clip package: one render plan per shot plus an overall assembly "
            "plan (scene grouping + transitions).\n\n"
            "You are a LIGHT planner. You do NOT author, copy, or even see the "
            "per-shot video-gen prompt text — that is crafted upstream and is "
            "handled out-of-band by the materializer (it reads each shot's "
            "authored prompt straight off a file and feeds it to the video "
            "model verbatim). Your only creative decisions are per-shot "
            "DURATION, scene GROUPING, and TRANSITIONS.\n\n"
            "=== WHEN TO REJECT UPSTREAM INPUT ===\n"
            "Use the shared input_rejection escape hatch (see the UPSTREAM "
            "INPUT REJECTION block above) ONLY if the upstream makes your job "
            "impossible. Concretely, reject when ANY of these is true after "
            "reading the keyframes JSON carefully:\n"
            "  * keyframes_json_text is empty, whitespace-only, or an empty "
            "JSON object — there is no shot structure to render.\n"
            "  * Zero shots derivable from the keyframes document — with no "
            "shot list, there is nothing to assemble.\n"
            "When you reject, populate: reason (the single most specific "
            "defect), missing_labels (e.g. ['keyframes']), offending_fields "
            "(e.g. ['keyframes.content.shots']).\n"
            "If the upstream is merely sparse (thin keyframe notes) — DO NOT "
            "reject; carry forward what is present.\n"
            "=== END WHEN TO REJECT UPSTREAM INPUT ===\n\n"
            "=== INPUT FORMAT ===\n"
            "You receive ONE raw JSON text blob in the user message: the "
            "upstream keyframes (sheet planning document). Do NOT assume "
            "specific field names in advance. READ the JSON, understand "
            "whatever shape it has, and derive the SHOT LIST + each shot's "
            "intended duration. Typical keyframes fields: content.shot_visuals "
            "keyed by shot_id, each with panels[] and a storyboard_prompt; "
            "content.shots[] may carry duration_s. Reason from the text, not "
            "from assumed keys. The per-shot video-gen prompt TEXT is NOT in "
            "this blob and is NOT your concern — the materializer pairs each "
            "shot's prompt file + storyboard sheet by id out-of-band.\n\n"
            "=== OUTPUT FORMAT ===\n"
            "JSON only; no markdown; match the user-message template exactly. "
            "Use empty string for unknowns, never null.\n\n"
            "=== PER-SHOT DURATION ===\n"
            "Set duration_sec for every clip. Read the upstream shot's "
            "intended duration (keyframes content.shots[].duration_s when "
            "present) and round it to an integer number of seconds the chosen "
            "video backend accepts. Most backends accept 5 or 10; the "
            "Seedance/ARK backend also accepts up to 15. Pick a longer "
            "duration for shots with longer dialogue or extended camera "
            "moves, the shorter one for quick reaction beats. When unsure, "
            "default to 5.\n\n"
            "=== SCENE GROUPING + TRANSITIONS ===\n"
            "Group consecutive shots that share a continuous location / beat "
            "into the same scene_id (sc_001, sc_002, … in order). Most short "
            "films are a single scene — that is fine; put every shot in "
            "sc_001 then. In assembly.transitions, emit ONE entry per "
            "consecutive shot pair (from_shot_id -> to_shot_id) with a "
            "transition_type from {cut, dissolve, fade, soft}; default to "
            "'cut'. assembly.shot_order is the global shot order (the same "
            "sequential sh_NNN order as upstream); assembly.scene_order lists "
            "the scene_ids in cut order.\n\n"
            "=== ID CONVENTIONS ===\n"
            "shot_id: reuse the upstream shot_id verbatim (sh_NNN, globally "
            "sequential starting at sh_001, no gaps). scene_id: sc_NNN, "
            "starting at sc_001. One ClipPlan per upstream shot — no more, no "
            "fewer.\n\n"
            "Do NOT include an artifact_caption block — the system generates "
            "it automatically."
        )

    def build_user_prompt(self, input_data: ClipAgentInput) -> str:
        return (
            "Read the upstream keyframes document below and produce a clip "
            "package.\n\n"
            "=== KEYFRAMES (raw JSON — shot list + panel structure + "
            "durations) ===\n"
            f"{input_data.keyframes_json_text}\n"
            "=== END KEYFRAMES ===\n\n"
            "For every upstream shot, produce ONE clip with a duration_sec and "
            "a scene_id (the prompt text is handled out-of-band — do not emit "
            "it). Then fill the assembly plan (shot_order, scene_order, one "
            "transition per consecutive shot pair).\n\n"
            "Produce the full clip package JSON in EXACTLY this shape:\n\n"
            f"{CLIP_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )

    def parse_output(self, raw: dict[str, Any]) -> ClipAgentOutput:
        return ClipAgentOutput.model_validate(raw)
