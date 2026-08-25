"""HighlightAgent — select and compile highlight clips from video.

Input:  HighlightAgentInput (source video + optional analysis + criteria)
Output: HighlightAgentOutput (selected clips + compiled highlight reel)

The LLM analyzes the video (using analysis data if available) and selects
the best segments matching the given criteria.  The materializer then
clips and compiles them into a highlight reel.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

from ..base_agent import INPUT_REJECTION_RULE, BaseAgent, _maybe_parse_rejection
from ..common_schema import UpstreamInputRejected
from ..video_analysis.agent import _extract_sample_frames, _ffprobe_duration_sec
from .schema import HighlightAgentInput, HighlightAgentOutput


HIGHLIGHT_OUTPUT_TEMPLATE = """{
  "content": {
    "language": "<ISO 639-1 code of the asset's primary language>",
    "criteria": "<the selection criteria applied, as read from the brief>",
    "target_duration_s": "<the reel length the brief asked for, in seconds; 0 if it named none>",
    "clips": [
      {
        "clip_id": "clip_001",
        "source_video": "<the exact SOURCE path this segment is cut from>",
        "start_time": 5.0,
        "end_time": 12.5,
        "reason": "<why this segment is a highlight>",
        "caption": "<short on-screen line for this clip, or \\"\\" if the brief asked for no on-screen text>"
      }
    ]
  }
}"""


# Frame budget per source when a PACK (N>1) is routed in — keeps the
# multimodal attachment set bounded while still showing every clip.
_PACK_FRAMES_PER_SOURCE = 6
# Hard ceiling on TOTAL attached frames across all sources — the per-source
# budget alone still scaled with pack size and hit the gateway's payload cap.
_PACK_FRAMES_TOTAL_MAX = 48


class HighlightAgent(BaseAgent[HighlightAgentInput, HighlightAgentOutput]):

    async def generate(
        self,
        input_data: HighlightAgentInput,
        *,
        rework_notes: str = "",
    ) -> HighlightAgentOutput:
        system = INPUT_REJECTION_RULE + self.system_prompt()
        paths = [p for p in (input_data.source_video_paths or []) if p]
        # Attach evenly-sampled TIMESTAMPED frames per source + each exact
        # duration so the model actually SEES what it selects from (blind
        # timestamp picking was the pre-2026-06 defect). A footage pack gets
        # every clip sampled, with frames labelled by source file so the
        # model can attribute each selection. Sample budget per clip shrinks
        # as the pack grows, keeping the attachment set bounded.
        with tempfile.TemporaryDirectory(prefix="fw_highlight_") as frames_dir:
            per_source: list[tuple[str, list[tuple[str, float]], float | None]] = []
            for idx, path in enumerate(paths):
                sub = os.path.join(frames_dir, f"src_{idx:02d}")
                os.makedirs(sub, exist_ok=True)
                frames = _extract_sample_frames(path, sub)
                per_src_budget = max(
                    2, min(_PACK_FRAMES_PER_SOURCE,
                           _PACK_FRAMES_TOTAL_MAX // max(1, len(paths)))
                )
                if len(paths) > 1 and len(frames) > per_src_budget:
                    step = max(1, len(frames) // per_src_budget)
                    frames = frames[::step][:per_src_budget]
                per_source.append((path, frames, _ffprobe_duration_sec(path)))
            user = self.build_user_prompt(input_data, per_source=per_source)
            if rework_notes:
                user += self._rework_section(rework_notes)
            media = [
                {"type": "image", "path": fpath}
                for _p, frames, _d in per_source for fpath, _ts in frames
            ]
            raw = await self.llm.chat_json(
                system, user,
                max_tokens=int(os.getenv("FW_MAX_TOKENS", "65536")),
                media_attachments=media or None,
            )
            rejection = _maybe_parse_rejection(raw)
            if rejection is not None:
                raise UpstreamInputRejected(rejection)
            return self.parse_output(raw)

    def system_prompt(self) -> str:
        return (
            "You are HighlightAgent: select the best highlight segments "
            "from a video based on given criteria.\n\n"
            "=== WHEN TO REJECT UPSTREAM INPUT ===\n"
            "Use the shared input_rejection escape hatch (see the UPSTREAM "
            "INPUT REJECTION block above) ONLY if the inputs make "
            "highlight selection impossible. Concretely, reject when:\n"
            "  * source_video_paths is empty — there is "
            "no video to extract highlights from.\n"
            "When you reject, populate the rejection fields like this:\n"
            "  * reason: e.g. 'source_video_paths is empty — no video to "
            "extract highlights from'.\n"
            "  * missing_labels: ['source_video'] (the video_analysis "
            "label is optional).\n"
            "  * offending_fields: ['source_video_paths'].\n"
            "If no brief was routed in, or it is vague (e.g. 'best "
            "moments') — DO NOT reject; default to selecting the most "
            "visually interesting segments. If the analysis_json_text is empty — "
            "DO NOT reject; the analysis is purely an optional "
            "augmentation, you can select highlights from the video "
            "directly.\n"
            "=== END WHEN TO REJECT UPSTREAM INPUT ===\n\n"
            "=== YOUR TASK ===\n"
            "You are given evenly-sampled, TIMESTAMPED frames from the "
            "video, the video's exact DURATION, optionally a structured "
            "analysis, and — when one was routed in — the user's own BRIEF. "
            "The brief is where the job is actually specified: read it for "
            "what counts as a highlight, what to throw away, the mood to cut "
            "for, and HOW LONG the finished reel should run. Restate what you "
            "read as ``criteria``, and put the requested runtime in "
            "``target_duration_s`` (0 if the brief names none).\n"
            "Select the segments that best match those criteria. "
            "For each clip:\n"
            "1. clip_id: clip_NNN (3-digit zero-padded, starting at "
            "clip_001).\n"
            "2. start_time / end_time: in seconds. Each clip should be "
            "at least 2 seconds and at most 30 seconds.\n"
            "3. reason: explain why this segment is a highlight.\n"
            "4. caption: a SHORT on-screen line for this clip — 2-6 words, "
            "in the language the brief asked for. Write one ONLY when the "
            "brief asks for subtitles / captions / on-screen text; otherwise "
            "leave it \"\". Caption what is on screen or the feeling of the "
            "moment (\"First light on the ridge\"), never a description of "
            "your edit (\"best sunset shot\"), and never a full sentence "
            "that would crowd the frame. Either every clip gets one or none "
            "do — captions that appear for half a reel read as a bug.\n\n"
            "=== SELECTION RULES ===\n"
            "- Select 3-10 clips typically, sorted by position in video.\n"
            "- RUNTIME: when the brief asks for a length, the selected "
            "clips' durations must ADD UP to it (within about 15%). A reel "
            "half the requested length is a failed job, not a tasteful edit "
            "— keep selecting until the budget is filled, going wider across "
            "the sources and extending the strongest moments.\n"
            "- Clips should not overlap.\n"
            "- Prefer clips that are self-contained and visually "
            "interesting.\n"
            "- If VIDEO ANALYSIS was provided AND the criteria targets "
            "narrative / content concepts (plot beats, reversals, "
            "emotional peaks, character interactions), FIRST consider "
            "scenes where `is_climax_candidate` is true, then sort "
            "remaining candidates by `tension_score` descending. Don't "
            "blindly pick top-N by tension for purely visual criteria "
            "(action choreography, VFX, kinetic B-roll) — those can come "
            "from anywhere in the video.\n\n"
            "=== OUTPUT FORMAT ===\n"
            "JSON only; no markdown; match the user-message template "
            "exactly.\n\n"
            "Do NOT include an artifact_caption block — the system "
            "generates it automatically."
        )

    def build_user_prompt(
        self,
        input_data: HighlightAgentInput,
        per_source: list[tuple[str, list[tuple[str, float]], float | None]] | None = None,
    ) -> str:
        """User message listing EVERY source with its own duration + frame
        timestamps, so a selection can name the file it belongs to."""
        per_source = per_source or []
        parts = [f"Sources routed in: {len(per_source)}\n\n"]
        if input_data.brief_json_text:
            parts.append(
                "=== USER BRIEF (raw JSON — the selection criteria, what to "
                "discard, and the wanted runtime all live here; read it, do "
                "not assume field names) ===\n"
                f"{input_data.brief_json_text}\n"
                "=== END USER BRIEF ===\n\n"
            )
        else:
            parts.append(
                "No brief was routed in — select the most visually "
                "interesting moments and set target_duration_s to 0.\n\n"
            )
        for path, frames, duration_s in per_source:
            parts.append(f"=== SOURCE: {path} ===\n")
            if duration_s is not None:
                parts.append(
                    f"VIDEO DURATION: {duration_s:.2f}s — clip times for THIS "
                    f"source must lie within [0, {duration_s:.2f}].\n"
                )
            if frames:
                ts_lines = "\n".join(
                    f"  Frame {i + 1}: timestamp {ts:.2f}s"
                    for i, (_p, ts) in enumerate(frames)
                )
                parts.append(
                    "=== ATTACHED FRAME TIMESTAMPS ===\n"
                    f"{len(frames)} sampled frames from THIS source follow, in "
                    f"this order, attached after any earlier source's frames. "
                    f"Ground your selections in what they actually show:\n"
                    f"{ts_lines}\n"
                    "=== END ATTACHED FRAME TIMESTAMPS ===\n"
                )
            parts.append(f"=== END SOURCE: {path} ===\n\n")

        if len(per_source) > 1:
            parts.append(
                "=== FOOTAGE-PACK SELECTION RULES ===\n"
                "These sources are RAW, UNCURATED material: some clips are "
                "blurry, some are near-duplicates of another clip, some are "
                "long and uneventful. Your job is curation:\n"
                "  * Select ACROSS sources — never assume the material is one "
                "timeline, and never take everything from one file.\n"
                "  * Every clip MUST carry ``source_video`` = the exact SOURCE "
                "path it is cut from, and start/end LOCAL to that file.\n"
                "  * DROP a source that is out of focus / smeared, DROP the "
                "weaker of two clips showing the same moment, and DROP "
                "static uneventful stretches — say so in ``reason``.\n"
                "  * Order the surviving clips for rhythm (strong opening, "
                "varied subjects, strongest beat late), not by file order.\n"
                "=== END FOOTAGE-PACK SELECTION RULES ===\n\n"
            )

        if input_data.analysis_json_text:
            parts.append(
                "=== VIDEO ANALYSIS (use for informed selection) ===\n"
                f"{input_data.analysis_json_text}\n"
                "=== END ANALYSIS ===\n\n"
            )

        parts.append(
            "Select highlight clips in EXACTLY this shape:\n\n"
            f"{HIGHLIGHT_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )

        return "".join(parts)

    def parse_output(self, raw: dict[str, Any]) -> HighlightAgentOutput:
        out = HighlightAgentOutput.model_validate(raw)
        # clip_id is a PURE positional index — the evaluator requires
        # ``clip_NNN`` strictly increasing, i.e. it carries no LLM decision,
        # only order. Derive it here by position instead of trusting the LLM
        # to author every one (it occasionally drops a clip_id, tripping the
        # structural check + an otherwise-needless rework round). Pure
        # derivation of a field the LLM was never meaningfully deciding.
        for i, clip in enumerate(out.content.clips, start=1):
            clip.clip_id = f"clip_{i:03d}"
        return out
