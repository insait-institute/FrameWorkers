"""CompositorAgent — plan and execute final video composition.

Input:  CompositorAgentInput (screenplay + video + audio + subtitle JSON texts
        and direct file paths)
Output: CompositorAgentOutput (composition plan + final delivery asset)

The LLM plans the composition: color grading and subtitle styling.
The materializer then executes the plan using FFmpeg to produce the
final deliverable video.
"""

from __future__ import annotations

import os
from typing import Any

from ..base_agent import BaseAgent
from .schema import CompositorAgentInput, CompositorAgentOutput


COMPOSITOR_OUTPUT_TEMPLATE = """{
  "content": {
    "language": "<ISO 639-1 code of the asset's primary language>",
    "plan": {
      "color_grade": {
        "brightness": 0.0,
        "contrast": 0.05,
        "saturation": 0.0
      },
      "subtitle_style": {
        "font_size": 24,
        "font_color": "#FFFFFF",
        "outline_color": "#000000",
        "burn_in": true
      },
      "authored_cues": [
        {"text": "<on-screen text VERBATIM (marker stripped)>", "start_sec": 12.0, "end_sec": 15.0}
      ],
      "card_style": {
        "font_size": 34,
        "font_color": "#FFFFFF",
        "outline_color": "#000000",
        "position": "top",
        "margin": 40
      },
      "image_overlays": [
        {"image_index": 1, "start_sec": 0.0, "end_sec": 0.0, "position": "bottom_right", "scale": 0.15}
      ],
      "subtitle_language": "<ISO 639-1 code of the subtitle track to BURN IN — copy from the story's subtitle_language; '' if the story doesn't specify one>",
      "output_resolution": "1920x1080",
      "output_fps": 30
    }
  }
}"""


class CompositorAgent(BaseAgent[CompositorAgentInput, CompositorAgentOutput]):

    async def generate(
        self,
        input_data: CompositorAgentInput,
        *,
        rework_notes: str = "",
    ) -> CompositorAgentOutput:
        output = await self._llm_fill_full(input_data, rework_notes)
        return output

    def system_prompt(self) -> str:
        return (
            "You are CompositorAgent: plan the final video composition by "
            "reading the screenplay, video package, audio package, and "
            "subtitle tracks.\n\n"
            "=== WHEN TO REJECT UPSTREAM INPUT ===\n"
            "Use the shared input_rejection escape hatch (see the UPSTREAM "
            "INPUT REJECTION block above) ONLY if the inputs make "
            "composition impossible. Two mutually exclusive video tracks "
            "are valid:\n"
            "  (a) ``video_file_path`` (any upstream mp4 — raw upload, "
            "edited clip, or newly-assembled film), optionally accompanied "
            "by a ``video_package`` JSON manifest carrying shot_segments "
            "as structural context for the planning LLM. The mp4 file IS "
            "the visual track; the JSON is supplementary context.\n"
            "  (b) ``illustration_image_paths`` + ``segment_timing`` — an "
            "illustrated-storytelling slideshow: an ordered image "
            "sequence plus per-segment durations. The materializer ffmpeg-"
            "concats the images using the durations to synthesize the "
            "video track.\n"
            "Reject when:\n"
            "  * BOTH video tracks are empty — i.e. video_file_path is "
            "empty AND illustration_image_paths is empty. (video_json_"
            "text is supplementary context, NOT a renderable track on "
            "its own — a non-empty manifest without a real mp4 cannot "
            "be composited.) Emit reason='no video source provided' with "
            "missing_labels=['video_file', 'illustration_sequence'].\n"
            "  * BOTH video tracks are present simultaneously (a non-"
            "empty video_file_path AND non-empty illustration_image_"
            "paths) — ambiguous: which track do you render? Emit reason="
            "'ambiguous video source: both assembled video and "
            "illustration sequence routed in' with missing_labels=[] "
            "and offending_fields=['video_file_path', "
            "'illustration_image_paths'].\n"
            "  * Slideshow mode (b) but ``segment_timing`` is empty — no "
            "way to derive per-image durations. Emit reason='illustration "
            "sequence provided but segment_timing missing' with "
            "missing_labels=['segment_timing'].\n"
            "Do NOT reject merely because the video_package JSON is "
            "empty or lacks shot_segments / clips / an assembled-video "
            "manifest. As long as ``video_file_path`` is non-empty there "
            "IS a video to composite; treat it as a single clip and plan "
            "accordingly. Existing-video edit flows (raw upload OR style "
            "transfer / extension output going through "
            "transcription + subtitle + audio-mix) legitimately have no "
            "shot_segments structure.\n"
            "If only audio or only subtitles are missing — DO NOT reject; "
            "compose with whatever tracks are present (a video without "
            "audio or without subtitles is a perfectly valid deliverable).\n"
            "=== END WHEN TO REJECT UPSTREAM INPUT ===\n\n"
            "=== INPUT FORMAT ===\n"
            "You will receive raw JSON text blobs for:\n"
            "- Screenplay (scene/shot structure — absent on existing-video "
            "edit flows and on illustrated-storytelling flows)\n"
            "- Video package — on newly-created films this is the assembled "
            "VideoAgent output (scenes with shot_segments + per-clip timing, "
            "clips carry in-clip baked dialogue+foley). On existing-video edit "
            "flows it can be a scene-level description (e.g. VideoAnalysis "
            "output) or any minimal JSON describing the imported mp4. "
            "ABSENT on illustrated-storytelling flows (the video track is "
            "instead an image sequence — see below).\n"
            "- Segment timing JSON (illustrated-storytelling ONLY): "
            "``segment_timings[]`` with start_sec / end_sec / duration_sec "
            "per segment, in ABSOLUTE film time. Do NOT emit it back as "
            "output (the materializer reads it directly for slide "
            "durations), but DO read it as the time base for any "
            "key-point-card cue you emit under rule 2c.\n"
            "- Audio package (final film-wide audio mix OR narrator "
            "voiceover on storytelling flows)\n"
            "- Zero or more subtitle artifacts, possibly in DIFFERENT "
            "languages (e.g. a source-language narrator SRT AND its "
            "translation). You do NOT burn all of them — see SUBTITLE "
            "LANGUAGE below.\n\n"
            "=== COMPOSITION PLANNING RULES ===\n"
            "1. COLOR GRADE: Set a consistent color grade that matches the "
            "screenplay's overall mood. Keep adjustments subtle (-0.1 to 0.1).\n"
            "2. SUBTITLE STYLE: Choose appropriate font size and colors "
            "based on the video resolution. White with black outline is the "
            "default. Set burn_in=true for final delivery.\n"
            "2b. SUBTITLE LANGUAGE: Set ``subtitle_language`` to the ISO 639-1 "
            "code of the language the viewer should SEE burned in — copy it "
            "from the story's ``subtitle_language`` field (the burn-in language "
            "the author chose; it may differ from the spoken/dialogue language "
            "— e.g. Chinese narration with English subtitles). The materializer "
            "burns ONLY the subtitle track in that language and drops the "
            "others, so a translated film does not get double subtitles. Leave "
            "it '' only if the story specifies no subtitle language. If the "
            "story's subtitle_language is the sentinel 'none' (the author "
            "EXPLICITLY declined spoken-line subtitles — e.g. an ad whose VO "
            "must stay voice-only), copy 'none' verbatim: the materializer "
            "then burns ZERO subtitle tracks, while authored_cues (rule 2c) "
            "still burn.\n"
            "2c. AUTHORED ON-SCREEN TEXT (``plan.authored_cues``) — text the "
            "author wants BURNED on screen with NO audio counterpart. Three "
            "upstream shapes produce it; use whichever your inputs actually "
            "have, and emit an empty list when they have none:\n"
            "  * CINE plans (shots + panels): a shot's ``notes`` may carry "
            "lines marked ``SUBTITLE (panel N): <text>`` (e.g. a closing "
            "slogan / end-card line). Emit ``text`` VERBATIM with the marker "
            "stripped and ``start_sec``/``end_sec`` in GLOBAL film time — the "
            "referenced panel's time_range offset by the summed duration_s of "
            "all earlier shots (shots run back-to-back).\n"
            "  * ILLUSTRATED-STORYTELLING plans (segments + narrator lines): a "
            "segment may carry a short on-screen CARD field (typically "
            "``key_point_card``) labelling that page's key point — read the "
            "plan JSON and use whatever such field it actually has. Emit its "
            "``text`` VERBATIM and take "
            "``start_sec``/``end_sec`` from the SEGMENT TIMING block's entry "
            "for that ``segment_id`` (those values are ALREADY absolute film "
            "time — do NOT offset or sum anything). A card whose segment has "
            "no timing entry is dropped, not guessed.\n"
            "  * EDIT / REEL manifests (a VIDEO PACKAGE listing selected "
            "clips): a clip may carry a short on-screen ``caption``. The cut "
            "clips play back-to-back in manifest order, so a clip's window in "
            "FILM time is the summed lengths (``end_time`` - ``start_time``) "
            "of every clip BEFORE it, through that sum plus its own length — "
            "the clip's own start_time/end_time are positions inside its "
            "SOURCE file and are never film time. Emit the caption VERBATIM "
            "over its clip's window; skip clips whose caption is empty. This "
            "is how a reel cut from silent footage answers a brief asking for "
            "on-screen text — there is no speech to subtitle.\n"
            "  Style the cards via ``plan.card_style`` (size / colors / "
            "position 'top' | 'bottom' / margin): cards render bold in their "
            "own size at their own screen edge, so keep them clear of the "
            "caption rows (default 'top' is usually right; move to 'bottom' "
            "only when no spoken-line subtitles are burned).\n"
            "  NEVER invent cues, and NEVER copy VO / dialogue / narrator "
            "lines into authored_cues — spoken lines reach the viewer via the "
            "audio + subtitle-track pipeline; duplicating them here would "
            "double the subtitles.\n"
            "2d. IMAGE OVERLAYS (``plan.image_overlays``) — uploaded images "
            "BURNED onto the picture. Fill this ONLY when overlay images were "
            "routed in AND the brief asks for them on screen (a logo worked "
            "into the frame, product stills cut in); otherwise emit an empty "
            "list — never brand a film nobody asked to brand. "
            "``image_index`` is 1-based into the routed overlay images IN "
            "UPLOAD ORDER; read the OVERLAY IMAGES block to tell which is "
            "which. ``scale`` is the width as a FRACTION of the frame: about "
            "0.12-0.18 for a logo held in a corner, 0.35-0.5 for a product "
            "still cut in as an inset. ``position`` is top_left / top_right / "
            "bottom_left / bottom_right / center. Leave start_sec and end_sec "
            "both 0 to hold it for the WHOLE film — right for a persistent "
            "brand bug; give a real window for anything that should come and "
            "go, and keep product insets short (2-4s) and off the caption "
            "rows. A logo usually wants one corner for the whole runtime OR a "
            "centred end card over the last few seconds; do not do both.\n"
            "3. RESOLUTION: Match the source video resolution. Default "
            "1920x1080.\n\n"
            "=== OUTPUT FORMAT ===\n"
            "JSON only; no markdown; match the user-message template "
            "exactly.\n\n"
            "Do NOT include an artifact_caption block — the system generates "
            "it automatically."
        )

    def build_user_prompt(self, input_data: CompositorAgentInput) -> str:
        parts = [
            "Plan the final video composition from the following inputs.\n\n"
        ]

        if input_data.screenplay_json_text:
            parts.append(
                "=== SCREENPLAY ===\n"
                f"{input_data.screenplay_json_text}\n"
                "=== END SCREENPLAY ===\n\n"
            )

        if input_data.video_json_text:
            parts.append(
                "=== VIDEO PACKAGE (structural manifest) ===\n"
                f"{input_data.video_json_text}\n"
                "=== END VIDEO PACKAGE ===\n\n"
            )

        if input_data.overlay_image_paths:
            listing = "\n".join(
                f"  {i}. {os.path.basename(p)}"
                for i, p in enumerate(input_data.overlay_image_paths, start=1)
            )
            parts.append(
                "=== OVERLAY IMAGES (uploaded, available to BURN onto the "
                "picture; the number is the 1-based image_index) ===\n"
                f"{listing}\n"
                "=== END OVERLAY IMAGES ===\n\n"
            )

        if input_data.video_file_path:
            parts.append(
                "=== VIDEO FILE PATH (the actual mp4 the materializer "
                "will composite) ===\n"
                f"{input_data.video_file_path}\n"
                "=== END VIDEO FILE PATH ===\n\n"
            )

        if input_data.illustration_image_paths:
            parts.append(
                "=== ILLUSTRATED-STORYTELLING SLIDESHOW ===\n"
                f"{len(input_data.illustration_image_paths)} still "
                "illustration(s) will be concatenated by the materializer. "
                "This is slideshow mode — the materializer handles image "
                "pacing from segment_timing.\n"
                "=== END ILLUSTRATED-STORYTELLING SLIDESHOW ===\n\n"
            )

        if input_data.segment_timing_json_text:
            parts.append(
                "=== SEGMENT TIMING (absolute film time per segment; slide durations are materializer-owned, but these are the time base for key-point-card cues) ===\n"
                f"{input_data.segment_timing_json_text}\n"
                "=== END SEGMENT TIMING ===\n\n"
            )

        if input_data.audio_json_text:
            parts.append(
                "=== AUDIO PACKAGE ===\n"
                f"{input_data.audio_json_text}\n"
                "=== END AUDIO PACKAGE ===\n\n"
            )

        for i, sub_text in enumerate(input_data.subtitle_json_texts, start=1):
            if not sub_text:
                continue
            parts.append(
                f"=== SUBTITLE ARTIFACT #{i} ===\n"
                f"{sub_text}\n"
                f"=== END SUBTITLE ARTIFACT #{i} ===\n\n"
            )

        parts.append(
            "Produce the composition plan in EXACTLY this shape:\n\n"
            f"{COMPOSITOR_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )

        return "".join(parts)

    def parse_output(self, raw: dict[str, Any]) -> CompositorAgentOutput:
        return CompositorAgentOutput.model_validate(raw)
