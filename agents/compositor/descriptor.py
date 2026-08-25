"""CompositorAgent descriptor — built from a single AgentSpec."""

from __future__ import annotations

import json

from pydantic import BaseModel

from ..common_schema import ResolvedArtifactEntry
from ..descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import CompositorAgent
from .evaluator import CompositorEvaluator
from .labels import (
    INPUT_LABEL_AUDIO_FILE,
    INPUT_LABEL_AUDIO_PACKAGE,
    INPUT_LABEL_ILLUSTRATION_SEQUENCE,
    INPUT_LABEL_OVERLAY_IMAGES,
    INPUT_LABEL_NARRATIVE_PLAN,
    INPUT_LABEL_SEGMENT_TIMING,
    INPUT_LABEL_SUBTITLE_TRACKS,
    INPUT_LABEL_VIDEO_FILE,
    INPUT_LABEL_VIDEO_PACKAGE,
)
from .materializer import CompositorMaterializer
from .schema import CompositorAgentInput


def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    screenplay = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_NARRATIVE_PLAN)
    )
    video_pkg = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_VIDEO_PACKAGE)
    )
    video_file = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_VIDEO_FILE)
    )
    audio_pkg = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_AUDIO_PACKAGE)
    )
    audio_file = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_AUDIO_FILE)
    )
    subtitle_entries = ResolvedArtifactEntry.coerce_list(
        resolved_artifacts.get(INPUT_LABEL_SUBTITLE_TRACKS)
    )
    subtitle_json_texts = [
        json.dumps(e.payload, ensure_ascii=False, indent=2)
        for e in subtitle_entries
        if e.payload
    ]

    # Slideshow mode — an illustrated-storytelling chain routes its
    # IllustrationAgent output (one image artifact per segment) through
    # the [illustration_sequence] collection label, and NarratorAgent's
    # segment_timing JSON through [segment_timing]. We sort the image
    # paths by their embedded ``seg_NNN`` token so the materializer
    # iterates them in render order (InputResolver does not guarantee
    # collection-label ordering).
    illustration_entries = ResolvedArtifactEntry.coerce_list(
        resolved_artifacts.get(INPUT_LABEL_ILLUSTRATION_SEQUENCE)
    )
    illustration_image_paths = _sort_image_paths_by_segment(
        [e.path for e in illustration_entries if e.path]
    )

    timing = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_SEGMENT_TIMING)
    )
    segment_timing_json_text = (
        json.dumps(timing.payload, ensure_ascii=False, indent=2)
        if timing.payload else ""
    )

    overlays = ResolvedArtifactEntry.coerce_list(
        resolved_artifacts.get(INPUT_LABEL_OVERLAY_IMAGES)
    )

    return CompositorAgentInput(
        overlay_image_paths=[o.path for o in overlays if o.path],
        screenplay_json_text=json.dumps(
            screenplay.payload or {}, ensure_ascii=False, indent=2
        ),
        video_json_text=json.dumps(
            video_pkg.payload or {}, ensure_ascii=False, indent=2
        ) if video_pkg.payload else "",
        audio_json_text=json.dumps(
            audio_pkg.payload or {}, ensure_ascii=False, indent=2
        ) if audio_pkg.payload else "",
        subtitle_json_texts=subtitle_json_texts,
        # Binary artifact paths come from their dedicated ``*_file``
        # labels, NOT from the sibling ``*_package`` entries — the
        # InputResolver routes mp4/wav files into ``*_file`` and JSON
        # manifests into ``*_package`` based on each label's description.
        video_file_path=video_file.path or "",
        audio_file_path=audio_file.path or "",
        illustration_image_paths=illustration_image_paths,
        segment_timing_json_text=segment_timing_json_text,
    )


def _sort_image_paths_by_segment(paths: list[str]) -> list[str]:
    """Order illustration paths by their embedded ``seg_NNN`` token.

    IllustrationMaterializer writes each image as
    ``illustration_seg_NNN.png`` via sys_id, so the segment order is
    recoverable from the filename without re-fetching captions. Paths
    without a parseable segment token sink to the end in their original
    relative order.
    """
    import re
    _SEG_RE = re.compile(r"seg_(\d+)")

    def _key(p: str) -> tuple[int, int, str]:
        m = _SEG_RE.search(p)
        if m:
            return (0, int(m.group(1)), p)
        return (1, 0, p)

    return sorted(paths, key=_key)


def build_captions(agent_id: str, output_dict: dict) -> dict:
    content = output_dict.get("content", {})
    plan = content.get("plan", {})
    res = plan.get("output_resolution", "?")
    return {
        agent_id: {
            "caption": (
                f"Final composited video ({res}): audio mix, subtitle "
                f"burn-in. Ready for delivery."
            ),
            "scope": "global",
        },
        "compositor_final": {
            "caption": (
                "Final delivered video binary (mp4) — the complete "
                "composited output with audio mix and (optional) "
                "subtitle burn-in. Terminal deliverable of the creative "
                "pipeline."
            ),
            "scope": "global",
        },
    }


def materializer_factory(services: dict) -> CompositorMaterializer:
    return CompositorMaterializer(
        compositor_service=services["compositor_service"]
    )


SPEC = AgentSpec(
    agent_id="CompositorAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_NARRATIVE_PLAN,
            cardinality="single",
            optional=True,
            description=(
                "Optional narrative plan of the film — one of: a "
                "screenplay; the shot-rich story plan from a story brain "
                "(the cinematic chain has no separate screenplay step); or "
                "the illustrated-storytelling NARRATION SCRIPT (segments + "
                "narrator lines + optional per-segment on-screen key-point "
                "cards) that drives a slideshow flow. Targets the narrative "
                "SCRIPT / PLAN document, not an image or render manifest. "
                "Needed whenever the plan carries authored on-screen text "
                "(slogan / end-card / key-point cards) — those cues can only "
                "be burned if this plan is routed in. When genuinely absent "
                "the agent plans the composition from the video_package or "
                "illustration_sequence alone."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_VIDEO_PACKAGE,
            cardinality="single",
            optional=True,
            description=(
                "Assembled video's JSON manifest — scenes, "
                "shot_segments, per-clip timing. LLM reads this to "
                "plan transitions and grade against the video "
                "structure. Targets the JSON/manifest artifact "
                "specifically, NOT the mp4 file. Optional — mutually "
                "exclusive with illustration_sequence; exactly one of "
                "{video_package, illustration_sequence} must be present "
                "(the visual track is either an assembled video or a "
                "still-image slideshow)."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_VIDEO_FILE,
            cardinality="single",
            optional=True,
            description=(
                "Any upstream-produced mp4 video file on disk (binary "
                "artifact, mime=video/mp4) that should serve as the "
                "visual track of the final composition. Includes: a raw "
                "user-uploaded video (intake step), an edited video "
                "(style transfer / video extension "
                "output), or a newly-assembled multi-shot film. The "
                "materializer reads its path and passes it to ffmpeg "
                "for composition; when no [video_package] manifest "
                "with shot_segments is also present the composition "
                "treats it as a single clip. Targets the mp4 binary "
                "specifically, NOT the JSON manifest. When BOTH raw source "
                "footage and an EDITED / ASSEMBLED result are present (an "
                "edit flow: N uploaded clips plus the reel cut from them), "
                "pick the EDITED result — the raw clips are that edit's "
                "inputs, never the deliverable's visual track. Optional — "
                "absent when the visual track is an "
                "illustration_sequence slideshow."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_ILLUSTRATION_SEQUENCE,
            cardinality="collection",
            optional=True,
            description=(
                "Ordered per-segment still illustrations (png images) "
                "for a slideshow-style video track. Mutually exclusive "
                "with video_package / video_file — present when the "
                "visual track is still images rather than an assembled "
                "clip. Every image is burned as one slide whose "
                "on-screen duration is driven by segment_timing. These are "
                "FINAL rendered illustration PAGES from the illustration stage "
                "(illustrated-storytelling / slideshow flows) — NOT storyboard "
                "or keyframe sheets, which are intermediate inputs to video "
                "generation and never form a compositor visual track."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_SEGMENT_TIMING,
            cardinality="single",
            optional=True,
            description=(
                "Per-segment timing manifest (JSON: "
                "``content.segment_timings = [{segment_id, start_sec, "
                "end_sec, duration_sec, line_ids}, ...]``). Required "
                "whenever illustration_sequence is present — tells the "
                "compositor how long each illustration stays on screen "
                "so the image sequence aligns with the accompanying "
                "audio."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_OVERLAY_IMAGES,
            cardinality="collection",
            optional=True,
            description=(
                "OPTIONAL: uploaded image FILES (PNG/JPG) to BURN ONTO the "
                "picture — a brand logo, a product still. Each entry's path "
                "points at the file on disk, not at a JSON descriptor; match "
                "by mime=image/*, include every one, in upload order. Present "
                "when the user attached images AND asked for them on screen "
                "(a logo worked into the frame, products cut in). NOT the "
                "reference images a generative chain draws FROM — those reach "
                "the picture by being rendered into keyframes; these are "
                "composited over finished frames, which is the only way a mark "
                "can appear in a film that was CUT rather than generated."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_AUDIO_PACKAGE,
            cardinality="single",
            optional=True,
            description=(
                "Final-audio-mix JSON envelope (planning manifest; "
                "carries no audio asset fields — the wav is a separate "
                "binary artifact). Optional — present when a final "
                "mixed audio track is in the plan. Targets the JSON / "
                "manifest artifact specifically, NOT the wav file."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_AUDIO_FILE,
            cardinality="single",
            optional=True,
            description=(
                "The final mixed wav audio file on disk (binary "
                "artifact, mime=audio/wav). Optional — present when a "
                "final mixed audio track is in the plan. Materializer "
                "muxes this onto the video via ffmpeg. Targets the wav "
                "binary, NOT the JSON descriptor."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_SUBTITLE_TRACKS,
            cardinality="collection",
            optional=True,
            description=(
                "Optional subtitle artifacts (SRT cues) to burn into the "
                "video. Zero, one, or many — resolver routes every "
                "subtitle-shaped artifact here so bilingual / "
                "multilingual plans can supply one artifact per language "
                "(e.g. a source-language SRT + a translated SRT, both "
                "burned simultaneously)."
            ),
        ),
    ],
    output_description=(
        "final_video (composited MP4 with inter-shot transitions and "
        "final encoding; carries a final audio mix only when an audio "
        "track was supplied upstream, and burned subtitle track(s) only "
        "when subtitle artifact(s) were supplied upstream)."
    ),
    purpose_and_trigger=(
        """Mux a video track + optional final audio + optional subtitle track(s) into a polished final mp4 with inter-shot transitions and final encoding. Trigger: terminal step for any plan that produces (a) a multi-shot assembled film from a screenplay-driven pipeline, (b) a slideshow narrated illustration sequence aligned to a voiceover, or (c) any video deliverable that combines a video track with separately-produced final audio or subtitle tracks. Not needed when the deliverable is itself already a single self-contained finished video and no additional audio or subtitle layers are requested."""
    ),
    input_preamble=(
        "I compose the final deliverable video by muxing video clips "
        "with audio tracks, burning subtitles, adding transitions "
        "between shots, and applying color grading."
    ),
)


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: CompositorAgent(llm_client=llm),
    evaluator_factory=CompositorEvaluator,
    build_input=build_input,
    build_captions=build_captions,
    service_factories={
        "compositor_service": lambda ctx: __import__(
            "inference.generation", fromlist=["select_compositor_service"]
        ).select_compositor_service(),
    },
    materializer_factory=materializer_factory,
)
