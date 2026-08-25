"""UpscaleAgent descriptor — built from a single AgentSpec."""

from __future__ import annotations

import json

from pydantic import BaseModel

from inference.generation import select_upscale_service

from ..common_schema import ResolvedArtifactEntry
from ..descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import UpscaleAgent
from .evaluator import UpscaleEvaluator
from .labels import (
    INPUT_LABEL_CREATIVE_BRIEF,
    INPUT_LABEL_SOURCE_VIDEO,
)
from .materializer import UpscaleMaterializer
from .schema import UpscaleAgentInput


def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    video = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_SOURCE_VIDEO)
    )
    brief = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_CREATIVE_BRIEF)
    )

    brief_text = (
        json.dumps(brief.payload, ensure_ascii=False, indent=2)
        if brief.payload
        else ""
    )

    return UpscaleAgentInput(
        source_video_path=video.path,
        creative_brief_json_text=brief_text,
    )


def build_captions(agent_id: str, output_dict: dict) -> dict:
    # Caption role: signal "upscale output" + the chosen target resolution
    # (a metric). Content lives in the JSON payload, NOT in caption.
    # See MEMORY:feedback_caption_role_not_content.
    content = output_dict.get("content", {})
    spec = content.get("upscale_spec", {})
    target = spec.get("target_resolution", "1080p")
    return {
        agent_id: {
            "caption": (
                f"[JSON MANIFEST] Video upscale planning metadata "
                f"(target_resolution={target}). Super-resolution stage "
                f"context for downstream consumers."
            ),
            "scope": "global",
        },
        "upscale_output": {
            "caption": (
                f"[BINARY MP4 FILE · mime=video/mp4 · sys_id upscale_output] "
                f"HD super-resolved video ({target}) — the source video "
                f"upscaled to higher resolution with its original audio "
                f"(foley / dialogue) preserved 1:1, ready for final mux / "
                f"compositing or direct delivery."
            ),
            "scope": "global",
        },
    }


def materializer_factory(services: dict) -> UpscaleMaterializer:
    return UpscaleMaterializer(upscale_service=services["upscale_service"])


SPEC = AgentSpec(
    agent_id="UpscaleAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_SOURCE_VIDEO,
            cardinality="single",
            description=(
                "The source video clip FILE on disk — a binary mp4 "
                "artifact (mime=video/mp4) whose actual bytes the "
                "materializer loads and sends to the super-resolution "
                "backend. Typically the assembled film (ClipAgent's "
                "assembled clip / clip_final), an audio-mixed mp4, or any "
                "generated / uploaded video that should be delivered at a "
                "higher resolution. This label targets the mp4 binary "
                "specifically, NOT any JSON/manifest video_package artifact "
                "that may coexist."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_CREATIVE_BRIEF,
            cardinality="single",
            optional=True,
            description=(
                "The user's verbatim natural-language brief for the whole "
                "pipeline (auto-persisted from chat / text upload; caption "
                "usually starts with 'User-submitted creative brief'). Read "
                "to decide the target resolution when the user wrote 'make "
                "it 4K' / 'upscale to HD' / 'higher resolution' inline. "
                "Optional — when absent the agent defaults the target to "
                "1080p."
            ),
        ),
    ],
    output_description=(
        "upscale_output (the source video super-resolved to the chosen HD "
        "target — 480p→1080p/2k/4k — with the original audio preserved)."
    ),
    purpose_and_trigger=(
        """Super-resolve / upscale an EXISTING video to HD (e.g. 480p→1080p or →4K) after generation, before final delivery. The source video rides as a binary artifact (the PATH channel) and is never re-generated — only its pixels are super-resolved; the original audio (Seedance foley / lip-synced dialogue) is grafted back 1:1. The light LLM only picks the target resolution from the brief (default 1080p). Trigger: the user wants higher resolution / HD / full-HD / 2K / 4K / 'sharper' / 'enhance the resolution' output of a video. This agent does NOT change content, style, motion, or length — it is a pure resolution boost."""
    ),
    input_preamble=(
        "I super-resolve (upscale) an existing video to a higher "
        "resolution (480p → 1080p / 2K / 4K) while preserving its audio."
    ),
)


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: UpscaleAgent(llm_client=llm),
    evaluator_factory=UpscaleEvaluator,
    build_input=build_input,
    build_captions=build_captions,
    service_factories={"upscale_service": lambda ctx: select_upscale_service()},
    materializer_factory=materializer_factory,
)
