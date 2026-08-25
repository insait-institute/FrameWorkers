"""VideoAnalysisAgent descriptor — built from a single AgentSpec."""

from __future__ import annotations

from pydantic import BaseModel

from ..common_schema import ResolvedArtifactEntry
from ..descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import VideoAnalysisAgent
from .evaluator import VideoAnalysisEvaluator
from .labels import INPUT_LABEL_SOURCE_VIDEO
from .schema import VideoAnalysisAgentInput


def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    entries = ResolvedArtifactEntry.coerce_list(
        resolved_artifacts.get(INPUT_LABEL_SOURCE_VIDEO)
    )
    return VideoAnalysisAgentInput(
        source_video_paths=[e.path for e in entries if e.path],
    )


def build_captions(agent_id: str, output_dict: dict) -> dict:
    # Caption role: signal "video analysis document" for downstream
    # consumers (Story reference, Music mood derivation). Content
    # (title / genre free text) lives in the JSON payload, NOT caption.
    # See MEMORY:feedback_caption_role_not_content.
    content = output_dict.get("content", {})
    vids = content.get("videos", []) or []
    scene_count = sum(len(v.get("scenes", []) or []) for v in vids if isinstance(v, dict))
    return {
        agent_id: {
            "caption": (
                f"Video analysis document: {len(vids)} video(s), "
                f"{scene_count} scene(s) total. Per-video scene-by-scene "
                f"breakdown with entities and descriptions; each video's "
                f"timestamps are local to its own file."
            ),
            "scope": "global",
        },
    }


SPEC = AgentSpec(
    agent_id="VideoAnalysisAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_SOURCE_VIDEO,
            cardinality="collection",
            description=(
                "EVERY video FILE on disk to analyze — binary mp4 "
                "artifacts (mime=video/mp4) whose actual bytes a vision-"
                "capable LLM watches to produce a structured breakdown "
                "(scene boundaries, visual descriptions, entities, "
                "summary). Include ALL of them, never a sample: a footage "
                "pack is many source files and an omitted one can never be "
                "selected from downstream. This label targets the mp4 "
                "binaries specifically, NOT any JSON/manifest "
                "video_package artifact that may coexist."
            ),
        ),
    ],
    output_description=(
        "video_analysis (scene segments, per-scene visual descriptions, "
        "entities, overall content summary)."
    ),
    purpose_and_trigger=(
        """Deep structured analysis of an existing video — scene boundaries, mood, entities, climax candidates — producing a structured JSON for downstream consumers. Trigger: requests to analyse an existing video's narrative beats / mood curve / pacing / climax detection."""
    ),
    input_preamble=(
        "I perform deep structured analysis of video content: scene "
        "detection, visual description, entity identification, and "
        "content summarization."
    ),
)


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: VideoAnalysisAgent(llm_client=llm),
    evaluator_factory=VideoAnalysisEvaluator,
    build_input=build_input,
    build_captions=build_captions,
)
