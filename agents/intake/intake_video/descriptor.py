"""IntakeVideoAgent descriptor — built from a single AgentSpec."""

from __future__ import annotations

from pydantic import BaseModel

from ...common_schema import ResolvedArtifactEntry
from ...descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import IntakeVideoAgent
from .evaluator import IntakeVideoEvaluator
from .labels import INPUT_LABEL_RAW_VIDEO_UPLOAD
from .schema import IntakeVideoInput


def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    entries = ResolvedArtifactEntry.coerce_list(
        resolved_artifacts.get(INPUT_LABEL_RAW_VIDEO_UPLOAD)
    )
    return IntakeVideoInput(
        raw_video_paths=[e.path for e in entries if e.path]
    )


def build_captions(agent_id: str, _output_dict: dict) -> dict:
    # Pure role/载体 caption — content (visual_summary, video_asset) lives
    # only in the JSON snapshot payload; consumers read it via entry.payload.
    # See MEMORY:feedback_caption_role_not_content.
    count = len((_output_dict.get("content", {}) or {}).get("videos", []) or [])
    return {
        agent_id: {
            "caption": (
                f"Structured metadata document (JSON) covering {count} "
                "user-uploaded video(s). Payload lists each video's visual "
                "summary and video-asset path."
            ),
            "scope": "global",
        },
    }


SPEC = AgentSpec(
    agent_id="IntakeVideoAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_RAW_VIDEO_UPLOAD,
            cardinality="collection",
            description=(
                "ALL raw user-uploaded video artifacts whose caption starts "
                "with 'Raw user upload (mime=video/' and has scope "
                "'raw_pending'. Include EVERY pending video upload — this "
                "agent runs once per pipeline and must intake the whole "
                "batch (an omitted upload is silently lost downstream)."
            ),
        ),
    ],
    output_description=(
        "a caption-rich video artifact discoverable by any downstream "
        "video-consuming step (analysis, style transfer, extension, "
        "highlight extraction, transcription, or subtitle generation)."
    ),
    purpose_and_trigger=(
        """Intake a raw user-uploaded video and register it as a caption-rich workspace artifact. Trigger: user uploaded a video file."""
    ),
    input_preamble=(
        "I convert raw user-uploaded videos into caption-rich workspace "
        "artifacts. I am invoked ONCE per pipeline and intake every "
        "pending upload in that one run, before any content agent runs."
    ),
    promotes_consumed_inputs_to_global=True,
)


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: IntakeVideoAgent(llm_client=llm),
    evaluator_factory=IntakeVideoEvaluator,
    build_input=build_input,
    build_captions=build_captions,
)
