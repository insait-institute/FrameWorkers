"""IntakeImageAgent descriptor — built from a single AgentSpec."""

from __future__ import annotations

from pydantic import BaseModel

from ...common_schema import ResolvedArtifactEntry
from ...descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import IntakeImageAgent
from .evaluator import IntakeImageEvaluator
from .labels import INPUT_LABEL_RAW_IMAGE_UPLOAD
from .schema import IntakeImageInput


def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    # BATCH: every pending upload — a plan runs this agent at most once, so
    # taking only the first entry silently dropped the rest of the uploads.
    raw = resolved_artifacts.get(INPUT_LABEL_RAW_IMAGE_UPLOAD)
    entries = raw if isinstance(raw, list) else ([raw] if raw else [])
    paths = [
        ResolvedArtifactEntry.coerce(e).path
        for e in entries
        if e is not None
    ]
    return IntakeImageInput(raw_image_paths=[p for p in paths if p])


def build_captions(agent_id: str, output_dict: dict) -> dict:
    # Role/载体 caption; the image count is a neutral derived signal.
    # Content (visual_descriptions, image_assets) lives only in the JSON
    # snapshot payload; consumers read it via entry.payload, not caption.
    # See MEMORY:feedback_caption_role_not_content.
    n = len((output_dict.get("content", {}) or {}).get("images", []) or [])
    return {
        agent_id: {
            "caption": (
                f"Structured metadata document (JSON) for {n} user-uploaded "
                f"image(s). Payload lists every image's visual description "
                f"and image-asset metadata."
            ),
            "scope": "global",
        },
    }


SPEC = AgentSpec(
    agent_id="IntakeImageAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_RAW_IMAGE_UPLOAD,
            cardinality="collection",
            description=(
                "ALL raw user-uploaded image artifacts whose caption starts "
                "with 'Raw user upload (mime=image/' and has scope "
                "'raw_pending'. Include EVERY pending image upload — this "
                "agent runs once per pipeline and must intake the whole "
                "batch (an omitted upload is silently lost downstream)."
            ),
        ),
    ],
    output_description=(
        "a caption-rich image artifact with a vision-LLM caption, "
        "discoverable by downstream agents via semantic-typed image "
        "labels (e.g. [character_reference], [style_reference])."
    ),
    purpose_and_trigger=(
        """Intake raw user-uploaded image(s) as character / location / style reference artifact(s). Trigger: user uploaded image(s) as creative reference."""
    ),
    input_preamble=(
        "I convert raw user-uploaded images into caption-rich workspace "
        "artifacts. I am invoked ONCE per pipeline and intake every "
        "pending upload in that one run, before any content agent runs."
    ),
    promotes_consumed_inputs_to_global=True,
)


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: IntakeImageAgent(llm_client=llm),
    evaluator_factory=IntakeImageEvaluator,
    build_input=build_input,
    build_captions=build_captions,
)
