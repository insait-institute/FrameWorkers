"""IntakeAudioAgent descriptor — built from a single AgentSpec."""

from __future__ import annotations

from pydantic import BaseModel

from ...common_schema import ResolvedArtifactEntry
from ...descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import IntakeAudioAgent
from .evaluator import IntakeAudioEvaluator
from .labels import INPUT_LABEL_RAW_AUDIO_UPLOAD
from .schema import IntakeAudioInput


def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    entries = ResolvedArtifactEntry.coerce_list(
        resolved_artifacts.get(INPUT_LABEL_RAW_AUDIO_UPLOAD)
    )
    return IntakeAudioInput(
        raw_audio_paths=[e.path for e in entries if e.path]
    )


def build_captions(agent_id: str, _output_dict: dict) -> dict:
    # Pure role/载体 caption — content (kind, audio_summary, audio_asset) lives
    # only in the JSON snapshot payload; consumers read it via entry.payload.
    # See MEMORY:feedback_caption_role_not_content.
    count = len((_output_dict.get("content", {}) or {}).get("clips", []) or [])
    return {
        agent_id: {
            "caption": (
                f"Structured metadata document (JSON) covering {count} "
                "user-uploaded audio clip(s). Payload lists each clip's kind "
                "(speech / music / ambient), an audible summary, and its "
                "audio-asset path."
            ),
            "scope": "global",
        },
    }


SPEC = AgentSpec(
    agent_id="IntakeAudioAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_RAW_AUDIO_UPLOAD,
            cardinality="collection",
            description=(
                "ALL raw user-uploaded audio artifacts whose caption starts "
                "with 'Raw user upload (mime=audio/' and has scope "
                "'raw_pending'. Include EVERY pending audio upload — this "
                "agent runs once per pipeline and must intake the whole "
                "batch (a brief that supplies a narration recording AND a "
                "music bed hands in two, and an omitted one is silently lost "
                "downstream)."
            ),
        ),
    ],
    output_description=(
        "a caption-rich audio artifact discoverable by any downstream "
        "audio-consuming step (a supplied voice-over / narration track to "
        "sync and mux, a music bed, a podcast/spoken track to visualize, or "
        "an ambient sound layer for the final composition)."
    ),
    purpose_and_trigger=(
        """Intake a raw user-uploaded audio clip (voice-over, music, podcast, ambient sound, recorded narration) and register it as a caption-rich workspace artifact. Trigger: user uploaded an audio file."""
    ),
    input_preamble=(
        "I convert raw user-uploaded audio into caption-rich workspace "
        "artifacts. I am invoked ONCE per pipeline and intake every pending "
        "upload in that one run, before any content agent runs."
    ),
    promotes_consumed_inputs_to_global=True,
)


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: IntakeAudioAgent(llm_client=llm),
    evaluator_factory=IntakeAudioEvaluator,
    build_input=build_input,
    build_captions=build_captions,
)
