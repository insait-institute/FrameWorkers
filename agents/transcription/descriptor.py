"""TranscriptionAgent descriptor — built from a single AgentSpec."""

from __future__ import annotations

import json

from pydantic import BaseModel

from ..common_schema import ResolvedArtifactEntry
from ..descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import TranscriptionAgent
from .evaluator import TranscriptionEvaluator
from .labels import INPUT_LABEL_SOURCE_MEDIA, INPUT_LABEL_STORY
from .materializer import TranscriptionMaterializer
from .schema import TranscriptionAgentInput


def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    entry = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_SOURCE_MEDIA)
    )
    # Optional story-grounded glossary: loose-in pass-through of the upstream
    # story payload as raw JSON text (no key access — the LLM reads its
    # vocabulary to correct ASR homophones). Empty when no story is wired in.
    story = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_STORY)
    )
    return TranscriptionAgentInput(
        source_media_path=entry.path,
        story_json_text=(
            json.dumps(story.payload, ensure_ascii=False, indent=2)
            if story.payload else ""
        ),
    )


def build_captions(agent_id: str, output_dict: dict) -> dict:
    # Caption role: this artifact IS an SRT-shaped subtitle source
    # ready for direct compositor burn-in (each segment carries
    # start/end timestamps + text, exactly the shape an SRT cue
    # needs). The phrase ``SRT-shaped subtitle artifact`` is what
    # InputResolver matches against CompositorAgent's [subtitle_tracks]
    # label description — earlier wording ``input to a downstream
    # subtitle step`` was read by the LLM resolver as "needs a
    # SubtitleAgent in between" and dropped the routing.
    # See MEMORY:feedback_caption_role_not_content (count metric only,
    # no per-line text inserted).
    content = output_dict.get("content", {})
    lang = content.get("language", "?")
    seg_count = len(content.get("segments", []))
    return {
        agent_id: {
            "caption": (
                f"Transcript ({lang}): {seg_count} timestamped segment(s). "
                f"SRT-shaped subtitle artifact — ready for direct "
                f"burn-in by a compositor's subtitle track (each "
                f"segment is one SRT cue with start/end seconds + "
                f"text). Also usable as the 'source text' input to a "
                f"translation step when bilingual subtitles are needed."
            ),
            "scope": "global",
        },
    }


def materializer_factory(services: dict) -> TranscriptionMaterializer:
    return TranscriptionMaterializer(
        transcription_service=services["transcription_service"]
    )


SPEC = AgentSpec(
    agent_id="TranscriptionAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_SOURCE_MEDIA,
            cardinality="single",
            description=(
                "An audio or video file to transcribe. Accepts any format "
                "supported by the transcription service (mp3, wav, mp4, "
                "etc.). The file path is passed directly to the STT "
                "service."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_STORY,
            cardinality="single",
            optional=True,
            description=(
                "OPTIONAL: the shot-rich story plan / screenplay the media was "
                "generated FROM. Its authored proper nouns / coined terms are "
                "the ground truth the ASR is trying to recover, so I use it to "
                "correct homophone slips in the transcript. Recall it only when "
                "the media is a generated film of a known upstream story; omit "
                "for raw user-uploaded media."
            ),
        ),
    ],
    output_description=(
        "transcript (timestamped segments + full text + detected language). "
        "Each segment carries start/end timestamps and per-segment text, "
        "making it a drop-in 'timed source text' artifact suitable for "
        "subtitle burn-in or for translation into another language while "
        "preserving the segment timing."
    ),
    purpose_and_trigger=(
        """Speech-to-text on an existing audio OR video track — produces timestamped transcript segments matching what's actually heard. Trigger: (a) a deliverable needs a subtitle / caption track or a translation source and no screenplay document is available (user uploaded a video/audio with spoken content); OR (b) the user uploaded an AUDIO recording whose spoken words ARE the creative material for an illustrated / slideshow video (a recited poem, a podcast, a read-aloud story) — transcribe it FIRST so the illustrated-storytelling head narrates the REAL spoken words (as its source_transcript) instead of inventing a different text, and so the burned subtitles match the voice."""
    ),
    input_preamble=(
        "I transcribe audio/video files into timestamped text."
    ),
)


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: TranscriptionAgent(llm_client=llm),
    evaluator_factory=TranscriptionEvaluator,
    build_input=build_input,
    build_captions=build_captions,
    service_factories={
        "transcription_service": lambda ctx: __import__(
            "inference.generation",
            fromlist=["select_transcription_service"],
        ).select_transcription_service(),
    },
    materializer_factory=materializer_factory,
)
