"""Schema definitions for IntakeAudioAgent input / output interfaces.

BATCH SHAPE (2026-08-03): one execution describes ALL routed audio uploads.
The plan invariant allows each agent at most ONCE per pipeline, so a
single-clip shape made the multi-audio input form impossible — topic 22 hands
in a narration recording AND a music bed, and the single label meant one of
them was silently never intaken. Same defect the image and video intakes had
before their batch fixes. ``content.clips`` carries one entry per upload.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class IntakeAudioAsset(BaseModel):
    uri: str = ""


class IntakeAudioEntry(BaseModel):
    """One uploaded audio clip, described on its own."""

    kind: str = Field(
        "",
        json_schema_extra={"creative": True},
        description="One of speech / music / ambient / mixed — the dominant "
                    "audio type, so downstream steps know whether to treat it "
                    "as a voice track, a music bed, or ambient sound.",
    )
    audio_summary: str = Field(
        "",
        json_schema_extra={"creative": True},
        description="One-sentence description of what is audible (speech: "
                    "speaker/tone/language + gist; music: instrumentation/"
                    "genre/tempo/mood; ambient: the soundscape).",
    )
    duration_s: float = Field(
        0.0,
        description="Measured length of the clip in seconds (ffprobe, not an "
                    "LLM estimate). A brief that says 'lock the length to my "
                    "audio' is answered with this number, so it has to travel "
                    "with the clip — a downstream planner cannot hear the file.",
    )
    audio_asset: IntakeAudioAsset = Field(default_factory=IntakeAudioAsset)


class IntakeAudioContent(BaseModel):
    # ISO 639-1 code; lives on content, replaces Meta
    language: str = "en"
    clips: list[IntakeAudioEntry] = Field(default_factory=list)


class IntakeAudioInput(BaseModel):
    raw_audio_paths: list[str] = Field(default_factory=list)


class IntakeAudioOutput(BaseModel):
    content: IntakeAudioContent = Field(default_factory=IntakeAudioContent)
