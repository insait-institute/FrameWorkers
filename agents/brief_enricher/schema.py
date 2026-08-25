"""Schema definitions for BriefEnricherAgent input / output interfaces."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ImageClassification(BaseModel):
    """LLM-authored classification of one uploaded image's role."""

    image_index: int = 0
    role: str = ""  # character | location | prop | style


class BriefEnricherContent(BaseModel):
    # ISO 639-1 code of the asset's primary language (zh/en/ja/...). Lives on
    # content (the output's only block); propagates downstream. Replaces Meta.
    language: str = "en"
    enriched_brief: str = Field("", json_schema_extra={"creative": True})
    image_classifications: list[ImageClassification] = Field(default_factory=list)
    # Runtime file paths copied from input_data — NOT LLM-authored.
    # Used by build_captions to register role-specific caption entries
    # for each classified image.
    image_paths: list[str] = Field(default_factory=list)


class BriefEnricherOutput(BaseModel):
    content: BriefEnricherContent = Field(default_factory=BriefEnricherContent)


class BriefEnricherInput(BaseModel):
    """Input payload for BriefEnricherAgent — JSON-text pass-through.

    ``raw_brief_json_text``: the text-intake payload (has content.text).
    ``image_payloads_json_text``: JSON array of image-intake payloads
        (each has content.visual_description). The LLM reads both blobs
        and merges visual descriptions into the brief text.
    ``image_paths``: runtime file paths of the uploaded images, parallel
        to the payloads array. The LLM never sees these; they are copied
        into the output so build_captions can register role-specific
        captions pointing at the original image files.
    """

    raw_brief_json_text: str = ""
    image_payloads_json_text: str = ""
    image_paths: list[str] = Field(default_factory=list)
    # JSON array of audio-intake payloads (each has kind / audio_summary /
    # duration_s). A planner downstream cannot hear a wav file, so what the
    # user handed in — and how long it runs — has to arrive here as text.
    audio_payloads_json_text: str = ""
