"""Schema definitions for VideoExtendAgent input / output interfaces."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Video extend sub-models
# ---------------------------------------------------------------------------

class ExtensionSpec(BaseModel):
    """LLM-planned video extension specification."""

    continuation_prompt: str = Field(
        "", description="Prompt describing what happens next in the video"
    )
    target_duration_seconds: float = Field(
        5.0, description="How many seconds to extend by"
    )
    motion_description: str = Field(
        "", description="Description of motion/camera movement for the extension"
    )


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------

class VideoExtendContent(BaseModel):
    # ISO 639-1 code of the asset's primary language (zh/en/ja/...). Lives on
    # content (the output's only block); propagates downstream. Replaces Meta.
    language: str = "en"
    extension_spec: ExtensionSpec = Field(default_factory=ExtensionSpec)


# ---------------------------------------------------------------------------
# Top-level I/O
# ---------------------------------------------------------------------------

class VideoExtendAgentInput(BaseModel):
    """Input payload for VideoExtendAgent.

    ``source_video_path``: the video to extend.
    ``continuation_description``: what should happen next.
    ``creative_brief_json_text``: the user's verbatim brief as raw JSON
    text — fallback source for the continuation cue when no explicit
    continuation_instruction artifact is wired up upstream.
    """

    source_video_path: str = ""
    continuation_description: str = ""
    creative_brief_json_text: str = ""


class VideoExtendAgentOutput(BaseModel):
    """Output payload for VideoExtendAgent."""

    content: VideoExtendContent = Field(default_factory=VideoExtendContent)
