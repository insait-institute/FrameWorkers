"""Schema definitions for UpscaleAgent input / output interfaces."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Upscale sub-models
# ---------------------------------------------------------------------------

class UpscaleSpec(BaseModel):
    """LLM-chosen upscale (super-resolution) specification.

    ``target_resolution`` is the only knob — the upscale itself is mechanical
    (pixel super-res), so there is no creative dimension here. The LLM picks
    the target from the user's brief (HD / 4K / a literal label), defaulting
    to 1080p when the brief is silent.
    """

    target_resolution: str = Field(
        "1080p",
        description="Target resolution label: 480p | 720p | 1080p | 2k | 4k",
    )
    rationale: str = Field(
        "",
        description="One short line on why this target was chosen from the brief",
    )


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------

class UpscaleContent(BaseModel):
    """Upscale payload — metadata only.

    The upscaled mp4 binary is registered as a separate global_memory
    artifact under sys_id ``upscale_output`` (Pattern B); downstream
    consumers discover it via caption-based InputResolver routing, not by
    reading a URI field off this content.
    """

    # ISO 639-1 code of the asset's primary language (zh/en/ja/...). Lives on
    # content (the output's only block); propagates downstream. Replaces Meta.
    language: str = "en"
    upscale_spec: UpscaleSpec = Field(default_factory=UpscaleSpec)


# ---------------------------------------------------------------------------
# Top-level I/O
# ---------------------------------------------------------------------------

class UpscaleAgentInput(BaseModel):
    """Input payload for UpscaleAgent.

    ``source_video_path`` is the video file to super-resolve (rides the PATH
    channel — binary payload, read by the materializer, never by the LLM).
    ``creative_brief_json_text`` is the user's verbatim brief as raw JSON
    text — the LLM reads it to decide the target resolution.
    """

    source_video_path: str = ""
    creative_brief_json_text: str = ""


class UpscaleAgentOutput(BaseModel):
    """Output payload for UpscaleAgent."""

    content: UpscaleContent = Field(default_factory=UpscaleContent)
