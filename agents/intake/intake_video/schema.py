"""Schema definitions for IntakeVideoAgent input / output interfaces.

BATCH SHAPE (2026-07-27): one execution intakes ALL pending video uploads.
The plan invariant allows each agent at most ONCE per pipeline, so the old
single-video intake silently dropped every upload after the first — the
topic-42 footage-pack run uploaded 14 clips, intook ONE, and the highlight
reel was cut from 1/14 of the material (the same defect the image intake had
before its 2026-07-20 batch fix). ``content.videos`` carries one entry per
uploaded video, in resolved-path order.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class IntakeVideoAsset(BaseModel):
    uri: str = ""


class IntakeVideoEntry(BaseModel):
    """One uploaded video: its vision summary + asset metadata."""

    visual_summary: str = Field(
        "",
        json_schema_extra={"creative": True},
        description="One-sentence description of what this video shows.",
    )
    video_asset: IntakeVideoAsset = Field(default_factory=IntakeVideoAsset)


class IntakeVideoContent(BaseModel):
    # ISO 639-1 code; lives on content, replaces Meta
    language: str = "en"
    videos: list[IntakeVideoEntry] = Field(default_factory=list)


class IntakeVideoInput(BaseModel):
    """Input payload for IntakeVideoAgent — every pending raw video upload."""

    raw_video_paths: list[str] = Field(default_factory=list)


class IntakeVideoOutput(BaseModel):
    content: IntakeVideoContent = Field(default_factory=IntakeVideoContent)
