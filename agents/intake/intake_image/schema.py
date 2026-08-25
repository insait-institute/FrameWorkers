"""Schema definitions for IntakeImageAgent input / output interfaces.

BATCH SHAPE (2026-07-20): one execution intakes ALL pending image uploads.
The plan invariant allows each agent at most ONCE per pipeline, so the old
single-image intake silently dropped every upload after the first (the
topic-19 ad run lost its packaging photo: the resolver then had no product
reference, the brain invented a "matte white" bag, and the whole identity
chain rendered a wrong product). ``content.images`` carries one entry per
uploaded image, in the order the paths were resolved.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ...common_schema import ImageAsset


class IntakeImageEntry(BaseModel):
    """One uploaded image: its vision description + asset metadata."""

    visual_description: str = Field(
        "",
        json_schema_extra={"creative": True},
        description="Vision-LLM-generated objective description of what the image shows.",
    )
    image_asset: ImageAsset = Field(default_factory=ImageAsset)


class IntakeImageContent(BaseModel):
    # ISO 639-1 code; lives on content, replaces Meta
    language: str = "en"
    images: list[IntakeImageEntry] = Field(default_factory=list)


class IntakeImageInput(BaseModel):
    """Input payload for IntakeImageAgent — every pending raw image upload."""

    raw_image_paths: list[str] = Field(default_factory=list)


class IntakeImageOutput(BaseModel):
    content: IntakeImageContent = Field(default_factory=IntakeImageContent)
