"""Schema definitions for VideoAnalysisAgent input / output interfaces.

BATCH SHAPE (2026-07-27): one execution analyses ALL routed videos. The plan
invariant allows each agent at most ONCE per pipeline, so a single-video shape
made the footage-pack input form (a user dropping N assorted clips — bank
topics 40 / 42 / 44 / 46) impossible: the topic-42 run analysed 1 of 14 clips
and the highlight reel was cut from that one. ``content.videos`` carries one
per-video analysis, each with its own scenes and timestamps LOCAL to that file.
"""

from __future__ import annotations

import mimetypes
import os

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Analysis sub-models
# ---------------------------------------------------------------------------

class SceneSegment(BaseModel):
    """A detected scene segment in the video."""

    scene_id: str = ""
    start_time: float = Field(0.0, description="Start time in seconds")
    end_time: float = Field(0.0, description="End time in seconds")
    description: str = Field("", description="Visual description of this scene")
    setting: str = Field("", description="Location / environment")
    mood: str = Field("", description="Emotional tone / atmosphere")
    entities: list[str] = Field(
        default_factory=list,
        description="People, objects, or notable elements in this scene"
    )
    tension_score: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Narrative / dramatic intensity 0–1 (0 = calm/exposition, "
            "1 = peak climax / reversal / shock). Quiet dialogue ≈ 0.1–0.3, "
            "rising conflict ≈ 0.4–0.6, action / emotional peaks ≈ 0.7–1.0."
        ),
    )
    is_climax_candidate: bool = Field(
        False,
        description=(
            "True iff this scene is a plausible climax / major reversal / "
            "emotional high-point. Typically 1–3 scenes per video, "
            "sometimes zero (slice-of-life / purely informational footage)."
        ),
    )


class VideoSummary(BaseModel):
    """High-level summary of the video content."""

    title: str = Field("", description="Suggested title for the video")
    summary: str = Field("", description="2-4 sentence overall summary")
    genre: str = Field("", description="Content genre/category")
    language: str = Field("", description="Detected spoken language, if any")
    duration_seconds: float = Field(0.0, description="Total video duration")


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------

class VideoAnalysisEntry(BaseModel):
    """Analysis of ONE video. ``scenes`` timestamps are local to this file."""

    source_video: str = Field(
        "", description="Path of the analysed video (as routed in)",
    )
    usable: bool = Field(
        True,
        description=(
            "False when THIS video could not be analysed (unreadable, or so "
            "blurred/dark that describing it would be fabrication). A footage "
            "pack legitimately contains throwaway shots, so one bad clip is "
            "recorded here and left for the selection step to drop — it must "
            "never abort the whole batch."
        ),
    )
    unusable_reason: str = Field("", description="Why, when usable is False")
    video_summary: VideoSummary = Field(default_factory=VideoSummary)
    scenes: list[SceneSegment] = Field(default_factory=list)


class VideoAnalysisContent(BaseModel):
    # ISO 639-1 code of the asset's primary language (zh/en/ja/...). Lives on
    # content (the output's only block); propagates downstream. Replaces Meta.
    language: str = "en"
    videos: list[VideoAnalysisEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Top-level I/O
# ---------------------------------------------------------------------------

class VideoAnalysisAgentInput(BaseModel):
    """Input payload for VideoAnalysisAgent.

    ``source_video_paths``: one or more absolute paths to existing ``video/*``
    files. VideoAnalysisAgent performs **video** analysis, not image analysis —
    every path must resolve to a video file; images, audio, empty strings and
    missing files are rejected at validation time.
    """

    source_video_paths: list[str] = Field(
        ..., min_length=1,
        description="Absolute paths to existing video/* files.",
    )

    @field_validator("source_video_paths")
    @classmethod
    def _validate_paths(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError(
                "source_video_paths is required and must list at least one "
                "video path; VideoAnalysisAgent cannot analyse nothing"
            )
        for path in v:
            if not path or not path.strip():
                raise ValueError(
                    "source_video_paths contains an empty path; every entry "
                    "must be a real video file"
                )
            if not os.path.isfile(path):
                raise ValueError(
                    f"source_video_paths entry does not point to an existing "
                    f"file: {path!r}"
                )
            mime, _ = mimetypes.guess_type(path)
            if not (mime or "").startswith("video/"):
                raise ValueError(
                    f"source_video_paths entries must be video/* files (got "
                    f"mime={mime!r} for {path!r})"
                )
        return v


class VideoAnalysisAgentOutput(BaseModel):
    """Output payload for VideoAnalysisAgent."""

    content: VideoAnalysisContent = Field(default_factory=VideoAnalysisContent)
