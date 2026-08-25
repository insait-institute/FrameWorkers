"""Schema definitions for HighlightAgent input / output interfaces."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Highlight sub-models
# ---------------------------------------------------------------------------

class HighlightClip(BaseModel):
    """A selected highlight segment.

    ``source_video`` names WHICH routed file this segment is cut from — a
    footage pack (bank topics 40 / 42 / 44 / 46) hands in N assorted clips,
    so start/end alone are ambiguous. Times are local to that file.
    """

    source_video: str = Field(
        "", description="Path (or basename) of the clip's source video",
    )
    clip_id: str = ""
    start_time: float = Field(0.0, description="Start time in seconds")
    end_time: float = Field(0.0, description="End time in seconds")
    reason: str = Field("", description="Why this segment was selected")
    # Short on-screen line for this clip, burned while it plays. Empty unless
    # the brief asked for on-screen text: a reel cut from silent footage has
    # no speech to subtitle, so authored captions are the only honest way to
    # answer "put short subtitles on it".
    caption: str = Field(
        "", description="Short on-screen line for this clip ('' for none)",
    )


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------

class HighlightContent(BaseModel):
    # ISO 639-1 code of the asset's primary language (zh/en/ja/...). Lives on
    # content (the output's only block); propagates downstream. Replaces Meta.
    language: str = "en"
    criteria: str = Field("", description="Selection criteria used")
    # The reel length the BRIEF asked for. 0.0 when the brief named none.
    # Read back by the evaluator: a reel that answers "about 60 seconds" with
    # 32s has not done the job, and only the agent knows what was asked.
    target_duration_s: float = Field(
        0.0, description="Reel length requested by the brief, 0 if unspecified",
    )
    clips: list[HighlightClip] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Top-level I/O
# ---------------------------------------------------------------------------

class HighlightAgentInput(BaseModel):
    """Input payload for HighlightAgent.

    ``source_video_paths``: every video to select highlights from — one
      long recording, or a footage pack of N assorted clips.
    ``analysis_json_text``: optional scene-level video-analysis report as
      JSON text for informed selection.
    ``brief_json_text``: the user's own brief as raw JSON text. The selection
      criteria, what to discard, and the wanted reel length all live in it and
      nowhere else — read it, do not assume field names.
    """

    source_video_paths: list[str] = Field(default_factory=list)
    analysis_json_text: str = ""
    brief_json_text: str = ""


class HighlightAgentOutput(BaseModel):
    """Output payload for HighlightAgent."""

    content: HighlightContent = Field(default_factory=HighlightContent)
