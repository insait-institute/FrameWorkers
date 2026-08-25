"""Schema definitions for CompositorAgent input / output interfaces."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Composition sub-models
# ---------------------------------------------------------------------------

class ColorGradeSpec(BaseModel):
    """Global color grading specification."""

    brightness: float = Field(0.0, description="Brightness adjustment -1.0 to 1.0")
    contrast: float = Field(0.0, description="Contrast adjustment -1.0 to 1.0")
    saturation: float = Field(0.0, description="Saturation adjustment -1.0 to 1.0")


class SubtitleStyle(BaseModel):
    """Subtitle rendering style."""

    font_size: int = Field(24, description="Font size in pixels")
    font_color: str = Field("#FFFFFF", description="Font color hex")
    outline_color: str = Field("#000000", description="Outline/shadow color hex")
    burn_in: bool = Field(True, description="True = hardcode into video, False = soft embed")


class CardStyle(BaseModel):
    """Look of the AUTHORED on-screen text track (``authored_cues``).

    Cards must read as cards, not as one more caption row: they render in
    their own size, bold, at their own screen position — otherwise a
    key-point card is visually indistinguishable from the spoken-line
    subtitle sitting right below it (the defect the topic-13 podcast
    exposed)."""

    font_size: int = Field(
        34, description="Card font size; defaults larger than the caption size",
    )
    font_color: str = Field("#FFFFFF", description="Card font color hex")
    outline_color: str = Field("#000000", description="Card outline color hex")
    position: str = Field(
        "top",
        description="'top' (default — clear of the caption stack) or 'bottom'",
    )
    margin: int = Field(40, description="Distance from that edge")


class AuthoredCue(BaseModel):
    """One author-supplied on-screen text cue (e.g. a closing slogan /
    end-card line) with NO audio counterpart. Extracted by the planning LLM
    from ``SUBTITLE (panel N):`` marks in the narrative plan's shot notes;
    the materializer burns it over exactly [start_sec, end_sec] in GLOBAL
    film time. This is the authored-text channel for no-VO flows — never a
    copy of VO/dialogue lines (those reach the viewer via the audio /
    subtitle-track pipeline)."""

    text: str = ""
    start_sec: float = 0.0
    end_sec: float = 0.0


class ImageOverlay(BaseModel):
    """One uploaded image burned onto the picture.

    ``image_index`` is 1-based into the run's routed overlay images, in
    upload order. ``scale`` is the overlay's width as a FRACTION of the frame
    width (0.15 reads as a corner logo bug; 0.5 as a product inset). Leave the
    time window at 0/0 to hold it for the whole film.
    """

    image_index: int = 1
    start_sec: float = 0.0
    end_sec: float = 0.0
    position: str = Field(
        "bottom_right",
        description="top_left | top_right | bottom_left | bottom_right | center",
    )
    scale: float = Field(0.15, description="Width as a fraction of frame width")


class CompositionPlan(BaseModel):
    """The LLM-planned composition specification."""

    color_grade: ColorGradeSpec = Field(default_factory=ColorGradeSpec)
    subtitle_style: SubtitleStyle = Field(default_factory=SubtitleStyle)
    authored_cues: list[AuthoredCue] = Field(
        default_factory=list,
        description="Author-supplied on-screen text cues to burn: slogan / "
                    "end-card lines marked SUBTITLE in a cine plan's shot "
                    "notes, OR per-segment key-point cards from an "
                    "illustrated-storytelling narration script. Empty when "
                    "the story authored none.",
    )
    card_style: CardStyle = Field(default_factory=CardStyle)
    image_overlays: list[ImageOverlay] = Field(
        default_factory=list,
        description="Uploaded images to burn onto the picture (a brand logo "
                    "held in a corner, a product still cut in). Empty unless "
                    "overlay images were routed in AND the brief asks for them "
                    "on screen — never decorate a film nobody asked to brand.",
    )
    subtitle_language: str = Field(
        "",
        description="ISO 639-1 code of the subtitle track to BURN IN, copied "
                    "from the upstream story's subtitle_language (the burn-in "
                    "language inferred from the user goal — NOT hardcoded). Only "
                    "the matching-language subtitle track is burned; others "
                    "(e.g. a source-language narrator SRT that was translated) "
                    "are dropped. Empty = no language filter (burn every track). "
                    "Sentinel 'none' = the author explicitly declined spoken-"
                    "line subtitles: burn zero tracks (authored_cues still "
                    "burn).",
    )
    output_resolution: str = Field("1920x1080", description="Output resolution WxH")
    output_fps: int = Field(30, description="Output frame rate")


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------

class CompositorContent(BaseModel):
    # ISO 639-1 code of the asset's primary language (zh/en/ja/...). Lives on
    # content (the output's only block); propagates downstream. Replaces Meta.
    language: str = "en"
    plan: CompositionPlan = Field(default_factory=CompositionPlan)


# ---------------------------------------------------------------------------
# Top-level I/O
# ---------------------------------------------------------------------------

class CompositorAgentInput(BaseModel):
    """Input payload for CompositorAgent.

    The LLM receives screenplay + video + audio + subtitle data as JSON
    text blobs and plans the composition (color grade, subtitle style).
    The materializer then executes the plan via FFmpeg.

    ``subtitle_json_texts`` is a list so bilingual / multilingual flows
    (subtitle step → translation step → this compositor) can pass every
    language track through for simultaneous burn-in.

    ``illustration_image_paths`` + ``segment_timing_json_text`` populate
    the slideshow-mode branch: when present (and video_package / video_file
    are absent), the materializer assembles the video track by ffmpeg-
    concat'ing still images with per-segment durations instead of muxing
    an existing mp4. Paths are already ordered by segment_id at build_input
    time so the materializer iterates them in render order without
    re-sorting.
    """

    screenplay_json_text: str = ""
    video_json_text: str = ""
    audio_json_text: str = ""
    subtitle_json_texts: list[str] = Field(default_factory=list)
    video_file_path: str = ""
    audio_file_path: str = ""
    illustration_image_paths: list[str] = Field(default_factory=list)
    segment_timing_json_text: str = ""
    # Uploaded images to burn onto the picture, in upload order. A plan
    # overlay's 1-based ``image_index`` indexes into THIS list.
    overlay_image_paths: list[str] = Field(default_factory=list)


class CompositorAgentOutput(BaseModel):
    """Output payload for CompositorAgent."""

    content: CompositorContent = Field(default_factory=CompositorContent)
