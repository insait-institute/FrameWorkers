"""NarrationAgent output schema.

A narration pass adds a NARRATOR voice-over to the SILENT stretches of an
ALREADY-RENDERED video (the panels whose ``dialogue is None``), then burns one
combined subtitle track covering BOTH the narrator lines and the scripted
dialogue.

NarrationAgent operates on the main video in place: it places VO into the
wordless windows, ducks the existing Seedance audio under it, and burns one SRT.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class NarrationCue(BaseModel):
    """One narrator line filling a single silent stretch of one shot."""

    stretch_id: str = Field(
        description="Stable id 'gap_NN' — the LLM echoes it back so its lines "
                    "align to the ASR-derived silent gaps (the complement of the "
                    "transcribed speech segments).",
    )
    shot_id: str  # label only: the shot the gap starts in (mapped via actual offsets)
    # Window on the FULL video timeline (seconds): the real silent gap this fills
    # (between ASR speech segments), NOT a per-shot-relative window.
    window_start_s: float
    window_end_s: float
    text: str | None = Field(
        default=None,
        description="The SPOKEN narrator line (always Chinese — the VO audio), or "
                    "null = leave it silent (LLM let sound design breathe).",
    )
    subtitle_text: str = Field(
        default="",
        description="What gets BURNED on screen for this cue — the English "
                    "translation when subtitle_lang='en', otherwise == text.",
    )

    # ── filled after placement / TTS ──
    global_start_s: float = 0.0  # placement on the FULL video timeline (actual offsets)
    audio_path: str = ""
    audio_duration_sec: float = 0.0
    atempo: float = 1.0  # >1.0 if the TTS clip had to be sped up to fit its window


class NarrationOutput(BaseModel):
    voice: str = Field(
        default="",
        description="Shared across all narrator lines. Empty → the Gemini TTS "
                    "backend derives the voice from voice_instructions (gender + "
                    "persona); OR an explicit capitalized Gemini prebuilt voice "
                    "name (e.g. Charon deep male / Vindemiatrix gentle female). "
                    "OpenAI names (alloy/echo/fable/nova/onyx/shimmer) are "
                    "silently discarded by the backend.",
    )
    voice_instructions: str = Field(
        description="Free-form Gemini TTS direction (tone / pace / accent), "
                    "tailored to story genre. Shared across all lines.",
    )
    subtitle_lang: str = Field(
        default="zh",
        description="Language of the BURNED subtitles ('zh' or 'en'). The spoken "
                    "narration + dialogue audio stay Chinese regardless.",
    )
    cues: list[NarrationCue]
    srt_path: str = ""
    narrated_video_path: str
