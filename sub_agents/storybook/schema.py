"""StorybookAgent output schema (有声绘本 / 故事读物).

A storybook = a sequence of PAGES, each a single read-aloud line + one
illustration, composed into a picture-book mp4 (image held for its narration
duration + burned read-along caption). NOT a Seedance video — the illustrations
are switched on the narration timeline. Covers the WHOLE story, and the caption
IS the read-aloud text.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class StorybookPage(BaseModel):
    """One picture-book page: one read-aloud line + one illustration + pause."""
    text: str = Field(
        description="The read-aloud narration for this page — ALSO shown as the "
                    "on-screen read-along caption. One or two short, warm "
                    "picture-book sentences, in the brief's language."
    )
    image_prompt: str = Field(
        description="gpt-image-2 prompt for this page's 1536x1024 illustration, "
                    "in the shared style + consistent character looks. NO text "
                    "inside the illustration (the words are the burned caption)."
    )
    pause_after_ms: int = Field(
        default=500,
        description="Silence after this page's audio (the page turn). 300-700 "
                    "typical; 800-1000 at a big scene shift; 0 for the last page.",
    )

    # Post-render artifact paths (filled by the agent after rendering)
    image_path: str = ""
    audio_path: str = ""
    audio_duration_sec: float = 0.0


class StorybookOutput(BaseModel):
    title: str
    style_anchor: str = Field(
        description="The shared illustration style (medium + palette) + the "
                    "consistent canonical look of each recurring character, so "
                    "every page reads as the same book."
    )
    voice_instructions: str = Field(
        description="English Gemini-TTS direction for a gentle, warm storyteller "
                    "/ bedtime-reader voice — tone, pace, warmth, accent."
    )
    voice: str = Field(
        default="",
        description="Empty → GeminiTTSService derives the voice from "
                    "voice_instructions (gender + persona). OR an explicit "
                    "capitalized Gemini prebuilt voice name (e.g. Vindemiatrix "
                    "gentle female / Charon deep male). OpenAI names "
                    "(alloy/echo/fable/nova/onyx/shimmer) are silently discarded "
                    "by the backend.",
    )
    pages: list[StorybookPage]
    narrator_srt_path: str = ""
    storybook_video_path: str = ""
