"""HighlightAgent output schema (sub_agents style)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class HighlightClip(BaseModel):
    clip_id: str  # clip_NNN
    start_time: float
    end_time: float
    reason: str = ""


class HighlightOutput(BaseModel):
    criteria: str = ""
    clips: list[HighlightClip] = Field(default_factory=list)
    reel_path: str = ""
    clip_count: int = 0
    total_highlight_seconds: float = 0.0
