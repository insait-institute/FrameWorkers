"""VideoAnalysisAgent output schema (sub_agents style — no Director Meta/metrics
envelope). One scene-by-scene structured breakdown of an existing video; the
``scenes`` list (timecodes + tension_score + is_climax_candidate) is what the
HighlightAgent consumes to pick reel clips."""
from __future__ import annotations

from pydantic import BaseModel, Field


class SceneSegment(BaseModel):
    scene_id: str  # scene_NNN
    start_time: float
    end_time: float
    description: str = ""
    setting: str = ""
    mood: str = ""
    entities: list[str] = Field(default_factory=list)
    tension_score: float = 0.0  # 0.0-1.0
    is_climax_candidate: bool = False


class VideoSummary(BaseModel):
    title: str = ""
    summary: str = ""
    genre: str = ""
    language: str = ""
    duration_seconds: float = 0.0


class VideoAnalysisOutput(BaseModel):
    video_summary: VideoSummary
    scenes: list[SceneSegment] = Field(default_factory=list)
    # pure-derived (filled by the agent, not the LLM)
    scene_count: int = 0
    entity_count: int = 0
