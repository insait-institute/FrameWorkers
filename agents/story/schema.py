"""Schema definitions for StoryAgent input / output interfaces."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Story Blueprint sub-models
# ---------------------------------------------------------------------------

class StyleInfo(BaseModel):
    genre: list[str] = Field(default_factory=list, json_schema_extra={"creative": True})
    tone_keywords: list[str] = Field(default_factory=list, json_schema_extra={"creative": True})


class CastMember(BaseModel):
    character_id: str = ""
    name: str = Field("", json_schema_extra={"creative": True})
    role: str = ""  # protagonist | antagonist | support
    profile: str = Field("", json_schema_extra={"creative": True})
    motivation: str = Field("", json_schema_extra={"creative": True})
    flaw: str = Field("", json_schema_extra={"creative": True})


class Location(BaseModel):
    location_id: str = ""
    name: str = Field("", json_schema_extra={"creative": True})
    description: str = Field("", json_schema_extra={"creative": True})


class StoryArcStep(BaseModel):
    step_id: str = ""
    order: int = 0
    step_type: str = ""  # setup | inciting | turn | crisis | climax | resolution
    summary: str = Field("", json_schema_extra={"creative": True})
    conflict: str = Field("", json_schema_extra={"creative": True})
    turning_point: str = Field("", json_schema_extra={"creative": True})


class SceneOutlineItem(BaseModel):
    scene_id: str = ""
    order: int = 0
    linked_step_id: str = ""
    location_id: str = ""
    time_of_day_hint: str = "DAY"  # DAY | NIGHT | CUSTOM
    characters_present: list[str] = Field(default_factory=list)
    goal: str = Field("", json_schema_extra={"creative": True})
    conflict: str = Field("", json_schema_extra={"creative": True})
    turn: str = Field("", json_schema_extra={"creative": True})


# ---------------------------------------------------------------------------
# Story Blueprint content
# ---------------------------------------------------------------------------

class StoryBlueprintContent(BaseModel):
    # ISO 639-1 code of the asset's primary language (zh/en/ja/...). Lives on
    # content (the output's only block); propagates downstream. Replaces Meta.
    language: str = "en"
    logline: str = Field("", json_schema_extra={"creative": True})
    style: StyleInfo = Field(default_factory=StyleInfo)
    cast: list[CastMember] = Field(default_factory=list)
    locations: list[Location] = Field(default_factory=list)
    story_arc: list[StoryArcStep] = Field(default_factory=list)
    scene_outline: list[SceneOutlineItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Top-level I/O
# ---------------------------------------------------------------------------

class StoryBlueprint(BaseModel):
    """Full Story Blueprint asset."""

    content: StoryBlueprintContent = Field(default_factory=StoryBlueprintContent)


class StoryAgentInput(BaseModel):
    """Input payload for StoryAgent — univa-style JSON-text pass-through.

    ``creative_brief_json_text`` is the **entire** upstream text-intake
    payload serialized as a raw JSON text blob. This agent's LLM reads
    this text directly and extracts the brief from whatever shape it
    finds (typically ``content.text``). There is NO field-name unpacking
    in ``build_input`` or in the agent — this removes the hidden
    string-keyed coupling between the upstream text-intake's internal
    field names and this consumer.

    ``reference_analysis_json_text`` is the optional scene-level video-
    analysis payload of an inspiration / reference video. When present the LLM
    should treat its genre / mood / entities / scene summaries as
    creative seeds for the new story (matching tone / template pacing),
    alongside the primary brief — enabling flows like "analyse this hit
    drama and write me a same-genre sequel story". Empty string when
    no reference analysis was routed in.
    """

    creative_brief_json_text: str = ""
    reference_analysis_json_text: str = ""


class StoryAgentOutput(StoryBlueprint):
    """Output payload for StoryAgent (alias for StoryBlueprint)."""

    pass
