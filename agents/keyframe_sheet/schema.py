"""Schema definitions for KeyframeSheetAgent input / output interfaces.

This is the SHEET-model keyframe agent: it produces per-entity multi-view
identity ANCHOR cards (one per unique on-screen character / location / prop)
and ONE multi-panel STORYBOARD SHEET per shot. It is the agents/ framework
FORM around the verified ``sub_agents/keyframe`` CRAFT.

Contrast with the OLD 3-layer ``agents/keyframe`` model (global anchors →
per-scene stability frames → one still per shot). Here there is no L2 scene
layer and no per-shot single still — instead each shot is a multi-panel sheet
the downstream video stage consumes per panel.

Loose-in: the agent's LLM reads the upstream story as raw JSON text and
RE-EMITS its own keyframe plan (anchors + per-shot panels + storyboard
prompt). There is NO Python key-access on the upstream payload anywhere in
this package (see CLAUDE.md §7).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..common_schema import ImageReferenceEntry


# ---------------------------------------------------------------------------
# Anchor sub-models — one multi-view identity card per unique entity
# ---------------------------------------------------------------------------

class EntityAnchor(BaseModel):
    """A single multi-view identity anchor card for one entity.

    ``views`` lists the labelled sections the materializer stamps / renders
    for this card (character → FACE/FRONT; location → FRONT/BACK/OVERHEAD;
    prop → HERO/FRONT). ``prompt_summary`` is the canonical look the
    materializer feeds the image model.

    ``reference_image_uri`` is a RUNTIME channel: ``KeyframeSheetAgent``
    pre-fills it (after the LLM call) with a user-uploaded reference path so
    the materializer renders this card by i2i FROM that image instead of t2i.
    It is persisted in the JSON artifact (NOT ``Field(exclude=True)``) — same
    rationale as ``agents/keyframe/schema.py::StabilityAnchorKeyframe``:
    base_agent feeds the materializer ``output.model_dump(...)`` and Pydantic
    v2 honors field-level exclude on every dump variant.
    """

    entity_id: str = ""  # char_001 / loc_001 / prop_001 — copied verbatim from upstream
    prompt_summary: str = Field("", json_schema_extra={"creative": True})
    views: list[str] = Field(default_factory=list)
    reference_image_uri: str = ""


# ---------------------------------------------------------------------------
# Re-emitted shot panels + storyboard sheet plan
# ---------------------------------------------------------------------------

class ReEmittedPanel(BaseModel):
    """One panel of a shot's storyboard sheet, carrying ONLY what the
    keyframe materializer needs to lay out + render the sheet:

      * ``panel_index`` + the panel COUNT → the materializer derives grid
        geometry from ``len(panels)`` on THIS output (never from
        resolved_artifacts), so the panel list is the single source of truth
        for the sheet layout.
      * ``characters_present`` → which entity anchors to pull as i2i identity
        refs for this panel; the evaluator enforces referential integrity
        against the declared anchor ids (character ∪ prop).

    The narrative fields (``moment_description`` / ``categories`` /
    ``dialogue``) are NOT carried here — those are authored by the upstream
    story brain (``_shot_craft.StoryboardPanel``) and read by the downstream
    shot-prompt stage DIRECTLY from the story payload (it already treats the
    story as the structural source of truth and the keyframes only as shot-id
    confirmation). Re-emitting them here was redundant pass-through + an LLM
    drift vector, so they were dropped.
    """

    panel_index: int = 0
    characters_present: list[str] = Field(default_factory=list)


class ShotVisualPack(BaseModel):
    """Per-shot storyboard-sheet plan.

    ``primary_location`` is copied verbatim from the upstream shot — the
    evaluator enforces it is one of the declared location anchor ids.
    ``storyboard_prompt`` is the authored raw image-model prompt that renders
    the multi-panel sheet; the materializer sends it through the image service
    as-is (no ImageSemanticContext composing).
    """

    shot_id: str = ""
    primary_location: str = ""
    panels: list[ReEmittedPanel] = Field(default_factory=list)
    storyboard_prompt: str = Field("", json_schema_extra={"creative": True})


# ---------------------------------------------------------------------------
# Content + metrics + top-level output (agents/ Meta+content+metrics form)
# ---------------------------------------------------------------------------

class AnchorsContent(BaseModel):
    """The three anchor families, each keyed implicitly by ``entity_id`` order.

    Kept as lists (not dicts) so the JSON template the LLM fills is regular
    and the evaluator can check id format / uniqueness; downstream callers
    that want a dict can build ``{a.entity_id: a}`` themselves.
    """

    character_anchors: list[EntityAnchor] = Field(default_factory=list)
    location_anchors: list[EntityAnchor] = Field(default_factory=list)
    prop_anchors: list[EntityAnchor] = Field(default_factory=list)


class KeyframeSheetContent(BaseModel):
    # ISO 639-1 code of the story's primary language (zh / en / ja / ...).
    # Lives on content (the output's only block); propagates downstream so
    # audio / video gen honor one language. Replaces the old top-level Meta.
    language: str = "en"
    anchors: AnchorsContent = Field(default_factory=AnchorsContent)
    # Per-shot storyboard sheets keyed by shot_id (sh_NNN). dict so the
    # evaluator's "a pack per shot_id" check is direct and the materializer
    # can iterate stably.
    shot_visuals: dict[str, ShotVisualPack] = Field(default_factory=dict)
    # LLM-authored style mirror — collected from the upstream story's
    # style_anchor / setting; the materializer may weave these into raw
    # prompts. Top-level on the agent's OWN output (no upstream traversal).
    style_notes: list[str] = Field(default_factory=list)
    must_avoid: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Top-level I/O
# ---------------------------------------------------------------------------

class KeyframeSheetOutput(BaseModel):
    """Full sheet-model keyframe package — content only (no Meta / metrics)."""

    content: KeyframeSheetContent = Field(default_factory=KeyframeSheetContent)


# --- Input types ---

class KeyframeSheetAgentInput(BaseModel):
    """Input payload for KeyframeSheetAgent — loose-in JSON-text pass-through.

    ``story_json_text`` is the **entire** upstream story-brain payload
    serialized as a raw JSON text blob (``StoryBrainOutput`` shape, but the
    agent assumes nothing about field names). This agent's LLM reads this
    text directly and RE-EMITS its own keyframe plan — there is NO field-name
    unpacking in ``build_input`` or in the agent code (CLAUDE.md §7).

    The four reference lists are typed image references selected via their
    respective labels; each entry carries a direct ``path`` that
    ``KeyframeSheetAgent`` pre-fills into the matching anchor's
    ``reference_image_uri`` (runtime channel) so the materializer can use the
    user-supplied image instead of running text-to-image.
    """

    story_json_text: str = ""
    character_references: list[ImageReferenceEntry] = Field(default_factory=list)
    location_references: list[ImageReferenceEntry] = Field(default_factory=list)
    prop_references: list[ImageReferenceEntry] = Field(default_factory=list)
    style_references: list[ImageReferenceEntry] = Field(default_factory=list)
