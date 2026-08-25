"""Schema definitions for IllustrationAgent input / output interfaces."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Illustration sub-models
# ---------------------------------------------------------------------------

class AppearanceState(BaseModel):
    """Mirrored verbatim from the upstream cast entry's appearance_states.

    The materializer renders ONE extra identity anchor per state (i2i from
    the previous state's anchor — face/wardrobe locked, changed feature
    updated) and attaches to each segment the anchor of the latest state
    whose ``from_segment`` <= that segment. Appearance thus stays in the
    reference-image channel; segments never restate it in prose."""

    state_id: str = ""
    from_segment: str = ""      # seg_NNN — first segment showing this state
    appearance_prompt: str = ""


class CharacterAnchor(BaseModel):
    """A recurring-character identity anchor mirrored from NarrationAgent.

    Materializer uses ``appearance_prompt`` to t2i a portrait still that
    serves as the i2i CHARACTER reference for every segment whose
    ``characters_in_segment`` lists this ``character_id``. The portrait
    is in-memory only and not registered as a workspace artifact —
    downstream consumers see segment illustrations, not anchors.
    """

    character_id: str = ""  # char_001 — mirrored from NarrationCharacter
    appearance_prompt: str = ""  # mirrored verbatim from NarrationCharacter
    appearance_states: list[AppearanceState] = Field(default_factory=list)
    # 1-based index into the run's uploaded reference images, mirrored from
    # the narration script. When set, the anchor is built FROM that photo
    # (i2i) instead of invented from ``appearance_prompt`` (t2i) — the only
    # channel that makes "the finished pictures must match these photos" hold.
    reference_image_index: int | None = None


class IllustrationEntry(BaseModel):
    """One generated illustration aligned to a NarrationSegment.

    The PNG binary is registered as a separate global_memory artifact
    under sys_id ``illustration_<segment_id>`` (Pattern B); downstream
    consumers discover it via caption-based InputResolver routing, not
    by reading a URI field off this entry. Schema is metadata-only.

    ``characters_in_segment`` lists the character_ids whose portrait
    anchors should be attached as i2i CHARACTER references when
    generating THIS segment. Mirrored from NarrationSegment.
    """

    segment_id: str = ""  # seg_001 — mirrored from NarrationAgent
    image_prompt: str = ""  # mirrored from NarrationAgent for traceability
    characters_in_segment: list[str] = Field(default_factory=list)


class IllustrationContent(BaseModel):
    # ISO 639-1 code of the asset's primary language (zh/en/ja/...). Lives on
    # content (the output's only block); propagates downstream. Replaces Meta.
    language: str = "en"
    # Mirrored from NarrationAgent's content.overall_style so the
    # materializer can render it into every image prompt without
    # re-parsing upstream JSON at materialize time.
    overall_style: str = ""
    character_anchors: list[CharacterAnchor] = Field(default_factory=list)
    illustrations: list[IllustrationEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Top-level I/O
# ---------------------------------------------------------------------------

class IllustrationAgentInput(BaseModel):
    """Input payload for IllustrationAgent.

    Raw JSON text of the upstream NarrationAgent output. The agent's
    ``generate()`` parses segments + overall_style out of this text
    (no LLM call) and mirrors them into the output shell so the
    materializer has a stable per-segment worklist.
    """

    narration_script_json_text: str = ""
    # Uploaded reference image files on disk, in upload order. A cast entry's
    # 1-based ``reference_image_index`` indexes into THIS list.
    reference_image_paths: list[str] = Field(default_factory=list)


class IllustrationAgentOutput(BaseModel):
    content: IllustrationContent = Field(default_factory=IllustrationContent)
