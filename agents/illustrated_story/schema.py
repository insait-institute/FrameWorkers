"""Schema definitions for IllustratedStoryAgent input / output interfaces."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Narration sub-models
# ---------------------------------------------------------------------------

class NarrationLine(BaseModel):
    """A single TTS-sized line of narrator prose.

    ``line_id`` is globally sequential across every segment (ln_001,
    ln_002, ...) — SlideshowNarratorAgent's TTS materializer uses it to stamp
    timestamps back onto the SRT and segment_timing artifacts.
    """

    line_id: str = ""  # ln_001
    text: str = Field("", json_schema_extra={"creative": True})
    pause_after_ms: int = Field(
        0,
        description=(
            "Silence to insert AFTER this line in the concatenated narrator "
            "audio. 0 for flowing prose, 300-600 for paragraph breaks, "
            "800-1200 for dramatic pauses or scene shifts."
        ),
    )


class AppearanceState(BaseModel):
    """One story-driven APPEARANCE state change of a cast member.

    The illustration stage renders one extra identity anchor PER STATE
    (i2i from the previous state's anchor, so the face/wardrobe stay
    locked while the changed feature updates) and attaches the anchor
    matching each segment's position in the story. Appearance therefore
    lives in the REFERENCE-IMAGE channel — segments never need to
    restate it in prose (the per-page-restatement approach measured a
    2/8 LLM compliance rate on the Magi haircut; a single declared
    state boundary is enforceable structurally)."""

    state_id: str = ""        # short slug, e.g. "post_haircut"
    from_segment: str = ""    # seg_NNN — FIRST segment showing this state
    appearance_prompt: str = Field(
        "", json_schema_extra={"creative": True},
    )  # the SAME person with the change, e.g. "the same woman, her long
    #    brown hair now cut short into tiny close-lying curls"


class NarrationCharacter(BaseModel):
    """One recurring VISUAL SUBJECT of the narrated piece.

    Usually a person, but anything whose look must stay identical across
    pages belongs here: the bridge a restoration film is about, a product,
    a place returned to again and again. The name is historical — the
    anchoring machinery never cared whether the subject has a face.

    Cross-segment identity is enforced downstream by
    IllustrationMaterializer: it t2i's an anchor from ``appearance_prompt``
    and attaches that anchor as a reference when generating any segment
    whose ``characters_in_segment`` lists this ``character_id``. So
    ``appearance_prompt`` must be specific enough that an image model can
    render a recognisable identity from text alone (face, hair, age,
    distinctive wardrobe — or for an object, its shape, materials and
    proportions). Only include subjects that appear in 2+ segments —
    single-appearance figures don't need anchoring.

    When the user UPLOADED a photo of this subject, set
    ``reference_image_index`` instead of relying on prose: the anchor is
    then built FROM that photo, which is the only way "the bridge in the
    film has to match these photos" can actually hold. Prose alone does
    not lock a look — topic 14 described "a single segmental arch" in the
    brief and the illustration came back with five arches.
    """

    character_id: str = ""  # char_001
    appearance_states: list[AppearanceState] = Field(default_factory=list)
    name: str = Field("", json_schema_extra={"creative": True})
    appearance_prompt: str = Field("", json_schema_extra={"creative": True})
    reference_image_index: int | None = Field(
        default=None,
        description="1-based index into the run's reference_images list, set "
                    "ONLY when this subject's identity is LOCKED to a "
                    "user-uploaded photo (a real person / place / object the "
                    "film must match). Leave null when the look is invented "
                    "from the prose.",
    )


class NarrationSegment(BaseModel):
    """One visual beat: a group of narrator lines read over ONE illustration.

    ``image_prompt`` is the stand-alone scene description IllustrationAgent
    passes to the image model; art-style words belong in ``overall_style``,
    not here (so swapping the anchor style is a single-field edit).

    ``characters_in_segment`` lists the cast character_ids visible in
    THIS segment's illustration — the materializer attaches each
    listed character's portrait anchor as a CHARACTER reference for
    cross-segment identity consistency. Empty list when no cast
    member is visible (pure landscape / object segment).
    """

    segment_id: str = ""  # seg_001
    image_prompt: str = Field("", json_schema_extra={"creative": True})
    lines: list[NarrationLine] = Field(default_factory=list)
    characters_in_segment: list[str] = Field(default_factory=list)
    # Optional AUTHORED on-screen card for this page — a short label of the
    # page's key point, burned by the compositor as a styled card (its
    # timing comes from the narrator's absolute per-segment window). Only
    # authored when the brief asks for on-screen key-point cards / 字幕卡;
    # it is NEVER a restatement of the narration sentence (that already
    # reaches the viewer as audio + caption).
    key_point_card: str = Field("", json_schema_extra={"creative": True})


class NarrationContent(BaseModel):
    language: str = Field(
        "",
        json_schema_extra={"creative": True},
        description="IETF language tag, e.g. 'zh-CN', 'en-US'.",
    )
    overall_style: str = Field(
        "",
        json_schema_extra={"creative": True},
        description=(
            "Short visual-style string (3-8 words) used by IllustrationAgent "
            "as a cross-segment art-style anchor, e.g. "
            "'watercolor storybook, warm palette, soft edges'."
        ),
    )
    voice: str = Field(
        "",
        description=(
            "Explicit TTS voice name (capitalized Gemini prebuilt, e.g. "
            "'Vindemiatrix' / 'Charon'), or '' to let the TTS backend derive "
            "the voice from voice_instructions. Restored from the merged "
            "StorybookAgent head — rides the narrator_voice_spec artifact to "
            "the narrator TTS step."
        ),
    )
    voice_instructions: str = Field(
        "",
        json_schema_extra={"creative": True},
        description=(
            "Free-form TTS direction casting the narrator voice to MATCH the "
            "register (bedtime-reader for children's, documentary/dramatic for "
            "the richer register) — gender first, then tone, pace, warmth, "
            "accent; 40-100 words."
        ),
    )
    cast: list[NarrationCharacter] = Field(default_factory=list)
    segments: list[NarrationSegment] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Top-level I/O
# ---------------------------------------------------------------------------

class IllustratedStoryAgentInput(BaseModel):
    """Input payload for IllustratedStoryAgent — raw creative brief JSON text.

    Accepts both a short brief ('a story about a lonely lighthouse keeper')
    and a long already-written prose. The agent's LLM decides how much to
    expand vs preserve verbatim — same contract StoryAgent uses.
    """

    creative_brief_json_text: str = ""
    # JSON array of image-intake payloads, in upload order. 1-based positions
    # in THIS array are what ``reference_image_index`` points at.
    reference_images_json_text: str = ""
    # Optional: transcript JSON of a user-supplied audio recording whose spoken
    # words ARE the content. Non-empty → narrate those exact words verbatim.
    source_transcript_json_text: str = ""


class IllustratedStoryAgentOutput(BaseModel):
    content: NarrationContent = Field(default_factory=NarrationContent)
