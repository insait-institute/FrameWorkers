"""Shared StoryOutput contract for the cine-chain story BRAINS (narrative /
travelogue / explainer / adaptation / news / advertisement).

(IllustratedStoryAgent is NOT one of these — it is the separate
illustrated-storytelling head with its OWN narration-script schema, rendered by
IllustrationAgent + SlideshowNarratorAgent + CompositorAgent, never through shot_prompt / clip.
StorybookAgent, the retired children's-picture-book head, was in this same
illustrated family — never a cine brain either.)

This is the ONE shared I/O contract every story brain uses — moved out of
``agents/narrative/schema.py`` so the other 6 brains reuse it WITHOUT
hand-copying the field list (the BRAIN_FIELD_CHECKLIST drift guard exists
because hand-copied field lists drifted: subtitle_language / on_screen were
added to one brain and silently dropped from others).

Each brain keeps its OWN system prompt (genre-specific CRAFT) and its own
``recompute_metrics`` — only the schema, the input/output envelope, the
evaluator, and the descriptor scaffolding are shared.

The content sub-models port ``sub_agents/story/schema.py``'s StoryOutput shape
(rich shot / panel cinematic plan), but ShotCategory is imported from
``agents._shot_craft.categories`` (single source of truth — never re-defined
here).

StoryBrainOutput follows the agents/ Meta + content + metrics convention.
The content body IS the StoryOutput body (title .. shots); ``metrics`` carries
derived counts only.

Drives the downstream cinematic line:
  - 1 anchor per ON-SCREEN character (no variants), 1 anchor per location,
    1 anchor per hero prop, 1 style anchor. Voice-only characters
    (Character.on_screen=False, e.g. a narrator / 画外旁白) get NO anchor.
  - Per-panel categories  → shot-prompt stage picks guidance docs per panel.
  - Per-panel characters_present → keyframe stage picks char / prop anchors
    as i2i refs; identity / state changes (wounded, defeated, etc.) are
    described in panel.moment_description and rendered into the storyboard
    image — NOT as separate anchors (multiple anchors of the same entity
    drift independently each render).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .categories import ShotCategory


# ---------------------------------------------------------------------------
# Input — the ONE shared input every story brain consumes
# ---------------------------------------------------------------------------

class StoryBrainInput(BaseModel):
    """Input payload for any story brain — univa-style JSON-text pass-through.

    ``creative_brief_json_text`` is the **entire** upstream creative-brief
    payload serialized as a raw JSON text blob. The brain's LLM reads this
    text directly and extracts the brief from whatever shape it finds
    (typically ``content.text``). There is NO field-name unpacking in
    ``build_input`` or in the agent — this removes the hidden string-keyed
    coupling between the upstream producer's internal field names and this
    consumer (loose-in, per the framework's Postel's-Law contract).

    ``reference_analysis_json_text`` is the optional scene-level video-
    analysis payload of an inspiration / reference video. When present the
    LLM should treat its genre / mood / entities / scene summaries as
    creative seeds for the new story (matching tone / pacing), alongside the
    primary brief. Empty string when no reference analysis was routed in.
    """

    creative_brief_json_text: str = ""
    reference_analysis_json_text: str = ""


# ---------------------------------------------------------------------------
# Content sub-models (ported from sub_agents/story/schema.py::StoryOutput)
# ---------------------------------------------------------------------------

class Character(BaseModel):
    id: str
    role: str = Field(json_schema_extra={"creative": True})
    look_description: str = Field(
        json_schema_extra={"creative": True},
        description="Concrete visual: face / hair / build / clothing / handheld equipment inline. "
                    "ONE canonical look for the whole story — state changes (wounded, defeated, "
                    "transformed) are rendered into storyboard panels, not as separate anchors. "
                    "Audit feedback rewrites this field directly (single source of truth)."
    )
    voice_description: str = Field(
        default="",
        json_schema_extra={"creative": True},
        description="Concrete VOICE timbre for spoken dialogue / lip-sync — Seedance generates "
                    "native speech from this. 性别 + 年龄感 + 音色质感(低沉/沙哑/清亮/磁性…) + 语速 "
                    "+ 音高 + 口音/方言 + 情绪基调. ONE canonical voice per character. Empty = no "
                    "voice spec (silent characters / legacy story without the field). "
                    "e.g. '中年男性，低沉略沙哑带疲惫感，语速偏慢，普通话带轻微北方口音'.",
    )
    on_screen: bool = Field(
        default=True,
        description="False = a VOICE-ONLY character (narrator / 画外旁白 / 解说) that is NEVER "
                    "rendered visually: the keyframe stage renders no anchor for it, the shot-prompt "
                    "stage never lists it as on-screen cast, and it MUST NOT appear in any "
                    "panel.characters_present. Its dialogue lines still play as 画外 narration "
                    "(lip-sync skipped). Default True = a normal visible character.",
    )
    reference_image_index: int | None = Field(
        default=None,
        description="1-based index into the run's reference_images list, set ONLY when this "
                    "entity's identity is LOCKED to a user-uploaded asset (a real product / "
                    "logo / person photo) — the keyframe stage then renders this entity's anchor "
                    "by i2i FROM that image, preserving its exact identity, instead of synthesizing "
                    "from look_description. None (default) = pure t2i from look_description.",
    )


class Location(BaseModel):
    id: str
    look_description: str = Field(
        json_schema_extra={"creative": True},
        description="Concrete environment: sky / ground / lighting / dominant colors / weather / "
                    "architecture. ONE canonical look. Audit feedback rewrites this field directly."
    )
    reference_image_index: int | None = Field(
        default=None,
        description="1-based index into the run's reference_images list, set ONLY when this "
                    "location's identity is LOCKED to a user-uploaded photo (a real place / set). "
                    "The keyframe stage then renders this location's anchor by i2i FROM that image "
                    "instead of synthesizing from look_description. None (default) = pure t2i.",
    )


class Prop(BaseModel):
    """A standalone HERO object that appears in frame as its OWN subject — a product,
    a brand logo, a signature object. This is the THIRD anchor kind alongside Character
    and Location. NOT for handheld items / equipment folded into a person's look —
    those stay inline in Character.look_description (per the one-anchor-per-character
    rule). A Prop gets its own identity anchor (an OBJECT card, not a person FACE+body
    card) and is referenced in a panel via characters_present."""
    id: str
    look_description: str = Field(
        json_schema_extra={"creative": True},
        description="Concrete visual: shape / color / materials / proportions / markings. "
                    "ONE canonical look. For an asset-grounded product, set reference_image_index "
                    "and describe it faithfully from the uploaded photo."
    )
    reference_image_index: int | None = Field(
        default=None,
        description="1-based index into the run's reference_images list — set when this prop's "
                    "identity is LOCKED to an uploaded asset (a real product / logo). The keyframe "
                    "stage renders its anchor by i2i FROM that image, preserving identity (shape / "
                    "colour / logo / proportions) exactly. None = synthesized t2i from look_description.",
    )


# Speaker ids that mean "not an on-screen mouth". ShotPromptAgent deletes these
# lines before building the video prompt (narration is the Voiceover stage's
# job, and leaving it in makes the video model voice it as well), so the
# per-panel speaking budget must not bill them to the video model's window —
# the shot-level budget still counts them, because the words still have to fit
# the film's timeline whoever speaks them. Single source of truth: imported by
# agents/shot_prompt/agent.py and agents/_shot_craft/brain_evaluator.py.
NARRATOR_SPEAKER_IDS = frozenset(
    {"narrator", "narration", "旁白", "vo", "voiceover", "voice_over"}
)


class StoryboardPanel(BaseModel):
    """One frame inside a shot's storyboard sheet.

    LLM decides panel count and duration per shot (panels' time_range
    should tile [0, ShotIntent.duration_s] without gaps/overlap; the
    evaluator enforces the tiling, downstream just reads).
    """
    time_range: tuple[float, float]
    categories: list[ShotCategory] = Field(min_length=1)
    moment_description: str = Field(json_schema_extra={"creative": True})
    dialogue: str | None = Field(
        default=None,
        json_schema_extra={"creative": True},
        description="If set, format MUST be '<character_id>: <text>' — speaker prefix "
                    "required so downstream lip-sync knows whose mouth moves. "
                    "Example: 'wei: 你的剑变钝了，师兄。'  null if silent panel.",
    )
    characters_present: list[str] = Field(
        default_factory=list,
        description="List of in-frame SUBJECT ids appearing in this panel — character_id "
                    "values AND prop_id values (a hero product/object is an in-frame subject "
                    "too). Locations are at shot level (primary_location), not per panel. "
                    "Voice-only characters (on_screen=False) are NEVER listed.",
    )


class ShotIntent(BaseModel):
    shot_id: str
    duration_s: float
    narrative_purpose: str = Field(json_schema_extra={"creative": True})
    panels: list[StoryboardPanel] = Field(min_length=1)
    primary_location: str = Field(description="Must equal one location id.")
    notes: str | None = None
    audit_notes: str = Field(
        default="",
        description="Storyboard-render-time constraints synthesized from VLM audit corrections "
                    "across prior runs. Shot has no main 'description' field (unlike char/loc) "
                    "so this dedicated field holds audit feedback. The keyframe planner reads "
                    "this when generating the storyboard prompt; future runs benefit from past lessons.",
    )


# ---------------------------------------------------------------------------
# Content + metrics + top-level output (agents/ Meta+content+metrics form)
# ---------------------------------------------------------------------------

class StoryContent(BaseModel):
    """The StoryOutput body — title .. shots (ported from sub_agents)."""

    title: str = Field(default="", json_schema_extra={"creative": True})
    logline: str = Field(default="", json_schema_extra={"creative": True})
    setting: str = Field(
        default="",
        json_schema_extra={"creative": True},
        description="Cultural / era / geographic context anchor — 1-2 sentences fixing time "
                    "period, genre world (wuxia / cyberpunk / Western / sci-fi), and ethnicity "
                    "of the cast. Propagates into EVERY downstream render so models don't default "
                    "to their training bias (typically Western/contemporary)."
    )
    style_anchor: str = Field(
        default="",
        json_schema_extra={"creative": True},
        description="One- to two-sentence visual style brief. MUST START by naming the visual "
                    "MEDIUM (真人实拍电影 / 2D 动漫 / 绘本插画 / 3D 渲染 / 定格动画 等) — downstream "
                    "image + video gen defers to this for medium. Then: color palette / lighting "
                    "key / aesthetic reference / texture / contrast. Film-wide medium + palette + "
                    "tone ONLY — no character/scene-specific costume / makeup / props / weapons "
                    "(those belong in look_description). VISUAL-ONLY: no audio / foley / SFX / music, "
                    "no subtitles / captions / on-screen text, no camera / lens language."
    )
    dialogue_language: str = Field(
        default="",
        description="The language the characters SPEAK — drives Seedance native dialogue audio / "
                    "lip-sync and the downstream [对白] language. Extracted from the user goal when "
                    "stated, otherwise inferred from `setting`; never pinned in code. Free-form "
                    "string (e.g. 'English' / 'Mandarin Chinese'), NOT an enum. Every `dialogue` "
                    "string in this story is written in this language.",
    )
    subtitle_language: str = Field(
        default="",
        description="The language of the BURNED-IN subtitles (a separate decision from spoken "
                    "audio). Extracted from the user goal when stated (e.g. '中文字幕' → 'zh', "
                    "'English subtitles' → 'en'); OTHERWISE default to this story's own "
                    "`dialogue_language` as a short ISO code. Short ISO-ish code "
                    "('zh' / 'en' / 'ja'). Do NOT leave this empty: an empty value makes the "
                    "compositor fall back to burning EVERY subtitle track, which "
                    "double-subtitles a translated / bilingual film.",
    )
    characters: list[Character] = Field(default_factory=list)
    props: list[Prop] = Field(
        default_factory=list,
        description="Standalone HERO objects / products / logos that appear in frame as their "
                    "OWN subject. Empty for most narrative stories — handheld items / equipment "
                    "stay inline in Character.look_description.",
    )
    locations: list[Location] = Field(default_factory=list)
    shots: list[ShotIntent] = Field(default_factory=list)


class StoryBrainOutput(BaseModel):
    """Top-level story-brain output — content only (no Meta / metrics block).

    Shared by all 7 brains. The story's language lives in
    ``content.dialogue_language`` / ``content.subtitle_language`` (richer than
    the old generic ``meta.language``); the structural invariants are enforced
    by the shared ``StoryBrainEvaluator`` (see ``brain_evaluator.py``).
    """

    content: StoryContent = Field(default_factory=StoryContent)
