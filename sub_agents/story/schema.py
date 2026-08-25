"""StoryAgent output schema.

Drives the entire downstream pipeline:
  - 1 anchor per ON-SCREEN character (no variants), 1 anchor per location, 1 style
    anchor. Voice-only characters (Character.on_screen=False, e.g. a narrator /
    画外旁白) get NO anchor — they carry dialogue but never appear in frame.
  - Per-panel categories  → ShotPromptAgent picks guidance docs per panel
  - Per-panel characters_present → KeyframeAgent picks char anchors as i2i refs
    (voice-only narrators are never listed here);
                                   identity / state changes (wounded, defeated, etc.)
                                   are described in panel.moment_description and
                                   rendered into the storyboard image — NOT as
                                   separate anchors (multiple anchors of the same
                                   character drift independently each render).

Note: Props described inline in Character.look_description (one anchor per
char + equipment combo). Locations same — one canonical look per location;
lighting / state shifts are described in panel.moment_description.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .._categories import ShotCategory


class Character(BaseModel):
    id: str
    role: str
    look_description: str = Field(
        description="Concrete visual: face / hair / build / clothing / handheld equipment inline. "
                    "ONE canonical look for the whole story — state changes (wounded, defeated, "
                    "transformed) are rendered into storyboard panels, not as separate anchors. "
                    "Audit feedback rewrites this field directly (single source of truth)."
    )
    voice_description: str = Field(
        default="",
        description="Concrete VOICE timbre for spoken dialogue / lip-sync — Seedance generates "
                    "native speech from this. 性别 + 年龄感 + 音色质感(低沉/沙哑/清亮/磁性…) + 语速 "
                    "+ 音高 + 口音/方言 + 情绪基调. ONE canonical voice per character. Empty = no "
                    "voice spec (TravelogueAgent / silent characters / legacy story.json without the field). "
                    "e.g. '中年男性，低沉略沙哑带疲惫感，语速偏慢，普通话带轻微北方口音'.",
    )
    on_screen: bool = Field(
        default=True,
        description="False = a VOICE-ONLY character (narrator / 画外旁白 / 解说) that is NEVER "
                    "rendered visually: KeyframeAgent renders no anchor for it, ShotPromptAgent "
                    "never lists it as on-screen cast, and it MUST NOT appear in any "
                    "panel.characters_present. Its dialogue lines still play as 画外 narration "
                    "(lip-sync skipped). Default True = a normal visible character; legacy "
                    "story.json without the field deserializes to True (behavior unchanged).",
    )
    reference_image_index: int | None = Field(
        default=None,
        description="1-based index into the run's reference_images list, set ONLY when this "
                    "entity's identity is LOCKED to a user-uploaded asset (a real product / "
                    "logo / person photo) — KeyframeAgent then renders this entity's anchor by "
                    "i2i FROM that image, preserving its exact identity, instead of synthesizing "
                    "from look_description. None (default) = pure t2i from look_description "
                    "(unchanged behavior). Used for grounded brands/products/people (e.g. ad).",
    )


class Location(BaseModel):
    id: str
    look_description: str = Field(
        description="Concrete environment: sky / ground / lighting / dominant colors / weather / "
                    "architecture. ONE canonical look. Audit feedback rewrites this field directly."
    )
    reference_image_index: int | None = Field(
        default=None,
        description="1-based index into the run's reference_images list, set ONLY when this "
                    "location's identity is LOCKED to a user-uploaded photo (a real place / set). "
                    "KeyframeAgent then renders this location's anchor by i2i FROM that image "
                    "instead of synthesizing from look_description. None (default) = pure t2i.",
    )


class Prop(BaseModel):
    """A standalone HERO object that appears in frame as its OWN subject — a product,
    a brand logo, a signature object (e.g. an ad's product). This is the THIRD anchor
    kind alongside Character and Location. NOT for handheld items / equipment folded
    into a person's look — those stay inline in Character.look_description (per the
    one-anchor-per-character rule). A Prop gets its own identity anchor (an OBJECT card,
    not a person FACE+body card) and is referenced in a panel via characters_present."""
    id: str
    look_description: str = Field(
        description="Concrete visual: shape / color / materials / proportions / markings. "
                    "ONE canonical look. For an asset-grounded product, set reference_image_index "
                    "and describe it faithfully from the uploaded photo."
    )
    reference_image_index: int | None = Field(
        default=None,
        description="1-based index into the run's reference_images list — set when this prop's "
                    "identity is LOCKED to an uploaded asset (a real product / logo). KeyframeAgent "
                    "renders its anchor by i2i FROM that image, preserving identity (shape / colour / "
                    "logo / proportions) exactly. None = synthesized t2i from look_description.",
    )


class StoryboardPanel(BaseModel):
    """One frame inside a shot's storyboard sheet.

    LLM decides panel count and duration per shot (panels' time_range
    should tile [0, ShotIntent.duration_s] without gaps/overlap; not
    enforced here, downstream just reads).
    """
    time_range: tuple[float, float]
    categories: list[ShotCategory] = Field(min_length=1)
    moment_description: str
    dialogue: str | None = Field(
        default=None,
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
    narrative_purpose: str
    panels: list[StoryboardPanel] = Field(min_length=1)
    primary_location: str = Field(description="Must equal one location id.")
    notes: str | None = None
    audit_notes: str = Field(
        default="",
        description="Storyboard-render-time constraints synthesized from VLM audit corrections "
                    "across prior runs. Shot has no main 'description' field (unlike char/loc) "
                    "so this dedicated field holds audit feedback. KeyframeAgent planner reads "
                    "this when generating storyboard_prompt; future runs benefit from past lessons.",
    )


class StoryOutput(BaseModel):
    title: str
    logline: str
    setting: str = Field(
        description="Cultural / era / geographic context anchor — 1-2 sentences "
                    "fixing time period (e.g. 'Ancient China, Tang dynasty / "
                    "Edo-period Japan / 1980s Hong Kong / present-day Tokyo'), "
                    "genre world (wuxia / cyberpunk / Western / sci-fi), and "
                    "ethnicity of the cast (East Asian / Black / Latine / White / "
                    "mixed). Propagates into EVERY downstream render (character + "
                    "location anchors, storyboards, shot prompts) so models don't "
                    "default to their training bias (typically Western/contemporary)."
    )
    style_anchor: str = Field(
        description="One- to two-sentence visual style brief. MUST START by naming the "
                    "visual MEDIUM (真人实拍电影 / 2D 动漫 / 绘本插画 / 3D 渲染 / 定格动画 等) — "
                    "downstream image + video gen defers to this for medium, so be explicit. "
                    "Then cover: color palette / lighting key / aesthetic reference "
                    "(film / director / era / movement) / texture (photo, painted, grainy, "
                    "glossy) / contrast. "
                    "Describes ONLY film-wide medium + palette + tone — it MUST NOT contain "
                    "any character/scene-specific costume / makeup / props / weapons (e.g. one "
                    "character's 脸谱 or 铠甲); those belong in that character's look_description, "
                    "else they contaminate every other character's anchor. "
                    "VISUAL-ONLY (it drives image/video gen): NEVER audio / foley / SFX / "
                    "music (that is the shot prompt's [音效]) and NEVER subtitles / captions / "
                    "on-screen text (burned downstream by the subtitle agent; written here the "
                    "image model bakes garbled text into the frame and contradicts the "
                    "no-subtitle render rule). "
                    "style_anchor is VISUAL aesthetics; setting is "
                    "WORLD context — they complement, not overlap. "
                    "Audit feedback rewrites this field directly."
    )
    dialogue_language: str = Field(
        default="",
        description="The language the characters SPEAK — drives Seedance native "
                    "dialogue audio / lip-sync and the downstream [对白] language. "
                    "EXTRACTED from the user goal when it states one (e.g. 'spoken "
                    "dialogue in English' / '对白用中文'), otherwise INFERRED from "
                    "`setting` — same de-hardcoded principle as style_anchor (medium) "
                    "and narration language: never pinned in code. Free-form string "
                    "(e.g. 'English' / 'Mandarin Chinese' / '关西腔日语'), NOT an enum. "
                    "Every `dialogue` string in this story is written in this language. "
                    "Empty = legacy story.json without the field; downstream then keeps "
                    "each dialogue line in whatever language it was written in (verbatim, "
                    "no translation).",
    )
    subtitle_language: str = Field(
        default="",
        description="The language of the BURNED-IN subtitles (a separate decision "
                    "from spoken audio — a Mandarin film may carry English subs, or "
                    "vice versa). EXTRACTED from the user goal when it states one "
                    "(e.g. '中文字幕' → 'zh', 'English subtitles' → 'en'); otherwise "
                    "leave empty. De-hardcoded like dialogue_language: the goal's "
                    "stated subtitle language MUST flow through to the downstream "
                    "subtitle burn, not be overridden by a code default. Use a short "
                    "ISO-ish code ('zh' / 'en' / 'ja'). Empty = caller/CLI decides "
                    "(legacy default 'en').",
    )
    characters: list[Character] = Field(
        default_factory=list,
        description="Required for StoryAgent (narrative needs ≥1 character). "
                    "TravelogueAgent may legitimately produce empty list (pure environment tour).",
    )
    locations: list[Location] = Field(min_length=1)
    props: list[Prop] = Field(
        default_factory=list,
        description="Standalone HERO objects / products / logos that appear in frame as their "
                    "OWN subject (e.g. an ad's product, a brand logo). Empty for most narrative "
                    "stories — handheld items / equipment stay inline in Character.look_description. "
                    "Each prop gets its own OBJECT identity anchor and is referenced in a panel via "
                    "characters_present (treated as an in-frame subject).",
    )
    shots: list[ShotIntent] = Field(min_length=1)
