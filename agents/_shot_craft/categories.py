"""Per-panel shot category catalog.

Multi-label: a single storyboard panel can carry multiple categories
(e.g. ``[ACTION_FIGHT, DIALOGUE_TWO_SHOT]`` for "fight + shouting").
ShotPromptAgent loads all matching guidance docs and asks the LLM to
weave their emphases into a single coherent prompt.

Each member maps to ``agents/shot_prompt/guidance/<value>.md``.

``CATEGORY_DEFINITIONS`` is the one-line meaning of each value. It is rendered
next to the enum in every brain's prompt (``brain_common.CATEGORY_LIST``): a
bare enum name invites the LLM to guess — 2026-09-09 booth audit found
``action_fight`` on 14/16 gentle one-sentence stories (kite flying, a dog
greeting its owner) simply because "something moves". Add a member → add its
definition AND its guidance doc; the test suite checks both.

Note: current set mixes content (transformation/action/dialogue/monologue)
and framing (close_up/wide/two_shot) dimensions. Flat for prototyping;
split into two enums when programmatic framing control is needed.
"""
from __future__ import annotations

from enum import Enum


class ShotCategory(str, Enum):
    TRANSFORMATION_BODY_HORROR = "transformation_body_horror"
    ACTION_FIGHT = "action_fight"
    EMOTIONAL_CLOSE_UP = "emotional_close_up"
    ESTABLISHING_WIDE = "establishing_wide"
    DIALOGUE_TWO_SHOT = "dialogue_two_shot"
    INNER_MONOLOGUE_VO = "inner_monologue_VO"
    # Gentle registers — comedy and everyday tenderness had no home before, so
    # brains stretched action_fight / body_horror over them.
    COMEDIC_BEAT = "comedic_beat"                  # a gag: setup → turn → deadpan hold
    QUIET_SLICE_OF_LIFE = "quiet_slice_of_life"    # small everyday gesture, held frame, warmth
    # Public-service / education (ExplainerAgent) — non-dramatic explainer modes.
    EXPLAINER_DEMO = "explainer_demo"          # calm live demo of a correct step
    INFOGRAPHIC_MOTION = "infographic_motion"  # wordless 2D symbolic / motion-graphic
    # Advertisement / commercial (AdvertisementAgent) — product-centric, not narrative.
    PRODUCT_HERO = "product_hero"              # product beauty / hero / material close-up / end-frame
    LIFESTYLE_USE = "lifestyle_use"            # product used by a person in a real-life scene


# One line per value: WHAT the panel is, and — where the name is ambiguous —
# what it is NOT. Rendered verbatim into the brains' prompts.
CATEGORY_DEFINITIONS: dict[ShotCategory, str] = {
    ShotCategory.TRANSFORMATION_BODY_HORROR: (
        "a body or object physically transforms / mutates / breaks apart on screen "
        "(horror or sci-fi register). NOT for ordinary emotion, weather or aging."
    ),
    ShotCategory.ACTION_FIGHT: (
        "physical combat, chase, or violent impact — strikes, tackles, collisions, "
        "weapons. NOT for everyday motion (running late, a dog jumping up, cooking, "
        "flying a kite, climbing onto a fridge)."
    ),
    ShotCategory.EMOTIONAL_CLOSE_UP: (
        "a face-level beat carried by micro-expression, gaze and breath; the camera "
        "barely moves."
    ),
    ShotCategory.ESTABLISHING_WIDE: (
        "a wide view that places subject in environment — location, scale, time of day."
    ),
    ShotCategory.DIALOGUE_TWO_SHOT: (
        "two or more characters in conversation, staged so both are readable."
    ),
    ShotCategory.INNER_MONOLOGUE_VO: (
        "a character's own thoughts heard 画外 while we watch them; the mouth does not move."
    ),
    ShotCategory.COMEDIC_BEAT: (
        "a gag with timing — setup, turn, and a held reaction / deadpan; physical or "
        "verbal comedy. Use for anything meant to get a laugh."
    ),
    ShotCategory.QUIET_SLICE_OF_LIFE: (
        "an everyday tender or contemplative moment — a small gesture (watering a "
        "plant, peeling an orange, a dog settling on a mat), held frames, warmth. "
        "Low stakes by design."
    ),
    ShotCategory.EXPLAINER_DEMO: (
        "calm live demonstration of a correct step or procedure (public-service / education)."
    ),
    ShotCategory.INFOGRAPHIC_MOTION: (
        "wordless 2D symbolic / motion-graphic explanation, no live characters."
    ),
    ShotCategory.PRODUCT_HERO: (
        "the product itself as the subject — beauty / material close-up / end-frame."
    ),
    ShotCategory.LIFESTYLE_USE: (
        "a person using the product in a real-life scene; the product stays identifiable."
    ),
}
