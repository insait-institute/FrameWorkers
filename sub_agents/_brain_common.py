"""Shared fragments for the 6 'brain' sub_agents — story / travelogue / explainer /
adaptation / news_broadcast / advertisement. They all emit ``story.schema.StoryOutput``.

Their genre-specific CRAFT sections and per-field DESCRIPTIONS legitimately differ
(that is the point of having separate brains), so this module does NOT try to share
the whole system prompt. It holds only the fragments that are truly IDENTICAL across
all six, so they can't silently drift — edit here once, all six pick it up.

DRIFT GUARD (the subtitle_language / on_screen drift came from each brain hand-listing
its fields): when you add a field to StoryOutput / Character / Location / Prop, update
``BRAIN_FIELD_CHECKLIST`` and make sure every brain's JSON skeleton covers it.
"""
from __future__ import annotations

from ._categories import ShotCategory

# The valid ShotCategory values, rendered for a prompt's "Valid ShotCategory values"
# block. Identical in all six brains (was hand-copied as a local `_CATEGORY_LIST`).
CATEGORY_LIST = "\n".join(f"  - {c.value}" for c in ShotCategory)

# The trailing instruction every brain's schema block ends with (identical text).
OUTPUT_JSON_ONLY = (
    "Output ONE JSON object exactly matching this schema "
    "(no prose, no code fences, no trailing commas):"
)

# Canonical field set every brain's JSON skeleton must cover — the single place to
# check when the schema changes, so a new field can't be silently dropped by one brain.
BRAIN_FIELD_CHECKLIST = (
    "StoryOutput: title, logline, setting, style_anchor, dialogue_language, "
    "subtitle_language, characters[], props[], locations[], shots[]. "
    "Character: id, role, look_description, voice_description, on_screen, reference_image_index. "
    "Location: id, look_description, reference_image_index. "
    "Prop: id, look_description, reference_image_index. "
    "ShotIntent: shot_id, duration_s, narrative_purpose, primary_location, panels[], notes. "
    "StoryboardPanel: time_range, categories, moment_description, dialogue, characters_present."
)
