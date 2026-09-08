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

import math
import os

from .categories import ShotCategory

# The valid ShotCategory values, rendered for a prompt's "Valid ShotCategory values"
# block. Identical in all six brains (was hand-copied as a local `_CATEGORY_LIST`).
CATEGORY_LIST = "\n".join(f"  - {c.value}" for c in ShotCategory)

# The trailing instruction every brain's schema block ends with (identical text).
OUTPUT_JSON_ONLY = (
    "Output ONE JSON object exactly matching this schema "
    "(no prose, no code fences, no trailing commas):"
)

# A shot's window is a SPEAKING budget, not just a picture length. Shared by
# every brain that authors ``VO:`` notes: the downstream narration step voices
# those words as written, so words that cannot be said inside the shot are
# words that get rushed, cut, or spill into the next shot. Overfilling is how a
# user's verified script silently loses a figure (topic 16: 74 words of script
# assigned to one 15s shot came back as a paraphrase with the pressure number
# dropped).
VO_SPEAKING_BUDGET = (
    "SPEAKING BUDGET — a shot's ``VO:`` notes must be SPEAKABLE within that "
    "shot's duration_s at an unhurried read: about 2.5 words per second for "
    "alphabetic languages (~37 words in a 15s shot) or about 4.5 characters "
    "per second for CJK (~65 characters in a 15s shot). Count before you "
    "commit. The narration step speaks these lines AS WRITTEN — it will not "
    "shorten them for you. If the material needs more words than the shots "
    "you have, that means MORE SHOTS, never faster speech; if the user "
    "supplied a script to be used verbatim, split it across shots at natural "
    "sentence boundaries so every shot's share fits its own window, and add "
    "shots until the whole script is placed. Never drop or compress a "
    "supplied fact to make it fit."
)

# When the user hands in the audio, the audio — not the brief's round number —
# is the runtime. Topic 22 asked for "a 30-second ad" AND "lock the length to my
# audio", and the supplied narration ran 34s: planned as 2x15s, the film cut the
# closing line off. The measured length travels on the audio-intake payload as
# ``duration_s``, so the planner can read it instead of hearing the file.
SUPPLIED_AUDIO_RUNTIME = (
    "SUPPLIED AUDIO SETS THE RUNTIME — if the inputs include a user-supplied "
    "SPEECH track (their own narration / recording / podcast, as opposed to a "
    "music bed), the film must be at least as long as that track: read its "
    "measured ``duration_s`` from the audio-intake payload and choose the shot "
    "count so total duration COVERS it (ceil(duration_s / 15), and one extra "
    "shot only if the tail genuinely needs the picture). A round number in the "
    "brief ('a 30-second ad') is the user's estimate of their own audio; when "
    "the two disagree, the audio wins — a film shorter than the supplied "
    "narration simply cuts the end of it off."
)

# Runtime target comes FIRST. The brains used to say "shot count is decided by
# narrative density, not runtime — pick the smallest count", with a table that
# sent every one-line booth brief to 3 shots x 15s = 45s (31 of 32 runs), while
# the same prompt's headline promised "1-2 min". Density now only decides what
# each shot covers; the count is ceil(target / clip). Both knobs are the ones the
# render stage already honours (FW_CLIP_DURATION_SEC pins the clip length).
def _target_runtime_rule() -> str:
    target = float(os.getenv("FW_STORY_TARGET_RUNTIME_SEC", "60") or 60)
    clip = float(os.getenv("FW_CLIP_DURATION_SEC", "15") or 15)
    n = max(1, math.ceil(target / clip - 1e-9))
    return (
        f"RUNTIME TARGET FIRST — the finished film should run about {target:g}s, so plan "
        f"EXACTLY {n} shots of {clip:g}s ({n} x {clip:g}s = {n * clip:g}s). The count is "
        f"fixed by the runtime; content density only decides WHAT each shot covers. Only two "
        f"things change the count: a runtime the brief itself states (e.g. 'a 20-second ad' "
        f"-> ceil(20/{clip:g}) shots), or user-supplied speech audio (the rule that follows)."
    )


TARGET_RUNTIME_RULE = _target_runtime_rule()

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
