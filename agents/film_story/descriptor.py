"""FilmStoryAgent descriptor — assembled via the shared make_brain_descriptor.

FilmStoryAgent is the GENERAL / invent-from-spark story brain. Its build_input /
build_captions / AgentSpec scaffolding lives in the shared
``agents/_shot_craft/brain_descriptor.py`` (reused WITHOUT hand-copying), so this
descriptor collapses to a single ``make_brain_descriptor(...)`` call carrying
only the genre-specific copy. It IS registered in
``agents/__init__.py::AGENT_REGISTRY`` and visible to the planner under
FW_CINE_CHAIN=new (the default).
"""

from __future__ import annotations

from .._shot_craft.brain_descriptor import make_brain_descriptor
from .agent import FilmStoryAgent


DESCRIPTOR = make_brain_descriptor(
    agent_id="NarrativeAgent",
    agent_factory=lambda llm: FilmStoryAgent(llm_client=llm),
    output_description=(
        "shot-rich story plan (title, logline, setting, style_anchor, "
        "dialogue/subtitle language, characters, props, locations, and a "
        "list of 15s shots each with timed storyboard panels: categories, "
        "moment_description, dialogue, characters_present). Drives the "
        "keyframe / storyboard / audio cinematic line."
    ),
    purpose_and_trigger=(
        "First creative step for any task that produces a NEW short cinematic "
        "video from scratch. Trigger: requests to create new film content "
        "(mini-drama, trailer, vertical short, etc.) — user provides a "
        "creative brief and is not asking to transform / edit an existing "
        "source video. A reference video used purely as creative inspiration "
        "(for genre / mood seeding via an upstream video analysis report) is "
        "allowed and does not disqualify this trigger. Emits a rich shot/panel "
        "plan, not a high-level blueprint."
    ),
    brief_desc=(
        "A natural-language brief describing what kind of short cinematic "
        "video to produce. May be a short premise / spark ('a wuxia rooftop "
        "duel at dawn') or a longer detailed outline / draft story text. The "
        "caption describes it as a creative brief / project intent "
        "description. If an enriched brief (one that integrates image "
        "reference descriptions) is available, prefer it over the raw text "
        "brief. Pick the single most recent / most authoritative such brief."
    ),
    input_preamble=(
        "I am the pipeline entry point for cinematic story planning. I take a "
        "natural-language creative brief and grow it into a shot-rich story "
        "plan (timed storyboard panels per shot)."
    ),
)
