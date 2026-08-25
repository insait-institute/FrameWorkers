"""TravelogueAgent descriptor — assembled via the shared make_brain_descriptor.

TravelogueAgent is the OBSERVATIONAL (tour / vignette) story brain. Its
build_input / build_captions / AgentSpec scaffolding + the StoryBrainEvaluator
live in the shared ``agents/_shot_craft/brain_descriptor.py`` and are REUSED here
(not re-declared), so this descriptor collapses to a single
``make_brain_descriptor(...)`` call carrying only the genre-specific routing
copy. It IS registered in ``agents/__init__.py::AGENT_REGISTRY`` and visible to
the planner under FW_CINE_CHAIN=new (the default).
"""

from __future__ import annotations

from .._shot_craft.brain_descriptor import make_brain_descriptor
from .agent import TravelogueAgent


DESCRIPTOR = make_brain_descriptor(
    agent_id="TravelogueAgent",
    agent_factory=lambda llm: TravelogueAgent(llm_client=llm),
    output_description=(
        "shot-rich OBSERVATIONAL tour plan (title, logline, setting, "
        "style_anchor, dialogue/subtitle language, characters — typically "
        "empty or one texture subject, props, locations, and a list of 15s "
        "shots each with timed storyboard panels: categories, observational "
        "moment_description carrying camera motion + materials + light + "
        "multi-sensory channels, dialogue, characters_present). Drives the "
        "keyframe / storyboard / audio cinematic line; the content is a "
        "vignette/facet tour, not a dramatic arc."
    ),
    purpose_and_trigger=(
        "First creative step for a NEW short cinematic video that is "
        "OBSERVATIONAL rather than narrative — a tour / vignette / atmospheric "
        "piece with NO story arc, NO character drama, NO conflict: the CAMERA "
        "is the protagonist. Trigger: requests to create new film content "
        "whose subject is a place / environment / process / object / "
        "atmosphere / concept shown for its own sake (e.g. an FPV drone "
        "flythrough of a city, a time-lapse of a skyline dawn-to-dusk, a "
        "craft-process showcase, a wildlife / landscape doc), where the user "
        "provides a subject brief and is NOT asking for a plotted story and "
        "NOT asking to transform / edit an existing source video. Tell-tale "
        "cues: 'flythrough / flyover / tour / showcase / time-lapse / "
        "atmospheric / environment only / no characters / no story / just the "
        "scenery'. A reference video used purely as inspiration (genre / mood "
        "seeding via an upstream video analysis report) is allowed. The subject "
        "is shown for its own sake; there is no plotted story, character drama, "
        "or conflict."
    ),
    brief_desc=(
        "A natural-language brief describing the SUBJECT of an observational "
        "tour to produce — a place / environment / process / object / "
        "atmosphere / concept (e.g. 'a neon harbour city at dusk, FPV "
        "flythrough, environment only'). May be a short premise / spark or a "
        "longer detailed description of the subject and the desired facets / "
        "time-of-day / cinematic tradition. The caption describes it as a "
        "creative brief / project intent description. If an enriched brief "
        "(one that integrates image reference descriptions) is available, "
        "prefer it over the raw text brief. Pick the single most recent / "
        "most authoritative such brief."
    ),
    input_preamble=(
        "I am the pipeline entry point for cinematic OBSERVATIONAL (tour / "
        "vignette / atmospheric) planning. I take a natural-language subject "
        "brief and grow it into a shot-rich tour plan (timed storyboard panels "
        "per shot) where the camera is the protagonist — no story arc."
    ),
)
