"""FilmStoryAgent schema — re-export shim.

The shot-rich story contract (content sub-models + the StoryBrainInput /
StoryContent / StoryBrainMetrics / StoryBrainOutput envelope) was moved to
``agents/_shot_craft/story_schema.py`` so all 7 story brains share ONE
contract (drift guard: hand-copied field lists drifted — see
``_shot_craft/brain_common.py::BRAIN_FIELD_CHECKLIST``).

This module re-exports those shared symbols for any code that still imports
``agents.narrative.schema``. New code should import from
``agents._shot_craft.story_schema`` directly.

``FilmStoryAgentInput`` / ``NarrativeOutput`` are kept as aliases of the
shared ``StoryBrainInput`` / ``StoryBrainOutput`` for backward compatibility.
"""

from __future__ import annotations

from .._shot_craft.story_schema import (
    Character,
    Location,
    Prop,
    ShotIntent,
    StoryboardPanel,
    StoryBrainInput,
    StoryBrainMetrics,
    StoryBrainOutput,
    StoryContent,
)

# Backward-compat aliases (old narrative-specific names).
FilmStoryAgentInput = StoryBrainInput
NarrativeContent = StoryContent
NarrativeMetrics = StoryBrainMetrics
NarrativeOutput = StoryBrainOutput

__all__ = [
    "Character",
    "Location",
    "Prop",
    "ShotIntent",
    "StoryboardPanel",
    "StoryBrainInput",
    "StoryBrainMetrics",
    "StoryBrainOutput",
    "StoryContent",
    "FilmStoryAgentInput",
    "NarrativeContent",
    "NarrativeMetrics",
    "NarrativeOutput",
]
