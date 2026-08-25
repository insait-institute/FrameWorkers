"""FilmStoryAgent evaluator — re-export shim.

The structural + creative evaluation for the shot-rich story plan was moved to
``agents/_shot_craft/brain_evaluator.py::StoryBrainEvaluator`` because the rules
are IDENTICAL for every story brain (they all emit the same StoryBrainOutput
shape). Sharing the evaluator keeps the invariants from drifting between brains.

This module re-exports ``StoryBrainEvaluator`` under both its canonical name and
the old ``FilmStoryEvaluator`` alias for any code that still imports
``agents.narrative.evaluator``. New code should import
``StoryBrainEvaluator`` from ``agents._shot_craft.brain_evaluator`` directly.
"""

from __future__ import annotations

from .._shot_craft.brain_evaluator import StoryBrainEvaluator

# Backward-compat alias (old narrative-specific name).
FilmStoryEvaluator = StoryBrainEvaluator

__all__ = ["StoryBrainEvaluator", "FilmStoryEvaluator"]
