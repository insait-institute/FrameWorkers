"""Consumer-declared input label names for FilmStoryAgent — re-export shim.

The two story-brain input labels (``creative_brief`` + ``reference_analysis``)
are shared by all 7 brains, so their canonical names now live in
``agents/_shot_craft/brain_descriptor.py``. This module re-exports them for any
code that still imports ``agents.narrative.labels``.
"""

from .._shot_craft.brain_descriptor import (
    INPUT_LABEL_CREATIVE_BRIEF,
    INPUT_LABEL_REFERENCE_ANALYSIS,
)

__all__ = ["INPUT_LABEL_CREATIVE_BRIEF", "INPUT_LABEL_REFERENCE_ANALYSIS"]
