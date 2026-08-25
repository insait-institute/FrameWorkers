"""Sheet-model KEYFRAME agent (agents/ framework FORM).

Produces, from a shot-rich story BRAIN output (``StoryBrainOutput``, consumed
loose-in as JSON text):

  * per-entity multi-view identity ANCHOR cards — one per unique on-screen
    character (FACE + FRONT), location (FRONT + BACK + OVERHEAD), and hero prop
    (HERO + FRONT), PIL view-label-stamped where the views aren't self-evident;
  * ONE multi-panel STORYBOARD SHEET per shot, rendered hybrid-seed (the first
    shot is the film-wide palette/lighting seed; later shots carry it as a
    single continuity ref) — the sheets feed the downstream image-to-video
    stage; the anchor cards are internal identity references.

This is the agents/ framework FORM around the verified ``sub_agents/keyframe``
CRAFT (multi-view anchors, _SHOT_PLAN_SYSTEM storyboard-sheet planning, grid
geometry, identity-lock / continuity prompting).

PARALLEL PACKAGE: this lives alongside the OLD 3-layer ``agents/keyframe``
(global anchors -> per-scene stability -> one still per shot). It is NOT
registered in ``agents/__init__.py::AGENT_REGISTRY`` — the runtime does not
discover or invoke it yet. At cutover it is renamed to the canonical
``agents/keyframe`` and the old 3-layer package retired.
"""

from .agent import KeyframeSheetAgent
from .descriptor import DESCRIPTOR
from .evaluator import KeyframeSheetEvaluator
from .materializer import KeyframeSheetMaterializer
from .schema import (
    KeyframeSheetAgentInput,
    KeyframeSheetContent,
    KeyframeSheetOutput,
)

__all__ = [
    "KeyframeSheetAgent",
    "KeyframeSheetAgentInput",
    "KeyframeSheetContent",
    "KeyframeSheetOutput",
    "KeyframeSheetEvaluator",
    "KeyframeSheetMaterializer",
    "DESCRIPTOR",
]
