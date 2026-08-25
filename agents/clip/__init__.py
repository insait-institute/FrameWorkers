"""Clip agent — the TERMINAL video stage (agents/ framework FORM).

The new cinematic chain is:

    7 story BRAINS -> keyframe_sheet -> shot_prompt -> clip

ClipAgent renders each shot's multi-panel STORYBOARD SHEET into a moving video
clip via image-to-video synthesis, then assembles the clips into the final
film. The per-shot VIDEO TEXT PROMPT is AUTHORED UPSTREAM by the shot_prompt
stage and carried forward VERBATIM — this is a LIGHT LLM stage that only plans
per-shot durations, scene grouping, and inter-shot transitions
(MEMORY:project_optimize_keyframe_not_video — the video stage is pass-through;
prompt tuning lives upstream).

PLUGGABLE backend: the descriptor wires ``select_video_service()`` (the single
decision point). Default real backend is ARK/Seedance 2.0 (native foley +
lip-synced dialogue baked into each clip); swappable to fal/Kling, Veo,
WaveSpeed, or self-hosted Hunyuan via ``FW_VIDEO_BACKEND``;
``MockVideoService`` for zero-spend plumbing (the framework default when
``FW_USE_REAL_MEDIA_GEN`` is unset). The ``[Image N]`` → ``@图片N`` ARK ref
translation is INTERNAL to ArkVideoService — this package passes the upstream
prompt untouched.

This is the agents/ FORM port of the verified ``sub_agents`` video-call CRAFT
(``sub_agents/pipeline.py::_call_video_volcano``), parallel to the older
``agents/video`` (screenplay + per-shot stills) and ``agents/keyframe_sheet``.

PARALLEL PACKAGE: it is NOT registered in ``agents/__init__.py::
AGENT_REGISTRY`` — the runtime does not discover or invoke it yet.
"""

from .agent import ClipAgent
from .descriptor import DESCRIPTOR
from .evaluator import ClipEvaluator
from .materializer import ClipMaterializer
from .schema import (
    ClipAgentInput,
    ClipAgentOutput,
    ClipContent,
    ClipPackage,
)

__all__ = [
    "ClipAgent",
    "ClipAgentInput",
    "ClipAgentOutput",
    "ClipContent",
    "ClipPackage",
    "ClipEvaluator",
    "ClipMaterializer",
    "DESCRIPTOR",
]
