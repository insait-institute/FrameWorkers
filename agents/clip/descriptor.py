"""ClipAgent descriptor — built from a single AgentSpec.

ClipAgent is the TERMINAL video stage of the new cinematic chain:

    7 story BRAINS -> keyframe_sheet -> shot_prompt -> clip

PLUGGABLE backend: ``service_factories["video_service"]`` wires
``select_video_service(default="ark")`` (the single decision point). This chain
DEFAULTS to ARK/Seedance under ``FW_USE_REAL_MEDIA_GEN=1`` (no env needed): its
shot prompts cite refs with the ``[Image N]`` marker that ONLY ArkVideoService
translates (→ ``@图片N``) and it relies on Seedance native foley + 480p, so
fal/Kling is the wrong out-of-box backend here. ``FW_VIDEO_BACKEND`` still
overrides (fal/Kling, WaveSpeed, Hunyuan); ``MockVideoService`` for zero-spend
plumbing.

Loose-in (CLAUDE.md §7): the keyframe payload flows as an opaque JSON text
blob (the shot list + durations); the storyboard SHEET images AND the per-shot
video-gen prompt .txt FILES both flow as typed ``ImageReferenceEntry`` lists
(consumed by the MATERIALIZER, paired by scope). There is NO Python key-access
on the upstream payloads here, and the prompt text never passes through the
agent's LLM — it rides the FILE/PATH channel and is read off disk by the
materializer (byte-identical to what shot_prompt authored).

NOTE: this descriptor is intentionally NOT registered in
``agents/__init__.py::AGENT_REGISTRY`` — the runtime does not discover or
invoke it yet. It is the agents/ FORM port of the verified sub_agents video
CRAFT, parallel to ``agents/video`` and ``agents/keyframe_sheet``.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from inference.generation import select_video_service

from ..common_schema import ImageReferenceEntry, ResolvedArtifactEntry
from ..descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import ClipAgent
from .evaluator import ClipEvaluator
from .labels import (
    INPUT_LABEL_KEYFRAMES,
    INPUT_LABEL_SHOT_PROMPTS,
    INPUT_LABEL_STORYBOARD_SHEETS,
)
from .materializer import ClipMaterializer
from .schema import ClipAgentInput


# ---------------------------------------------------------------------------
# Loose-in build_input — JSON-text pass-through; sheets as typed image refs
# ---------------------------------------------------------------------------

def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    """Loose-in: dump keyframes as raw JSON text; sheets + prompt files as refs.

    No Python key-access on the upstream payload — the agent's LLM reads the
    keyframes JSON text and derives the shot list + intended durations from
    whatever shape it has. The storyboard sheets AND the per-shot prompt .txt
    files are typed references the MATERIALIZER consumes (paired by scope) — the
    prompt text is read off the file by the materializer, never by the LLM.
    """
    keyframes = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_KEYFRAMES)
    )
    return ClipAgentInput(
        keyframes_json_text=json.dumps(
            keyframes.payload or {}, ensure_ascii=False, indent=2
        ),
        storyboard_sheets=ImageReferenceEntry.list_from_resolved(
            resolved_artifacts.get(INPUT_LABEL_STORYBOARD_SHEETS)
        ),
        shot_prompt_files=ImageReferenceEntry.list_from_resolved(
            resolved_artifacts.get(INPUT_LABEL_SHOT_PROMPTS)
        ),
    )


# ---------------------------------------------------------------------------
# build_captions — per-clip (scope shot:sh_NNN) + final-film caption
# ---------------------------------------------------------------------------

def build_captions(agent_id: str, output_dict: dict) -> dict:
    """Captions describe each artifact's ROLE / 载体 (not its content).

    See MEMORY:feedback_caption_role_not_content — the caption signals what
    kind of artifact this is + which shot it belongs to (for InputResolver
    scope-aware recall), NOT the prompt text or moment description.
    """
    content = output_dict.get("content", {}) or {}
    clips = content.get("clips", []) or []
    clip_count = len([c for c in clips if isinstance(c, dict)])

    caps: dict = {}
    # JSON manifest (the agent's own structured output).
    caps[agent_id] = {
        "caption": (
            f"[JSON MANIFEST] Clip-assembly plan: {clip_count} per-shot clip "
            f"plan(s) with duration + transition + scene grouping. Read by a "
            f"downstream audio-mix / compositor step's LLM."
        ),
        "scope": "global",
    }
    # One caption per per-shot clip (scope shot:sh_NNN for scope-aware recall).
    for clip in clips:
        if not isinstance(clip, dict):
            continue
        shot_id = str(clip.get("shot_id", "") or "")
        if not shot_id:
            continue
        caps[f"clip_{shot_id}"] = {
            "caption": (
                f"[BINARY MP4 FILE · mime=video/mp4 · sys_id clip_{shot_id}] "
                f"Rendered video clip bytes for shot {shot_id} — one segment "
                f"of the final film, with baked-in native foley + dialogue "
                f"audio."
            ),
            "scope": f"shot:{shot_id}",
        }
    # Final assembled film.
    caps["clip_final"] = {
        "caption": (
            f"[BINARY MP4 FILE · mime=video/mp4 · sys_id clip_final] Complete "
            f"assembled film bytes ({clip_count} shot(s) concatenated). The "
            f"final visual deliverable — consumed by a downstream audio-mix / "
            f"compositor step's materializer for muxing / subtitle burn-in."
        ),
        "scope": "global",
    }
    return caps


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

def materializer_factory(services: dict[str, Any]) -> ClipMaterializer:
    return ClipMaterializer(video_service=services["video_service"])


# ---------------------------------------------------------------------------
# AgentSpec
# ---------------------------------------------------------------------------

SPEC = AgentSpec(
    agent_id="ClipAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_SHOT_PROMPTS,
            cardinality="collection",
            description=(
                "The per-shot video-generation prompt FILES (one text file per "
                "shot, each captioned as the prompt for shot sh_NNN). Authored "
                "upstream and fed VERBATIM to the video model — I pair each to "
                "its shot and pass it untouched (I never rewrite it). These are "
                "text-prompt files, NOT the story or keyframe JSON. Include one "
                "prompt file per shot."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_STORYBOARD_SHEETS,
            cardinality="collection",
            description=(
                "The rendered multi-panel STORYBOARD SHEET images, one per shot "
                "of the story timeline. Each sheet depicts the planned panels of "
                "ONE specific shot and carries that shot's identity + scene look. "
                "I load every one of these and pass it as the reference image "
                "into the image-to-video model to produce the corresponding "
                "moving clip.\n"
                "IMPORTANT: do NOT include the per-entity identity ANCHOR cards "
                "(a single character / location / prop in isolation) even though "
                "they are also images from the keyframe step — those are "
                "intermediate identity references, not the per-shot sheets the "
                "video model consumes. Include exactly one sheet per shot."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_KEYFRAMES,
            cardinality="single",
            description=(
                "The keyframe-sheet PLANNING DOCUMENT produced by the keyframe "
                "step — a JSON document, NOT an image. For each shot it gives the "
                "panel structure and the intended per-shot duration. I rely on "
                "this to know how many shots there are, the shot structure, and "
                "each clip's intended render duration. It is the JSON keyframe "
                "package — distinct from the rendered storyboard sheet IMAGES "
                "(those are the separate storyboard_sheets input). Choose at most "
                "one."
            ),
        ),
    ],
    output_description=(
        "clip_package (per-shot video clips — each carrying baked-in native "
        "foley + character dialogue in its audio track from the video model — "
        "plus the assembled final film). Does not include music or ambience "
        "layers."
    ),
    purpose_and_trigger=(
        "Render the per-shot storyboard sheets into moving video clips via "
        "image-to-video synthesis (pluggable backend: ARK/Seedance by default, "
        "swappable to fal/Kling / Veo / WaveSpeed / Hunyuan) and assemble them "
        "into the final film. The video model bakes native foley + lip-synced "
        "dialogue directly into each clip's audio at generation time. The "
        "per-shot text prompt is authored upstream by the shot-prompt step and "
        "rides a per-shot prompt FILE — the materializer reads it off disk and "
        "feeds it to the video model verbatim, so this step's LLM only plans "
        "durations / transitions / scene grouping. Trigger: include as the "
        "terminal video stage whenever the plan produces a multi-shot film "
        "from per-shot storyboard sheets + shot prompt files; requires both "
        "upstream."
    ),
    input_preamble=(
        "I am the terminal video stage. I render each shot's storyboard sheet "
        "into a moving clip by feeding the shot's authored prompt FILE + the "
        "sheet image into an image-to-video model, then assemble the clips "
        "into the final film.\n\n"
        "For each [label] below, find every artifact in the registry whose "
        "caption describes the same kind of thing. Use the natural-language "
        "caption only — do not match by filename or by any tag. Pay attention "
        "to the difference between per-shot storyboard SHEETS (which depict the "
        "panels of one specific shot) and per-entity identity ANCHOR cards "
        "(which depict one character / location / prop in isolation). I want "
        "the sheets, never the anchor cards."
    ),
)


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: ClipAgent(llm_client=llm),
    evaluator_factory=ClipEvaluator,
    build_input=build_input,
    build_captions=build_captions,
    service_factories={
        # Cinematic chain defaults to ARK/Seedance (its [Image N] ref syntax is
        # ARK-only + it needs Seedance foley/480p); FW_VIDEO_BACKEND overrides.
        "video_service": lambda ctx: select_video_service(default="ark"),
    },
    materializer_factory=materializer_factory,
)
