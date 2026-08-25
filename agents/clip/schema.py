"""Schema definitions for ClipAgent input / output interfaces.

ClipAgent is the TERMINAL video stage of the new cinematic chain:

    7 story BRAINS -> keyframe_sheet -> shot_prompt -> clip

It is a LIGHT LLM stage. The per-shot VIDEO-GEN TEXT PROMPT is authored
UPSTREAM by the shot_prompt stage and rides the FILE/PATH artifact channel —
ClipAgent's LLM never touches it. The LLM here only plans the *assembly*:
per-shot render ``duration_sec``, scene grouping, and inter-shot transitions.
The materializer then READS each shot's authored prompt from its ``.txt`` file
(paired by scope) and feeds it + the storyboard SHEET bytes to the pluggable
video backend — byte-identical to what shot_prompt authored, no LLM re-copy.

Loose-in (CLAUDE.md §7 / MEMORY:feedback_strict_out_loose_in): the keyframe
payload flows as an opaque JSON TEXT blob the LLM re-parses for the shot list +
intended durations; there is NO Python key-access on it. The storyboard SHEET
images AND the per-shot prompt .txt FILES both flow as typed
``ImageReferenceEntry`` entries (each carrying a direct ``path`` + a ``scope``
like ``shot:sh_001``) so the materializer can pair each to the right shot by
scope. The prompt text is read from the file by the materializer, never by the
agent's LLM.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..common_schema import ImageReferenceEntry


# ---------------------------------------------------------------------------
# Content sub-models
# ---------------------------------------------------------------------------

class TransitionPlan(BaseModel):
    """One inter-shot transition (the cut/dissolve between consecutive shots)."""

    from_shot_id: str = ""
    to_shot_id: str = ""
    transition_type: str = "cut"  # cut | dissolve | fade | soft


class ClipPlan(BaseModel):
    """Per-shot render plan — one entry per upstream shot.

    The LLM's job here is purely assembly: choosing ``duration_sec`` and the
    scene grouping. It does NOT carry the video-gen text prompt — that is
    authored upstream by the shot_prompt stage, rides the FILE/PATH channel as
    a per-shot ``.txt`` artifact, and is read straight off disk by
    ``ClipMaterializer`` (byte-identical, no LLM re-copy / paraphrase risk).
    """

    shot_id: str = ""
    # Per-shot render duration in seconds. Allowed values are BACKEND-AWARE —
    # the ClipEvaluator derives the accepted set from the SELECTED video
    # backend (ARK/Seedance 4-15s vs Kling {5,10}/{5,10,15}); see
    # ``agents/clip/evaluator.py``. NOTE: the materializer currently PINS the
    # effective render duration to ``_CLIP_DURATION_SEC`` (15s, FW_CLIP_DURATION_SEC)
    # regardless of this field — the brain's ShotIntent.duration_s does not yet
    # propagate here, so this LLM value is advisory only. Defaults to 15.
    duration_sec: float = 15.0
    # Which assembled scene this shot belongs to — LLM-assigned grouping of
    # consecutive shots so the assembly plan can cut scenes before the final.
    scene_id: str = ""


class AssemblyPlan(BaseModel):
    """Overall film-assembly plan across all shots.

    ``shot_order`` is the global render/assembly order of shot_ids (must be
    the upstream sequential sh_NNN order). ``transitions`` carries one entry
    per consecutive shot pair. ``scene_order`` lists the scene_ids in cut
    order so the materializer can group + concat before the final mux.
    """

    shot_order: list[str] = Field(default_factory=list)
    scene_order: list[str] = Field(default_factory=list)
    transitions: list[TransitionPlan] = Field(default_factory=list)


class ClipContent(BaseModel):
    # ISO 639-1 code of the asset's primary language (zh/en/ja/...). Lives on
    # content (the output's only block); propagates downstream. Replaces Meta.
    language: str = "en"
    clips: list[ClipPlan] = Field(default_factory=list)
    assembly: AssemblyPlan = Field(default_factory=AssemblyPlan)


# ---------------------------------------------------------------------------
# Top-level I/O
# ---------------------------------------------------------------------------

class ClipPackage(BaseModel):
    """Full clip package — content only (no Meta / metrics)."""

    content: ClipContent = Field(default_factory=ClipContent)


# --- Input types ---

class ClipAgentInput(BaseModel):
    """Input payload for ClipAgent — loose-in JSON-text + typed FILE channels.

    ``keyframes_json_text`` is the **entire** upstream keyframe_sheet output
    serialized as a raw JSON text blob (the shot list + panel structure +
    intended per-shot durations). ClipAgent's LLM reads it to derive the shot
    list and plan durations + transitions. There is NO field-name unpacking in
    ``build_input`` or in the agent — it flows as an opaque string (CLAUDE.md
    §7 loose-in contract).

    ``storyboard_sheets`` and ``shot_prompt_files`` are both lists of typed
    ``ImageReferenceEntry`` entries (each carrying a direct ``path`` + a
    ``scope`` like ``shot:sh_001``), selected by InputResolver via their
    collection labels. The MATERIALIZER — never the LLM — consumes both: it
    pairs each sheet AND each prompt .txt to its shot by matching scope →
    shot_id, READS the authored prompt straight off its file, and feeds the
    prompt + sheet bytes to the video backend. The agent's LLM never sees the
    prompt text or the image bytes, so it cannot paraphrase / drift the
    verbatim video-API prompt.
    """

    keyframes_json_text: str = ""
    storyboard_sheets: list[ImageReferenceEntry] = Field(default_factory=list)
    shot_prompt_files: list[ImageReferenceEntry] = Field(default_factory=list)


class ClipAgentOutput(ClipPackage):
    """Output payload for ClipAgent (alias for ClipPackage)."""

    pass
