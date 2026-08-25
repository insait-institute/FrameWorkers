"""KeyframeSheetAgent descriptor — built from a single AgentSpec.

The sheet-model keyframe agent's pluggable manifest. NOT registered in
``agents/__init__.py::AGENT_REGISTRY`` (this is the parallel package that
becomes the canonical ``agents/keyframe`` at cutover); the runtime does not
discover or invoke it yet.
"""

from __future__ import annotations

import json
import os
from typing import Any

from pydantic import BaseModel

from inference.clients import LLMClient
from inference.generation import select_image_service, select_repair_image_service

from ..common_schema import ImageReferenceEntry, ResolvedArtifactEntry
from ..descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import KeyframeSheetAgent
from .evaluator import KeyframeSheetEvaluator
from .labels import (
    INPUT_LABEL_CHARACTER_REFERENCE,
    INPUT_LABEL_LOCATION_REFERENCE,
    INPUT_LABEL_PROP_REFERENCE,
    INPUT_LABEL_STORY,
    INPUT_LABEL_STYLE_REFERENCE,
)
from .materializer import KeyframeSheetMaterializer
from .schema import KeyframeSheetAgentInput


def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    """Loose-in: dump the story payload as raw JSON text; pull reference lists.

    No Python key-access on the upstream story payload — the agent's LLM reads
    the JSON text and re-emits its own plan (CLAUDE.md §7).
    """
    story = ResolvedArtifactEntry.coerce(resolved_artifacts.get(INPUT_LABEL_STORY))
    return KeyframeSheetAgentInput(
        story_json_text=json.dumps(story.payload or {}, ensure_ascii=False, indent=2),
        character_references=ImageReferenceEntry.list_from_resolved(
            resolved_artifacts.get(INPUT_LABEL_CHARACTER_REFERENCE)
        ),
        location_references=ImageReferenceEntry.list_from_resolved(
            resolved_artifacts.get(INPUT_LABEL_LOCATION_REFERENCE)
        ),
        prop_references=ImageReferenceEntry.list_from_resolved(
            resolved_artifacts.get(INPUT_LABEL_PROP_REFERENCE)
        ),
        style_references=ImageReferenceEntry.list_from_resolved(
            resolved_artifacts.get(INPUT_LABEL_STYLE_REFERENCE)
        ),
    )


def _audit_enabled() -> bool:
    return os.getenv("FW_KEYFRAME_SHEET_AUDIT", "0") == "1"


def _build_audit_vlm() -> "LLMClient | None":
    """VLM client for the post-render audit — only when audit is opted-in (so
    the common audit-off path constructs no LLM client). Model from
    FW_KEYFRAME_SHEET_AUDIT_LLM, else the LLMClient default."""
    if not _audit_enabled():
        return None
    model = os.getenv("FW_KEYFRAME_SHEET_AUDIT_LLM", "").strip()
    return LLMClient(model=model) if model else LLMClient()


def materializer_factory(services: dict[str, Any]) -> KeyframeSheetMaterializer:
    return KeyframeSheetMaterializer(
        image_service=services["image_service"],
        vlm_client=services.get("vlm_client"),
        repair_image_service=services.get("repair_image_service"),
    )


def build_captions(agent_id: str, output_dict: dict) -> dict:
    """Per-artifact captions keyed by the SAME sys_ids the materializer emits.

    Two artifact roles, distinguished sharply because they go to different
    downstream stages:
      * per-shot SHEET (``img_{shot_id}_storyboard``, scope ``shot:sh_NNN``) —
        the rendered multi-panel storyboard that IS sent to image-to-video.
      * per-entity anchor CARD (``img_{entity_id}_anchor``, scope ``global``) —
        an INTERNAL identity reference, NOT a video frame; must not reach the
        video stage.
    """
    content = output_dict.get("content", {})
    anchors = content.get("anchors", {}) or {}
    shot_visuals = content.get("shot_visuals", {}) or {}

    shot_count = len(shot_visuals)
    anchor_count = sum(
        len(anchors.get(k, []) or [])
        for k in ("character_anchors", "location_anchors", "prop_anchors")
    )

    caps: dict = {}
    caps[agent_id] = {
        "caption": (
            f"Sheet-model keyframe package: {anchor_count} identity anchor "
            f"card(s) + {shot_count} per-shot storyboard sheet(s). Drives the "
            f"downstream image-to-video stage."
        ),
        "scope": "global",
    }

    for list_key, kind in (
        ("character_anchors", "character"),
        ("location_anchors", "location"),
        ("prop_anchors", "prop"),
    ):
        for a in anchors.get(list_key, []) or []:
            eid = a.get("entity_id", "") if isinstance(a, dict) else ""
            if not eid:
                continue
            caps[f"img_{eid}_anchor"] = {
                "caption": (
                    f"GENERATED internal identity reference card for {kind} "
                    f"{eid} — NOT a video frame; do not send to the video stage."
                ),
                "scope": "global",
            }
            caps[f"img_{eid}_anchor_prompt"] = {
                "caption": (
                    f"[TEXT PROMPT] The exact image-model prompt used to render "
                    f"the {kind} {eid} anchor card. Dev/debug record of what was "
                    f"sent to gpt-image-2; not consumed downstream."
                ),
                "scope": "global",
            }

    for key, pack in shot_visuals.items():
        if not isinstance(pack, dict):
            continue
        shot_id = str(pack.get("shot_id", "") or key).strip()
        if not shot_id:
            continue
        caps[f"img_{shot_id}_storyboard"] = {
            "caption": (
                f"INTERMEDIATE storyboard sheet for shot {shot_id} — the per-shot "
                f"multi-panel layout reference consumed ONLY by the image-to-video "
                f"(Clip) stage to render this shot's motion clip. NOT a final visual "
                f"track and NOT an illustration / slideshow / still-image frame; the "
                f"compositor never burns it into the video."
            ),
            "scope": f"shot:{shot_id}",
        }
        caps[f"img_{shot_id}_storyboard_prompt"] = {
            "caption": (
                f"[TEXT PROMPT] The exact image-model prompt (incl. any "
                f"continuity clause) used to render shot {shot_id}'s storyboard "
                f"sheet. Dev/debug record of what was sent to gpt-image-2."
            ),
            "scope": f"shot:{shot_id}",
        }
    return caps


SPEC = AgentSpec(
    agent_id="KeyframeSheetAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_STORY,
            cardinality="single",
            description=(
                "The full shot-rich story plan for the piece: title, setting, "
                "visual style, characters / locations / props, and a list of "
                "shots each broken into timed storyboard panels (per-panel "
                "moment description, categories, dialogue, characters present). "
                "It is the primary creative document defining what shots exist "
                "and how they should look. Choose at most one such story plan."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_CHARACTER_REFERENCE,
            cardinality="collection",
            optional=True,
            description=(
                "Image artifacts depicting what specific characters in the "
                "story should look like. Each entry's caption identifies the "
                "character. When present, I lock that character's identity "
                "anchor card to the uploaded image (rendered by image-to-image "
                "from it) instead of synthesizing from text; when absent, the "
                "character anchor is generated from text alone."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_LOCATION_REFERENCE,
            cardinality="collection",
            optional=True,
            description=(
                "Image artifacts depicting what specific locations or settings "
                "should look like. Same handling as character references — when "
                "present, the matching location anchor card is locked to the "
                "uploaded image; when absent, it is generated from text."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_PROP_REFERENCE,
            cardinality="collection",
            optional=True,
            description=(
                "Image artifacts depicting what specific hero props or objects "
                "(a product, a logo, a signature object) should look like. Same "
                "handling as character references — when present, the matching "
                "prop anchor card is locked to the uploaded image; when absent, "
                "it is generated from text."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_STYLE_REFERENCE,
            cardinality="collection",
            optional=True,
            description=(
                "Image artifacts conveying overall visual style, mood, palette, "
                "or aesthetic. Unlike entity references these don't depict a "
                "specific character / location / prop — they describe how things "
                "should look in general. When present, I weave them into the "
                "style guidance for anchor and storyboard prompts; when absent, "
                "the style is inferred from the story's style_anchor / setting."
            ),
        ),
    ],
    output_description=(
        "sheet-model keyframe package: per-entity multi-view identity ANCHOR "
        "cards (character FACE+FRONT, location FRONT+BACK+OVERHEAD, prop "
        "HERO+FRONT) + ONE multi-panel STORYBOARD SHEET per shot (re-emitted "
        "panels + an authored storyboard image prompt). The sheets feed the "
        "image-to-video stage; the anchor cards are internal identity refs."
    ),
    purpose_and_trigger=(
        "Render the visual reference images for a cinematic short: an identity "
        "anchor card per character / location / prop, plus one multi-panel "
        "storyboard sheet per shot. Trigger: include after a shot-rich story "
        "plan exists and before video synthesis, whenever the plan produces a "
        "multi-shot film and needs storyboard sheets. Requires an upstream "
        "story plan; reference images are optional."
    ),
    input_preamble=(
        "I plan and render the visual reference images for a cinematic short: "
        "multi-view identity cards for each character / location / prop and one "
        "multi-panel storyboard sheet per planned shot. I work primarily from a "
        "shot-rich story plan.\n\n"
        "For each [label] below, find every artifact in the registry whose "
        "caption describes the same kind of thing. Use the natural-language "
        "caption only — do not match by filename or by any tag. Sources are "
        "irrelevant: an image may have come from a user upload or another "
        "agent's run; both are treated identically once their captions match."
    ),
)


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: KeyframeSheetAgent(llm_client=llm),
    evaluator_factory=KeyframeSheetEvaluator,
    build_input=build_input,
    build_captions=build_captions,
    service_factories={
        "image_service": lambda ctx: select_image_service(),
        # Audit services — None when FW_KEYFRAME_SHEET_AUDIT is off (no LLM /
        # repair backend constructed); repair is pinned to gpt-image-2.
        "vlm_client": lambda ctx: _build_audit_vlm(),
        "repair_image_service": lambda ctx: (
            select_repair_image_service() if _audit_enabled() else None
        ),
    },
    materializer_factory=materializer_factory,
)
