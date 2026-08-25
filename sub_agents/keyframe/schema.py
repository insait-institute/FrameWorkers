"""KeyframeAgent — image factory output schema.

Two-phase output:
  Phase 1: per-variant anchor images (character + location)
  Phase 2: per-shot visual pack (the storyboard SHEET image; the prompt that
           rendered it is kept only for debugging). Camera / framing is NOT
           emitted here — that is a VIDEO concern owned by ShotPromptAgent,
           which derives 镜头 / 时间轴 from each panel's moment_description.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ShotVisualPack(BaseModel):
    """Per-shot bundle from KeyframeAgent Phase 2.

    Camera info is NOT carried here. A keyframe is a still IMAGE — its job is to
    describe visual CONTENT. 镜头 (lens / shot-size / movement) is a video concern
    and lives in ShotPromptAgent's [镜头] / [时间轴] sections, derived from each
    panel's moment_description. (The old per-panel cinematography notes were a
    layering violation — the image agent doing the video agent's homework — and
    redundant with moment_description + style_anchor, so they were dropped.)
    """
    storyboard_image_path: str
    storyboard_prompt: str = Field(
        default="",
        description="The exact prompt fed to gpt-image-2 when rendering this shot's storyboard. "
                    "Saved for debugging format-consistency issues across shots.",
    )


class KeyframeOutput(BaseModel):
    style_anchor_path: Optional[str] = Field(
        default=None,
        description="Removed — the standalone style-plate image is no longer rendered "
                    "(redundant with the style_anchor TEXT + in-style anchors; its invented "
                    "content leaked into storyboard i2i). Always None now; kept Optional for "
                    "backward-compat with old keyframes.json."
    )
    character_anchors: dict[str, str] = Field(
        description="{character_variant_id: anchor_image_path}. UNLABELED 2-section "
                    "sheet (LEFT = FACE close-up, RIGHT = FRONT full body) — used for "
                    "BOTH storyboard i2i AND as the video reference (official Seedance "
                    "ID-drift format 大头照+全身照 in one image, not a multi-angle turnaround)."
    )
    location_anchors: dict[str, str] = Field(
        description="{location_variant_id: anchor_image_path}"
    )
    prop_anchors: dict[str, str] = Field(
        default_factory=dict,
        description="{prop_id: anchor_image_path}. Standalone HERO objects / products / logos "
                    "rendered as an OBJECT card (hero 3/4 + front), distinct from the person "
                    "FACE+body character card. Empty for most narrative stories. Downstream "
                    "storyboard i2i pulls them as identity refs the same way as character anchors "
                    "(merged by id), since a prop is referenced via panel.characters_present.",
    )
    shot_visuals: dict[str, ShotVisualPack] = Field(
        description="{shot_id: pack}"
    )
