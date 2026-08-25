"""ShotPromptAgent schema — input / output contracts (agents/ framework form).

This is the agents/ FORM around the verified ``sub_agents/shot_prompt`` CRAFT
(the per-shot Seedance 9-section Chinese video-gen prompt). It sits MID-chain:

    story BRAIN  ->  keyframe_sheet  ->  shot_prompt  ->  clip

INPUT (``ShotPromptAgentInput``): loose-in JSON text for the upstream story
plan + the keyframe-sheet package (per CLAUDE.md §7 — no Python key-access on
upstream payloads; the agent's LLM re-reads the shapes). Plus the typed list of
per-shot storyboard SHEET image references (the only images the video model is
fed downstream).

OUTPUT (``ShotPromptOutput``): content-only, where ``content`` is a
LIST of per-shot items. ONE agents/ execution emits ALL shots (the agent loops
shots internally with ``asyncio.gather`` — the same fan-out the sub_agents
pipeline did at the orchestration level, folded inside one agent execution so
the chain stays story -> keyframe_sheet -> shot_prompt -> clip).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..common_schema import ImageReferenceEntry


# ---------------------------------------------------------------------------
# Input — loose-in JSON text + typed storyboard-sheet refs
# ---------------------------------------------------------------------------

class ShotPromptAgentInput(BaseModel):
    """Input payload for ShotPromptAgent.

    ``story_json_text`` / ``keyframes_json_text`` are the ENTIRE upstream
    payloads serialized as raw JSON text blobs (StoryBrainOutput /
    KeyframeSheetOutput shapes, but the agent assumes nothing about field
    names). The agent's LLM reads these directly and extracts the shots,
    per-panel categories / dialogue / characters, the style anchor, and the
    cast — there is NO field-name unpacking in ``build_input`` or in the agent
    (loose-in, CLAUDE.md §7).

    ``storyboard_sheets`` are the per-shot storyboard SHEET image references
    selected via the ``storyboard_sheets`` label. Each entry's ``scope`` is
    ``shot:sh_NNN`` (the keyframe-sheet stage's sys_id ``img_{shot_id}_storyboard``);
    the agent binds the right sheet to each shot by that scope so the per-shot
    prompt's ``[Image 1]`` resolves to that shot's sheet.
    """

    story_json_text: str = ""
    keyframes_json_text: str = ""
    storyboard_sheets: list[ImageReferenceEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Output — content (per-shot LIST)
# ---------------------------------------------------------------------------

class ShotPromptItem(BaseModel):
    """One shot's assembled video-generation prompt + its image set.

    ``text_prompt`` is the full Seedance prompt with the 9 Chinese sections
    ([设定] [风格] [参考图] [镜头] [物理] [时间轴] [对白] [音效] [约束]) in order,
    plus the deterministic no-text + audio negatives appended by the agent's
    Python post-processing. ``video_image_refs`` are the image paths the video
    model receives (the storyboard sheet for this shot); ``[Image N]`` tags in
    ``text_prompt`` are 1-based indices into this list.
    """

    shot_id: str = ""
    text_prompt: str = Field("", json_schema_extra={"creative": True})
    video_image_refs: list[str] = Field(
        default_factory=list,
        min_length=1,
        description="Image paths the video model receives — the storyboard "
                    "sheet for this shot. [Image 1]..[Image N] in text_prompt "
                    "are 1-based indices into this list.",
    )


class ShotPromptOutput(BaseModel):
    """Full shot-prompt package — content-only per-shot LIST.

    ``content`` is a LIST (one item per shot) because one agents/ execution
    crafts EVERY shot's video-gen prompt in a single run (the agent fans out
    over shots internally with ``asyncio.gather``).
    """

    content: list[ShotPromptItem] = Field(default_factory=list)
