"""ShotPromptAgent descriptor — built from a single AgentSpec.

The per-shot Seedance video-gen prompt crafter's pluggable manifest. Registered
in ``agents/__init__.py::AGENT_REGISTRY`` and part of the cinematic chain — story
BRAIN -> keyframe_sheet -> shot_prompt -> clip — visible to the planner under
FW_CINE_CHAIN=new (the default).

LLM + text assembly, plus a lightweight materializer that writes each shot's
authored ``text_prompt`` to a per-shot ``.txt`` FILE so the prompt rides the
FILE/PATH artifact channel into the clip stage (recalled by caption, read from
disk by ClipMaterializer) — NOT re-emitted by the downstream ClipAgent LLM. NO
image / video service. The clip stage downstream consumes each shot's prompt
.txt file (paired by scope to its storyboard sheet).
"""

from __future__ import annotations

import json

from pydantic import BaseModel

from ..common_schema import ImageReferenceEntry, ResolvedArtifactEntry
from ..descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import ShotPromptAgent
from .evaluator import ShotPromptEvaluator
from .labels import (
    INPUT_LABEL_KEYFRAMES,
    INPUT_LABEL_STORY,
    INPUT_LABEL_STORYBOARD_SHEETS,
)
from .materializer import ShotPromptMaterializer
from .schema import ShotPromptAgentInput


def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    """Loose-in: dump the story + keyframes payloads as raw JSON text; pull the
    per-shot storyboard sheet refs.

    No Python key-access on the upstream payloads — the agent's LLM re-reads the
    JSON and re-emits its own per-shot plan (CLAUDE.md §7).
    """
    story = ResolvedArtifactEntry.coerce(resolved_artifacts.get(INPUT_LABEL_STORY))
    keyframes = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_KEYFRAMES)
    )
    return ShotPromptAgentInput(
        story_json_text=json.dumps(story.payload or {}, ensure_ascii=False, indent=2),
        keyframes_json_text=json.dumps(
            keyframes.payload or {}, ensure_ascii=False, indent=2
        ),
        storyboard_sheets=ImageReferenceEntry.list_from_resolved(
            resolved_artifacts.get(INPUT_LABEL_STORYBOARD_SHEETS)
        ),
    )


def build_captions(agent_id: str, output_dict: dict) -> dict:
    """Per-shot prompt captions, scoped ``shot:sh_NNN`` so each authored prompt
    binds to its shot for downstream resolution.

    The top-level ``agent_id`` caption is a neutral role signal; the per-shot
    captions describe the role/载体 (the video-gen prompt for shot N), not the
    prompt content (caption = role, see MEMORY:feedback_caption_role_not_content).
    """
    content = output_dict.get("content", []) or []
    shot_count = len(content)

    caps: dict = {
        agent_id: {
            "caption": (
                f"Per-shot video-generation prompt package: {shot_count} "
                f"Seedance prompt(s) (9-section), one per shot — pairs with the "
                f"storyboard sheet to drive the image-to-video clip stage."
            ),
            "scope": "global",
        },
    }
    for item in content:
        if not isinstance(item, dict):
            continue
        shot_id = str(item.get("shot_id", "") or "").strip()
        if not shot_id:
            continue
        caps[f"shot_prompt_{shot_id}"] = {
            "caption": (
                f"video-generation text prompt for shot {shot_id} — paired with "
                f"the shot's storyboard sheet, consumed by the image-to-video "
                f"clip stage."
            ),
            "scope": f"shot:{shot_id}",
        }
    return caps


SPEC = AgentSpec(
    agent_id="ShotPromptAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_STORY,
            cardinality="single",
            description=(
                "The full shot-rich story plan for the piece: setting, visual "
                "style, characters / locations, and a list of shots each broken "
                "into timed storyboard panels (per-panel moment description, "
                "categories, dialogue, characters present). I read it to learn "
                "each shot's beats, dialogue, cast, and the film-wide style. "
                "Choose at most one such story plan."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_KEYFRAMES,
            cardinality="single",
            description=(
                "The keyframe / storyboard plan: per-entity identity anchor "
                "cards and the per-shot storyboard-sheet plans (re-emitted "
                "panels + the authored storyboard prompt). I read it to confirm "
                "the shot ids and per-shot panel structure that the storyboard "
                "sheets were rendered from. Choose at most one such keyframe plan."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_STORYBOARD_SHEETS,
            cardinality="collection",
            description=(
                "The rendered per-shot storyboard SHEET images (one multi-panel "
                "sheet per shot). Each entry's caption identifies which shot it "
                "is the sheet for. These are the only images the downstream "
                "video model is fed; I pair each shot's prompt with its sheet so "
                "the prompt's [Image 1] resolves to that shot's storyboard."
            ),
        ),
    ],
    output_description=(
        "per-shot video-generation prompt package: a list of one item per shot, "
        "each carrying the full 9-section Chinese Seedance text prompt "
        "([设定][风格][参考图][镜头][物理][时间轴][对白][音效][约束], with the "
        "deterministic no-text + audio negatives appended) plus the ordered "
        "storyboard-sheet image refs ([Image N]). The clip stage pairs each "
        "text_prompt with its video_image_refs to synthesize the shot's clip."
    ),
    purpose_and_trigger=(
        "Author the per-shot video-generation prompts for a cinematic short. "
        "Trigger: include after a shot-rich story plan AND the keyframe / "
        "storyboard sheets exist, and before video (clip) synthesis, whenever "
        "the piece is a multi-shot film that needs image-to-video clips. "
        "Requires the upstream story plan, keyframe plan, and rendered "
        "storyboard sheets."
    ),
    input_preamble=(
        "I author the per-shot video-generation prompts for a cinematic short: "
        "one Seedance text prompt per shot, paired with that shot's storyboard "
        "sheet, ready for the image-to-video clip stage. I work from a shot-rich "
        "story plan, the keyframe / storyboard plan, and the rendered per-shot "
        "storyboard sheets.\n\n"
        "For each [label] below, find every artifact in the registry whose "
        "caption describes the same kind of thing. Use the natural-language "
        "caption only — do not match by filename or by any tag."
    ),
)


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

def materializer_factory(services: dict) -> ShotPromptMaterializer:
    """Pure text → .txt-bytes materializer; needs no media service."""
    return ShotPromptMaterializer()


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: ShotPromptAgent(llm_client=llm),
    evaluator_factory=ShotPromptEvaluator,
    build_input=build_input,
    build_captions=build_captions,
    materializer_factory=materializer_factory,
)
