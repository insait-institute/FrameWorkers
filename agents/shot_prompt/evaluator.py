"""Evaluator for ShotPromptAgent output (per-shot Seedance video-gen prompts).

Output-internal structural checks only (no cross-validation against upstream
artifacts — loose-in, per CLAUDE.md §7). Replicates the deterministic invariants
the sub_agents shot-prompt CRAFT guarantees, now enforced on the agent's OWN
output instead of via a pure-offline test:

  - content is non-empty (at least one per-shot prompt)
  - every shot's shot_id is non-empty
  - every shot's text_prompt contains the 9 Chinese section headers
    [设定] [风格] [参考图] [镜头] [物理] [时间轴] [对白] [音效] [约束] IN ORDER
  - every shot's video_image_refs has length >= 1
  - the deterministic no-text negative (保持无字幕...) is present in every prompt

Drift surfaces here as a rework error (rather than a silent Python patch-up).
"""

from __future__ import annotations

from ..base_evaluator import BaseEvaluator
from .agent import _NEG_NO_TEXT, _NEG_NO_TEXT_BRAND_MARK
from .schema import ShotPromptOutput

# The 9 sections in their required order.
_SECTION_HEADERS = (
    "[设定]", "[风格]", "[参考图]", "[镜头]", "[物理]",
    "[时间轴]", "[对白]", "[音效]", "[约束]",
)


class ShotPromptEvaluator(BaseEvaluator[ShotPromptOutput]):

    creative_dimensions = [
        (
            "motion_concreteness",
            "Do the [镜头] / [时间轴] sections describe concrete, verb-driven "
            "motion and state-change per shot (a chosen camera move-type, "
            "specific body actions and expression shifts) rather than static "
            "appearance re-description or vague 'intense action' filler?",
        ),
        (
            "division_of_labor",
            "Does each prompt respect the division of labor — the body carries "
            "movement / performance / sound while static appearance (costume, "
            "scene, composition, lighting) is deferred to the reference image — "
            "without re-painting the environment in text?",
        ),
    ]

    def check_structure(self, output: ShotPromptOutput) -> list[str]:
        errors: list[str] = []

        if not output.content:
            errors.append("content is empty (no per-shot prompts emitted)")
            return errors

        for i, item in enumerate(output.content):
            sid = (item.shot_id or "").strip()
            label = sid or f"index {i}"

            if not sid:
                errors.append(f"shot[{i}] has empty shot_id")

            text = item.text_prompt or ""

            # 9 section headers present AND in order.
            pos = -1
            for header in _SECTION_HEADERS:
                idx = text.find(header, pos + 1)
                if idx == -1:
                    errors.append(
                        f"shot {label} text_prompt is missing section header "
                        f"{header} (or it is out of order)"
                    )
                    # stop checking order for this shot once a header is missing
                    break
                pos = idx

            # video_image_refs length >= 1.
            if len(item.video_image_refs) < 1:
                errors.append(
                    f"shot {label} video_image_refs is empty (need >= 1)"
                )

            # no-text negative present — either the blanket variant or the
            # brand-mark-exempt variant (shots whose content intentionally
            # features a brand logo; see _NEG_NO_TEXT_BRAND_MARK).
            if _NEG_NO_TEXT not in text and _NEG_NO_TEXT_BRAND_MARK not in text:
                errors.append(
                    f"shot {label} text_prompt is missing the deterministic "
                    f"no-text negative (保持无字幕 …)"
                )

        return errors

    def extract_creative_fields(self, content):  # type: ignore[override]
        """``content`` is a LIST of ShotPromptItem, not a single BaseModel — the
        base helper walks ``model_fields`` so it cannot recurse a bare list.
        Surface each shot's creative ``text_prompt`` for the L2 LLM."""
        return {
            "shots": [
                {"shot_id": it.shot_id, "text_prompt": it.text_prompt}
                for it in content
            ]
        }
