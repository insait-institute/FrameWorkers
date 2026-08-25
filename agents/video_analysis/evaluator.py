"""Evaluator for VideoAnalysisAgent output."""

from __future__ import annotations

import re

from ..base_evaluator import BaseEvaluator
from .schema import VideoAnalysisAgentOutput


class VideoAnalysisEvaluator(BaseEvaluator[VideoAnalysisAgentOutput]):

    creative_dimensions: list[tuple[str, str]] = []  # L2 skipped — structural checks are sufficient

    def check_structure(self, output: VideoAnalysisAgentOutput) -> list[str]:
        """Per-video structural validation.

        Batch shape (2026-07-27): each routed video yields its own entry with
        scenes whose timestamps are local to that file, so every check below
        runs per entry and reports the offending video index.
        """
        errors: list[str] = []
        if not output.content.videos:
            errors.append("content.videos is empty — nothing was analysed")
            return errors

        for v_idx, entry in enumerate(output.content.videos):
            where = f"videos[{v_idx}]"
            if not entry.source_video:
                errors.append(f"{where}.source_video is empty")

            if not entry.usable:
                if not entry.unusable_reason.strip():
                    errors.append(
                        f"{where} is marked unusable without a reason — the "
                        "selection step needs to know why it was dropped"
                    )
                continue

            s = entry.video_summary
            if not s.title:
                errors.append(f"{where}.video_summary.title is empty")
            if not s.summary:
                errors.append(f"{where}.video_summary.summary is empty")
            if not s.genre:
                errors.append(f"{where}.video_summary.genre is empty")

            if not entry.scenes:
                errors.append(
                    f"{where}.scenes is empty — must have at least one scene"
                )
                continue

            prev_end = -1.0
            prev_id_num = 0
            for i, scene in enumerate(entry.scenes):
                prefix = f"{where}.scenes[{i}]"
                if not scene.scene_id:
                    errors.append(f"{prefix}.scene_id is empty")
                else:
                    m = re.match(r"^scene_(\d{3})$", scene.scene_id)
                    if not m:
                        errors.append(
                            f"{prefix}.scene_id '{scene.scene_id}' does not "
                            "match scene_NNN format"
                        )
                    elif int(m.group(1)) <= prev_id_num:
                        errors.append(
                            f"{prefix}.scene_id '{scene.scene_id}' not "
                            "strictly increasing"
                        )
                    else:
                        prev_id_num = int(m.group(1))
                if scene.end_time <= scene.start_time:
                    errors.append(
                        f"{prefix} window [{scene.start_time}, {scene.end_time}] "
                        "is empty or inverted"
                    )
                if scene.start_time < prev_end - 0.001:
                    errors.append(
                        f"{prefix}.start_time {scene.start_time} overlaps the "
                        f"previous scene's end {prev_end}"
                    )
                if not scene.description:
                    errors.append(f"{prefix}.description is empty")
                prev_end = max(prev_end, scene.end_time)

        return errors
