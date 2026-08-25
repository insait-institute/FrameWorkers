"""Evaluator for IntakeVideoAgent (output-internal only)."""

from __future__ import annotations

from ...base_evaluator import BaseEvaluator
from .schema import IntakeVideoOutput


class IntakeVideoEvaluator(BaseEvaluator[IntakeVideoOutput]):

    creative_dimensions: list[tuple[str, str]] = []

    def check_structure(self, output: IntakeVideoOutput) -> list[str]:
        errors: list[str] = []
        if not output.content.videos:
            errors.append("content.videos is empty (no uploads intaken)")
        for i, vid in enumerate(output.content.videos):
            if not vid.video_asset.uri:
                errors.append(f"content.videos[{i}].video_asset.uri is empty")
        return errors
