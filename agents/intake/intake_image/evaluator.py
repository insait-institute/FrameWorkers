"""Evaluator for IntakeImageAgent (output-internal only)."""

from __future__ import annotations

from ...base_evaluator import BaseEvaluator
from .schema import IntakeImageOutput


class IntakeImageEvaluator(BaseEvaluator[IntakeImageOutput]):

    creative_dimensions: list[tuple[str, str]] = []

    def check_structure(self, output: IntakeImageOutput) -> list[str]:
        errors: list[str] = []
        if not output.content.images:
            errors.append("content.images is empty (no uploads intaken)")
        for i, img in enumerate(output.content.images):
            if not img.image_asset.uri:
                errors.append(f"content.images[{i}].image_asset.uri is empty")
        return errors
