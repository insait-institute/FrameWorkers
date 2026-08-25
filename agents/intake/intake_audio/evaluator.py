"""Evaluator for IntakeAudioAgent (output-internal only)."""

from __future__ import annotations

from ...base_evaluator import BaseEvaluator
from .schema import IntakeAudioOutput


class IntakeAudioEvaluator(BaseEvaluator[IntakeAudioOutput]):

    creative_dimensions: list[tuple[str, str]] = []

    def check_structure(self, output: IntakeAudioOutput) -> list[str]:
        errors: list[str] = []
        if not output.content.clips:
            errors.append("content.clips is empty — nothing was intaken")
            return errors
        for i, clip in enumerate(output.content.clips):
            if not clip.audio_asset.uri:
                errors.append(f"clips[{i}].audio_asset.uri is empty")
            if not clip.audio_summary.strip():
                errors.append(
                    f"clips[{i}].audio_summary is empty — a clip nobody "
                    "described cannot be matched to a role downstream"
                )
        return errors
