"""Evaluator for UpscaleAgent output."""

from __future__ import annotations

from inference.generation.upscale_generators.service import VALID_TARGET_RESOLUTIONS

from ..base_evaluator import BaseEvaluator
from .schema import UpscaleAgentOutput


class UpscaleEvaluator(BaseEvaluator[UpscaleAgentOutput]):

    creative_dimensions: list[tuple[str, str]] = []  # L2 skipped — upscale is mechanical

    def check_structure(self, output: UpscaleAgentOutput) -> list[str]:
        errors: list[str] = []
        spec = output.content.upscale_spec

        target = (spec.target_resolution or "").strip().lower()
        # Mirror of system_prompt's "EXACTLY one of {480p,720p,1080p,2k,4k}"
        # rule. The downstream service falls back to 1080p on an unknown
        # label (graceful degradation), so without this check that silent
        # fallback would mask drift (CLAUDE.md §7 anti-pattern).
        if target not in VALID_TARGET_RESOLUTIONS:
            errors.append(
                f"upscale_spec.target_resolution ({spec.target_resolution!r}) "
                f"must be exactly one of "
                f"{sorted(VALID_TARGET_RESOLUTIONS)} (case-insensitive)"
            )

        return errors
