"""Evaluator for CompositorAgent output."""

from __future__ import annotations

import re

from ..base_evaluator import BaseEvaluator
from .schema import CompositorAgentOutput


_RESOLUTION_RE = re.compile(r"^\d{3,5}x\d{3,5}$")


class CompositorEvaluator(BaseEvaluator[CompositorAgentOutput]):

    creative_dimensions: list[tuple[str, str]] = []  # no L2 — tool agent, not creative

    def check_structure(self, output: CompositorAgentOutput) -> list[str]:
        errors: list[str] = []
        plan = output.content.plan

        # Resolution
        if not _RESOLUTION_RE.match(plan.output_resolution):
            errors.append(
                f"output_resolution '{plan.output_resolution}' does not match "
                "WxH format (e.g. 1920x1080)"
            )

        # FPS
        if plan.output_fps < 1 or plan.output_fps > 120:
            errors.append(
                f"output_fps {plan.output_fps} is out of range (1-120)"
            )

        # Color grade bounds
        cg = plan.color_grade
        for field_name in ("brightness", "contrast", "saturation"):
            val = getattr(cg, field_name)
            if val < -1.0 or val > 1.0:
                errors.append(
                    f"color_grade.{field_name} ({val}) out of range [-1.0, 1.0]"
                )

        # Card style — the only plan block the render layer would otherwise
        # silently coerce (an unknown ``position`` falls back to top, a wild
        # font_size gets clamped), which would mask real drift.
        cs = plan.card_style
        if cs.position.strip().lower() not in ("top", "bottom"):
            errors.append(
                f"card_style.position {cs.position!r} is not 'top' or 'bottom'"
            )
        if not 12 <= cs.font_size <= 120:
            errors.append(
                f"card_style.font_size {cs.font_size} is out of range [12, 120]"
            )
        if cs.margin < 0:
            errors.append(f"card_style.margin {cs.margin} is negative")

        # Authored on-screen cues — text present, window well-formed
        for i, cue in enumerate(plan.authored_cues):
            if not cue.text.strip():
                errors.append(f"authored_cues[{i}].text is empty")
            if cue.start_sec < 0:
                errors.append(
                    f"authored_cues[{i}].start_sec ({cue.start_sec}) is negative"
                )
            if cue.end_sec <= cue.start_sec:
                errors.append(
                    f"authored_cues[{i}] window [{cue.start_sec}, {cue.end_sec}] "
                    "is empty or inverted (end_sec must exceed start_sec)"
                )

        return errors
