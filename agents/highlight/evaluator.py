"""Evaluator for HighlightAgent output."""

from __future__ import annotations

import re

from ..base_evaluator import BaseEvaluator
from .schema import HighlightAgentOutput


class HighlightEvaluator(BaseEvaluator[HighlightAgentOutput]):

    creative_dimensions: list[tuple[str, str]] = []  # L2 skipped — structural checks are sufficient

    def check_structure(self, output: HighlightAgentOutput) -> list[str]:
        errors: list[str] = []
        c = output.content

        if not c.criteria:
            errors.append("criteria is empty — must state the selection criteria")

        if not c.clips:
            errors.append("clips list is empty — must select at least one highlight")
            return errors

        # Ordering is validated PER SOURCE: a footage pack's clips come from
        # different files, so clip 2 starting before clip 1 ended is only an
        # overlap when they share a source. Reel order is chosen for rhythm,
        # not by file order (see the agent's pack rules).
        # Overlap is checked PER SOURCE and as genuine interval overlap, not
        # as monotonic order: a footage pack's clips come from different
        # files, and the reel is ordered for RHYTHM (see the agent's pack
        # rules), so a later clip may legitimately start earlier in its own
        # file than a clip placed before it.
        intervals_by_source: dict[str, list[tuple[float, float, str]]] = {}
        prev_id_num = 0
        named = [c for c in c.clips if c.source_video.strip()]
        if named and len(named) != len(c.clips):
            errors.append(
                f"{len(c.clips) - len(named)} of {len(c.clips)} clips lack "
                "source_video while others have it — with more than one "
                "source routed in, a window without its file is unusable"
            )
        for i, clip in enumerate(c.clips):
            prefix = f"clips[{i}]"

            if not clip.clip_id:
                errors.append(f"{prefix}.clip_id is empty")
            else:
                m = re.match(r"^clip_(\d{3})$", clip.clip_id)
                if not m:
                    errors.append(
                        f"{prefix}.clip_id '{clip.clip_id}' does not match "
                        "clip_NNN format"
                    )
                else:
                    cur_num = int(m.group(1))
                    if cur_num <= prev_id_num:
                        errors.append(
                            f"{prefix}.clip_id '{clip.clip_id}' not strictly "
                            "increasing"
                        )
                    prev_id_num = cur_num

            if clip.end_time <= clip.start_time:
                errors.append(
                    f"{prefix}.end_time ({clip.end_time}) must be > "
                    f"start_time ({clip.start_time})"
                )

            duration = clip.end_time - clip.start_time
            if duration < 2.0:
                errors.append(
                    f"{prefix} duration ({duration:.1f}s) is too short — "
                    "minimum 2 seconds (matches the system_prompt's "
                    "'at least 2 seconds' rule)"
                )

            intervals_by_source.setdefault(
                clip.source_video.strip(), []
            ).append((clip.start_time, clip.end_time, prefix))

            if not clip.reason:
                errors.append(f"{prefix}.reason is empty")

        # Captions are all-or-none: text that appears over half a reel and
        # then stops reads as a bug, not as an edit.
        captioned = [c for c in c.clips if c.caption.strip()]
        if captioned and len(captioned) != len(c.clips):
            errors.append(
                f"only {len(captioned)} of {len(c.clips)} clips carry a "
                "caption — either every clip gets on-screen text or none do"
            )

        # A requested runtime is part of the job, not a suggestion: "cut me a
        # highlight reel of about 60 seconds" answered with 32s is half a
        # deliverable. Only checked when the agent read a target off the brief.
        if c.target_duration_s > 0:
            total = sum(
                max(0.0, clip.end_time - clip.start_time) for clip in c.clips
            )
            if not (c.target_duration_s * 0.85 <= total <= c.target_duration_s * 1.15):
                errors.append(
                    f"selected clips total {total:.1f}s but the brief asked "
                    f"for ~{c.target_duration_s:.0f}s — select more (or "
                    f"fewer) moments so the reel lands within 15% of it"
                )

        for src, spans in intervals_by_source.items():
            ordered = sorted(spans, key=lambda t: t[0])
            for (s0, e0, p0), (s1, _e1, p1) in zip(ordered, ordered[1:]):
                if s1 < e0 - 0.01:
                    where = f" in {src}" if src else ""
                    errors.append(
                        f"{p1} window starting {s1} overlaps {p0} "
                        f"({s0}-{e0}){where} — the same footage would play twice"
                    )

        return errors
