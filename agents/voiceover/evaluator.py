"""Evaluator for VoiceoverAgent output (cine narrator voice-over plan)."""

from __future__ import annotations

from ..base_evaluator import BaseEvaluator
from .schema import VoiceoverAgentOutput


class VoiceoverEvaluator(BaseEvaluator[VoiceoverAgentOutput]):

    creative_dimensions = [
        ("voice_fit", "Does the narrator voice direction fit the genre / tone / spoken language?"),
        ("narration_quality",
         "Are the VO lines the authored notes VERBATIM — same wording, same "
         "figures, same names, nothing merged, shortened, added or dropped? "
         "This agent voices a script; it does not edit one."),
    ]

    def check_structure(self, output: VoiceoverAgentOutput) -> list[str]:
        errors: list[str] = []
        c = output.content

        if not c.shots:
            errors.append("shots is empty")
        # At least one shot must carry a line — else there is nothing to voice
        # (the agent should have rejected upstream input instead of emitting an
        # all-silent plan).
        if c.shots and not any(s.vo_lines for s in c.shots):
            errors.append("no shot carries any vo_lines (nothing to narrate)")
        if not (c.voice_instructions or "").strip():
            errors.append("voice_instructions is empty (the narrator persona is required)")

        seen: set[str] = set()
        for i, s in enumerate(c.shots):
            if not (s.shot_id or "").strip():
                errors.append(f"shots[{i}] has an empty shot_id")
            elif s.shot_id in seen:
                errors.append(f"shots[{i}] duplicate shot_id '{s.shot_id}'")
            else:
                seen.add(s.shot_id)
        return errors
