"""Evaluator for IllustratedStoryAgent output.

Layer 1 — structural:
  - ID format + continuity (seg_NNN, ln_NNN, both 3-digit zero-padded,
    segments 1-indexed per script, lines globally 1-indexed)
  - Required non-empty fields (language, overall_style, segments,
    per-segment image_prompt + non-empty lines)
  - Metrics consistency

Layer 2 — creative:
  - dramatic: narrator voice, rhythm, hook strength
  - coherence: story flows across segments, image_prompts match their
    narrated lines
"""

from __future__ import annotations

import re

from ..base_evaluator import BaseEvaluator
from .schema import IllustratedStoryAgentOutput


_SEGMENT_ID_RE = re.compile(r"^seg_\d{3}$")
_LINE_ID_RE = re.compile(r"^ln_\d{3}$")


class IllustratedStoryEvaluator(BaseEvaluator[IllustratedStoryAgentOutput]):

    creative_dimensions = [
        ("dramatic", "Is this narrator voice engaging — clear hook, rhythm suited to being read aloud?"),
        ("coherence", "Do the segments flow as a continuous story, and does each image_prompt visually match its narrated lines?"),
    ]

    # ------------------------------------------------------------------
    # Layer 1 — Rule-based structural validation
    # ------------------------------------------------------------------

    def check_structure(self, output: IllustratedStoryAgentOutput) -> list[str]:
        errors: list[str] = []
        c = output.content

        if not c.language.strip():
            errors.append("content.language is empty (expected IETF tag like 'zh-CN')")
        if not c.overall_style.strip():
            errors.append("content.overall_style is empty (cross-segment art-style anchor required)")
        if not c.voice_instructions.strip():
            errors.append(
                "content.voice_instructions is empty (narrator voice casting "
                "required — gender first, then tone/pace/warmth, 40-100 words)"
            )
        if not c.segments:
            errors.append("content.segments is empty")
            return errors

        # appearance_states: structural validity (state boundaries are the
        # machine-checkable half of appearance continuity — the anchor
        # renderer keys on from_segment, so a malformed/dangling boundary
        # silently breaks state selection for every later page).
        seg_ids = [seg.segment_id for seg in c.segments]
        for ch in c.cast:
            prev = ""
            for k, st in enumerate(ch.appearance_states):
                where = f"cast[{ch.character_id}].appearance_states[{k}]"
                if not st.state_id.strip():
                    errors.append(f"{where}.state_id is empty")
                if not st.appearance_prompt.strip():
                    errors.append(f"{where}.appearance_prompt is empty")
                if st.from_segment not in seg_ids:
                    errors.append(
                        f"{where}.from_segment={st.from_segment!r} does not "
                        "match any segment_id"
                    )
                elif prev and st.from_segment <= prev:
                    errors.append(
                        f"{where}.from_segment={st.from_segment} must be "
                        f"strictly after the previous state's ({prev})"
                    )
                if st.from_segment in seg_ids:
                    prev = st.from_segment

        # segment_id format + continuity
        for i, seg in enumerate(c.segments, start=1):
            expected_sid = f"seg_{i:03d}"
            if not _SEGMENT_ID_RE.match(seg.segment_id or ""):
                errors.append(
                    f"segments[{i-1}].segment_id={seg.segment_id!r} must match seg_NNN"
                )
            elif seg.segment_id != expected_sid:
                errors.append(
                    f"segments[{i-1}].segment_id={seg.segment_id} expected {expected_sid} "
                    "(segment_ids must be 1-indexed and sequential)"
                )

            if not seg.image_prompt.strip():
                errors.append(f"segments[{i-1}].image_prompt is empty")
            if not seg.lines:
                errors.append(f"segments[{i-1}].lines is empty")

            # key_point_card is OPTIONAL, but when authored it must be a
            # CARD, not a caption: short, and never a copy of a narration
            # sentence (which already reaches the viewer as audio + burned
            # caption — duplicating it is the double-text defect).
            card = seg.key_point_card.strip()
            if card:
                # The stated contract is "≤8 words, no trailing period, never
                # a restatement of the narration, never inside image_prompt".
                # Each clause gets a check so drift triggers rework instead of
                # shipping (a caption-shaped card is the defect this channel
                # exists to avoid).
                words = card.split()
                if len(words) > 8:
                    errors.append(
                        f"segments[{i-1}].key_point_card has {len(words)} words "
                        "(>8) — a card is a short label, not a sentence"
                    )
                if len(card) > 60:
                    errors.append(
                        f"segments[{i-1}].key_point_card is {len(card)} chars "
                        "(>60) — too long for a card (CJK cards have no spaces "
                        "to count)"
                    )
                if card[-1] in ".。!!??":
                    errors.append(
                        f"segments[{i-1}].key_point_card ends with {card[-1]!r} "
                        "— a card is a label, it carries no sentence punctuation"
                    )
                card_norm = card.rstrip(".。!!??").lower()
                for line in seg.lines:
                    if card_norm and card_norm == line.text.strip().rstrip(
                        ".。!!??"
                    ).lower():
                        errors.append(
                            f"segments[{i-1}].key_point_card duplicates "
                            f"narration line {line.line_id} verbatim — a card "
                            "names the takeaway, it does not restate the "
                            "spoken sentence"
                        )
                        break
                if card_norm and card_norm in seg.image_prompt.strip().lower():
                    errors.append(
                        f"segments[{i-1}].key_point_card text also appears in "
                        "image_prompt — the card is burned in post; words drawn "
                        "inside the illustration come out garbled"
                    )

        # line_id globally sequential
        global_idx = 0
        for s_idx, seg in enumerate(c.segments):
            for l_idx, line in enumerate(seg.lines):
                global_idx += 1
                expected_lid = f"ln_{global_idx:03d}"
                if not _LINE_ID_RE.match(line.line_id or ""):
                    errors.append(
                        f"segments[{s_idx}].lines[{l_idx}].line_id="
                        f"{line.line_id!r} must match ln_NNN"
                    )
                elif line.line_id != expected_lid:
                    errors.append(
                        f"segments[{s_idx}].lines[{l_idx}].line_id="
                        f"{line.line_id} expected {expected_lid} "
                        "(line_ids are globally sequential across all segments, not reset per segment)"
                    )
                if not line.text.strip():
                    errors.append(
                        f"segments[{s_idx}].lines[{l_idx}].text is empty"
                    )
                if line.pause_after_ms < 0:
                    errors.append(
                        f"segments[{s_idx}].lines[{l_idx}].pause_after_ms "
                        f"must be >= 0 (got {line.pause_after_ms})"
                    )

        return errors
