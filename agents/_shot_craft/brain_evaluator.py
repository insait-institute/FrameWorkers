"""Shared evaluator for every story BRAIN's output (shot-rich story plan).

The structural rules are IDENTICAL for every brain (narrative / travelogue /
explainer / adaptation / news / advertisement): they all emit the
same ``StoryBrainOutput`` shape, so the invariants — shot_id sequencing, panel
tiling, subject-id referential integrity, primary_location validity — are the
same. Moved out of ``agents/narrative/evaluator.py`` so the 7 brains share one
evaluator and the rules can't silently drift between them.

Layers 1+2 only (no binary assets to evaluate at this stage).

Layer 1 — structural checks (output-internal only):
  - shot_id format (^sh_\\d{3}$) AND global sequencing (sh_001..sh_NNN, no gaps/restarts)
  - every shot has ≥1 panel
  - every panel has ≥1 category
  - panel time_range within [0, shot.duration_s] and non-decreasing across panels
  - every panel.characters_present id is a known character OR prop id
  - voice-only (on_screen=False) characters never appear in characters_present
  - dialogue, when set, carries a '<character_id>: ' speaker prefix (known char)
  - shot.primary_location is a known location id
  - at least one shot; at least one location

Layer 2 — creative assessment (output-internal only):
  - through_line: clear purposeful through-line appropriate to the register
    (a story's dramatic arc, a news report's factual clarity, an ad's
    hook->value->CTA, a tour's evocative flow) — register-judged, NOT a
    one-size 'is it dramatic' bar
  - coherence: entities / shots internally consistent?

Evaluators do NOT cross-validate against upstream artifacts — each layer
checks only the agent's own output for self-consistency.
"""

from __future__ import annotations

import re

from ..base_evaluator import BaseEvaluator
from .story_schema import StoryBrainOutput

_SHOT_ID_RE = re.compile(r"^sh_\d{3}$")

# Unhurried narration rates, matching the budget stated in every VO brain's
# prompt (``brain_common.VO_SPEAKING_BUDGET``).
_WORDS_PER_SEC = 2.5      # alphabetic languages
_CJK_CHARS_PER_SEC = 4.5  # CJK
# Headroom before it counts as drift: the narration materializer can atempo a
# modest overrun away without it being audible, so only flag real overfill.
_VO_BUDGET_TOLERANCE = 1.25

_VO_LINE_RE = re.compile(r"^\s*VO\s*[:：]\s*(.+)$", re.MULTILINE)
_CJK_RE = re.compile(r"[㐀-鿿぀-ヿ가-힯]")


def _vo_speaking_seconds(notes: str) -> float:
    """Seconds of speech in a shot's ``VO:`` notes, at an unhurried read.

    CJK is counted by character and everything else by whitespace word, so a
    mixed line is measured on both scales rather than mis-scored on one.
    """
    if not notes:
        return 0.0
    total = 0.0
    for line in _VO_LINE_RE.findall(notes):
        cjk = len(_CJK_RE.findall(line))
        words = len([w for w in _CJK_RE.sub(" ", line).split() if w.strip()])
        total += cjk / _CJK_CHARS_PER_SEC + words / _WORDS_PER_SEC
    return total


class StoryBrainEvaluator(BaseEvaluator[StoryBrainOutput]):

    creative_dimensions = [
        ("through_line",
         "A clear, purposeful through-line APPROPRIATE TO ITS REGISTER — a "
         "story's dramatic arc / conflict / stakes, a news report's factual "
         "clarity + complete coverage, an explainer's logical progression, an "
         "ad's hook -> value -> CTA, a travelogue's evocative observational "
         "flow? Judge by the register the content is clearly written in, not by "
         "a one-size 'is it dramatic' bar."),
        ("coherence", "Entities / shots internally consistent?"),
    ]

    # ------------------------------------------------------------------
    # Layer 1 — Rule-based structural validation
    # ------------------------------------------------------------------

    def check_structure(self, output: StoryBrainOutput) -> list[str]:
        errors: list[str] = []
        c = output.content

        char_ids = {ch.id for ch in c.characters}
        prop_ids = {p.id for p in c.props}
        loc_ids = {loc.id for loc in c.locations}
        subject_ids = char_ids | prop_ids
        # Voice-only characters (on_screen=False — narrator / 画外旁白) carry
        # dialogue but are NEVER rendered, so they must not be listed as an
        # in-frame subject. (sub_agents/story discipline, re-absorbed.)
        voice_only_ids = {ch.id for ch in c.characters if not ch.on_screen}

        # --- Required content ---
        if not c.shots:
            errors.append("shots is empty")
        if not c.locations:
            errors.append("locations is empty")

        # --- shot_id format + global sequencing ---
        for i, shot in enumerate(c.shots):
            expected = f"sh_{i + 1:03d}"
            if not _SHOT_ID_RE.match(shot.shot_id):
                errors.append(
                    f"shot[{i}] shot_id '{shot.shot_id}' does not match ^sh_\\d{{3}}$"
                )
            elif shot.shot_id != expected:
                errors.append(
                    f"shot[{i}] shot_id '{shot.shot_id}' is not globally sequential "
                    f"(expected '{expected}'; ids must run sh_001..sh_NNN with no gaps/restarts)"
                )

        # --- per-shot panel / location / time checks ---
        for shot in c.shots:
            if shot.primary_location not in loc_ids:
                errors.append(
                    f"shot {shot.shot_id} primary_location '{shot.primary_location}' "
                    f"is not a known location id"
                )

            if not shot.panels:
                errors.append(f"shot {shot.shot_id} has empty panels")
                continue

            prev_end: float | None = None
            for j, panel in enumerate(shot.panels):
                if not panel.categories:
                    errors.append(
                        f"shot {shot.shot_id} panel[{j}] has empty categories"
                    )

                start, end = panel.time_range
                if start < 0 or end > shot.duration_s:
                    errors.append(
                        f"shot {shot.shot_id} panel[{j}] time_range {list(panel.time_range)} "
                        f"is outside [0, {shot.duration_s}]"
                    )
                if end < start:
                    errors.append(
                        f"shot {shot.shot_id} panel[{j}] time_range {list(panel.time_range)} "
                        f"is reversed (end < start)"
                    )
                if prev_end is not None and start < prev_end:
                    errors.append(
                        f"shot {shot.shot_id} panel[{j}] start {start} decreases below "
                        f"previous panel end {prev_end} (panels must be non-decreasing)"
                    )
                prev_end = end

                for sid in panel.characters_present:
                    if sid not in subject_ids:
                        errors.append(
                            f"shot {shot.shot_id} panel[{j}] characters_present id '{sid}' "
                            f"is not a known character or prop id"
                        )
                    elif sid in voice_only_ids:
                        errors.append(
                            f"shot {shot.shot_id} panel[{j}] characters_present lists "
                            f"voice-only character '{sid}' (on_screen=False) — voice-only "
                            f"narrators carry dialogue but are NEVER rendered, so must not "
                            f"appear as an in-frame subject"
                        )

                # dialogue, when present, MUST carry a '<character_id>: <text>'
                # speaker prefix so downstream lip-sync knows whose mouth moves
                # (sub_agents/story discipline). Accept ASCII or fullwidth colon.
                if panel.dialogue is not None and str(panel.dialogue).strip():
                    m = re.match(r"^\s*([^:：]+?)\s*[:：]\s*\S", str(panel.dialogue))
                    if not m:
                        errors.append(
                            f"shot {shot.shot_id} panel[{j}] dialogue must start with a "
                            f"'<character_id>: ' speaker prefix (got {panel.dialogue!r})"
                        )
                    elif m.group(1).strip() not in char_ids:
                        errors.append(
                            f"shot {shot.shot_id} panel[{j}] dialogue speaker "
                            f"'{m.group(1).strip()}' is not a known character id"
                        )

            # A shot's window is a SPEAKING budget. The narration step voices
            # the VO notes as written, so words that cannot be said inside the
            # shot get rushed, spill into the next shot, or — when a downstream
            # step tries to help — quietly rewritten, which is how a user's
            # verified script loses a figure. Overfill is producer drift and
            # belongs in rework, not in the narrator's lap.
            spoken = _vo_speaking_seconds(shot.notes)
            if spoken > shot.duration_s * _VO_BUDGET_TOLERANCE:
                errors.append(
                    f"shot {shot.shot_id} VO notes need ~{spoken:.0f}s to "
                    f"speak at an unhurried pace but the shot is "
                    f"{shot.duration_s:.0f}s — split the narration across "
                    f"more shots (never compress or drop the material)"
                )

        return errors
