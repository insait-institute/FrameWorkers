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

from .. import output_language as _OUT_LANG
from ..output_language import primary_subtag as _primary_subtag

import re

from ..base_evaluator import BaseEvaluator
from .story_schema import NARRATOR_SPEAKER_IDS, StoryBrainOutput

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


# A line may start in its panel and finish a breath into the next one inside
# the same continuous generation, so a panel gets this much absolute slack on
# top of the ratio tolerance; the whole shot gets none (it is a hard window).
_DIALOGUE_PANEL_GRACE_S = 1.0

_SPEAKER_PREFIX_RE = re.compile(r"^\s*([^:：]+?)\s*[:：]\s*")
# Real word tokens only. Splitting on whitespace after removing CJK left the
# full-width punctuation behind (，。！？、「」 sit outside the CJK ideograph /
# kana / hangul ranges), and every mark was then billed as a 0.4s English word:
# "lin: 一、二、三，好了，走吧！" scored 3.6s for ~1.6s of speech and failed a 2s
# panel on punctuation count alone.
_WORD_RE = re.compile(r"[^\W_]+")


def _speaking_seconds(text: str) -> float:
    """Seconds needed to say ``text`` at an unhurried pace.

    CJK is counted by character and everything else by whole word, so a mixed
    line is measured on both scales rather than mis-scored on one. Punctuation
    is silent and counts as neither.
    """
    if not text:
        return 0.0
    cjk = len(_CJK_RE.findall(text))
    words = len(_WORD_RE.findall(_CJK_RE.sub(" ", text)))
    return cjk / _CJK_CHARS_PER_SEC + words / _WORDS_PER_SEC


def _dialogue_speaker(dialogue: str | None) -> str:
    """The lower-cased speaker id of a ``'<id>: <text>'`` line ('' if unparsed)."""
    m = _SPEAKER_PREFIX_RE.match(str(dialogue or ""))
    return m.group(1).strip().lower() if m else ""


def _vo_speaking_seconds(notes: str) -> float:
    """Seconds of speech in a shot's ``VO:`` notes, at an unhurried read."""
    if not notes:
        return 0.0
    return sum(_speaking_seconds(line) for line in _VO_LINE_RE.findall(notes))


def _dialogue_speaking_seconds(dialogue: str | None) -> float:
    """Seconds of speech in a panel's ``dialogue`` ('<id>: <text>' — the id is
    not spoken, so it is stripped before counting)."""
    if not dialogue or not str(dialogue).strip():
        return 0.0
    return _speaking_seconds(_SPEAKER_PREFIX_RE.sub("", str(dialogue), count=1))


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
        # Semantic on purpose. This started as a keyword blocklist in
        # check_structure and was a mistake twice over (2026-09-11): it could
        # not be exhaustive ("面庞油亮" walked straight through) and it punished
        # the right answer — a brain that had understood the rule wrote
        # "non-photorealistic" / "no pore detail", the substring test called
        # those violations, and FilmStoryAgent burned all three attempts and
        # forced a replan on run 710a40a1. Negation, paraphrase and two
        # languages are what a judge is for; a word list will lose to all
        # three. The load-bearing fix is upstream anyway — the brains' field
        # specs no longer ask for face detail at all.
        ("render_safety",
         "Do style_anchor and every character's look_description keep human "
         "skin and faces LOW detail? Asking for pores, wrinkles, laugh lines, "
         "weathered or leathery skin, skin subsurface scattering, or "
         "photographic portrait lighting on a face FAILS this: the video "
         "backend refuses reference images whose people read as real, which "
         "loses the shot outright. DENYING those things passes — so does "
         "carrying identity on clothing, hair shape, build, posture and "
         "carried objects. Rich detail on the WORLD (materials, light, "
         "weather, props, sets) is wanted and is never a failure here."),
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

        # --- Output language is a deployment policy, not a story choice ---
        # Left to themselves the brains infer the spoken language from `setting`,
        # so an English brief about a noodle shop shipped Mandarin dialogue AND
        # Mandarin subtitles (booth run 8b07a94d). The prompt now pins it; this
        # makes a miss FAIL instead of reaching the screen. Checked by primary
        # subtag, because the field carries a name ("English") in one place and a
        # tag ("en" / "en-US") in another.
        if _OUT_LANG.FORCED:
            spoken = (c.dialogue_language or "").strip().lower()
            if spoken and _OUT_LANG.NAME.lower() not in spoken and _primary_subtag(spoken) != _OUT_LANG.TAG:
                errors.append(
                    f"dialogue_language is {c.dialogue_language!r} but this "
                    f"deployment ships {_OUT_LANG.NAME} only — the video model "
                    f"speaks whatever the dialogue strings are written in, so "
                    f"write every spoken line in {_OUT_LANG.NAME}."
                )
            # Empty is NOT tolerated: downstream an empty value means "burn
            # every track", which is the exact failure a pinned language exists
            # to prevent. 'none' stays legal — it is a user intent (an ad the
            # brief says must carry no captions), not a language.
            subs = (c.subtitle_language or "").strip().lower()
            if subs != "none" and _primary_subtag(subs) != _OUT_LANG.TAG:
                errors.append(
                    f"subtitle_language is {c.subtitle_language!r}; this "
                    f"deployment burns {_OUT_LANG.TAG!r} subtitles only."
                )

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
            shot_dialogue_s = 0.0
            over_budget_panels: list[tuple[int, float, float]] = []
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

                    # A line is a speaking budget (brain_common.
                    # DIALOGUE_SPEAKING_BUDGET). Overfill is producer drift →
                    # rework; nothing downstream trims a line for the brain.
                    # Narrator lines are billed to the SHOT (the words still have
                    # to fit the film) but NOT to the panel: ShotPromptAgent
                    # strips them before the video prompt, so the video model
                    # never lip-syncs them inside this particular window.
                    spoken = _dialogue_speaking_seconds(panel.dialogue)
                    shot_dialogue_s += spoken
                    panel_s = max(0.0, end - start)
                    if panel_s <= 0:
                        errors.append(
                            f"shot {shot.shot_id} panel[{j}] time_range "
                            f"{list(panel.time_range)} has zero duration — a panel "
                            f"carrying a beat needs a real window"
                        )
                    elif (
                        _dialogue_speaker(panel.dialogue) not in NARRATOR_SPEAKER_IDS
                        and spoken
                        > panel_s * _VO_BUDGET_TOLERANCE + _DIALOGUE_PANEL_GRACE_S
                    ):
                        over_budget_panels.append((j, spoken, panel_s))

            # ONE error per shot, not one per panel: base_evaluator feeds only the
            # first few structural errors back as rework notes, so a per-panel
            # rule would crowd every other finding out of the notes.
            if over_budget_panels:
                detail = "; ".join(
                    f"panel[{j}] needs ~{sp:.1f}s in a {ps:.1f}s window"
                    for j, sp, ps in over_budget_panels
                )
                errors.append(
                    f"shot {shot.shot_id} has {len(over_budget_panels)} panel(s) whose "
                    f"dialogue cannot be spoken in the panel's own window ({detail}) — "
                    f"shorten those lines, give those panels more seconds, or move part "
                    f"of a line to a neighbouring panel (never rush the read)"
                )

            if shot_dialogue_s > shot.duration_s * _VO_BUDGET_TOLERANCE:
                errors.append(
                    f"shot {shot.shot_id} carries ~{shot_dialogue_s:.0f}s of speech "
                    f"but is {shot.duration_s:.0f}s long — cut or shorten lines so the "
                    f"shot's dialogue fits its window (~65 CJK chars / ~37 words per 15s)"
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
