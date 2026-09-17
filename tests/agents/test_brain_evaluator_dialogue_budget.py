"""Panel ``dialogue`` is a speaking budget (``brain_common.DIALOGUE_SPEAKING_BUDGET``).

The 2026-09-09 booth audit found 15s shots carrying four lines (~85 CJK chars,
~19s of speech). ``StoryBrainEvaluator.check_structure`` now measures each
panel's line against the panel window and the shot's total against the shot
window, and reports overfill as a structural error (→ rework), instead of
letting the video model rush or drop the last line.
"""
from __future__ import annotations

import pytest

from agents._shot_craft.brain_evaluator import (
    StoryBrainEvaluator,
    _dialogue_speaking_seconds,
)
from agents._shot_craft.categories import ShotCategory
from agents._shot_craft.story_schema import (
    Character,
    Location,
    ShotIntent,
    StoryBrainOutput,
    StoryContent,
    StoryboardPanel,
)


def _story(panels: list[StoryboardPanel]) -> StoryBrainOutput:
    return StoryBrainOutput(
        content=StoryContent(
            title="t", logline="l", setting="s", style_anchor="2D 手绘",
            dialogue_language="zh", subtitle_language="",
            characters=[
                Character(id="lin", role="lead", look_description="x"),
                Character(id="narrator", role="narrator", look_description="",
                          on_screen=False),
            ],
            props=[],
            locations=[Location(id="porch", look_description="y")],
            shots=[ShotIntent(
                shot_id="sh_001", duration_s=15.0, narrative_purpose="p",
                panels=panels, primary_location="porch",
            )],
        )
    )


def _panel(t0: float, t1: float, dialogue: str | None) -> StoryboardPanel:
    return StoryboardPanel(
        time_range=(t0, t1), categories=[ShotCategory.QUIET_SLICE_OF_LIFE],
        moment_description="m", dialogue=dialogue, characters_present=["lin"],
    )


def _errors(panels):
    return StoryBrainEvaluator().check_structure(_story(panels))


def test_speaker_prefix_is_not_counted():
    assert _dialogue_speaking_seconds("lin: 你好") == _dialogue_speaking_seconds("very_long_speaker_id: 你好")
    assert _dialogue_speaking_seconds("lin：你好") == 2 / 4.5
    assert _dialogue_speaking_seconds(None) == 0.0


def test_fitting_dialogue_passes():
    errs = _errors([
        _panel(0, 4, "lin: 喝饱水，今天太阳好。"),      # 9 chars ≈ 2.0s in 4s
        _panel(4, 8, None),
        _panel(8, 12, "lin: 该转红了。"),               # 4 chars
        _panel(12, 15, None),
    ])
    assert not [e for e in errs if "cannot be spoken" in e or "carries" in e], errs


def test_overfilled_panel_is_reported():
    line = "lin: " + "记住手心这股劲，它咬住线你才给线，它软下去你就得往怀里收，" * 2  # ~56 chars ≈ 12s
    errs = _errors([_panel(0, 3, line), _panel(3, 15, None)])
    hits = [e for e in errs if "cannot be spoken in the panel's own window" in e]
    assert len(hits) == 1, errs
    assert "panel[0] needs" in hits[0] and "3.0s window" in hits[0]


def test_punctuation_is_silent():
    # Full-width punctuation sits outside the CJK ideograph range, so splitting
    # on whitespace used to bill each mark as a 0.4s English word: this line
    # scored 3.56s for 7 syllables and failed its 2s panel.
    assert _dialogue_speaking_seconds("lin: 一、二、三，好了，走吧！") == pytest.approx(7 / 4.5)
    assert _dialogue_speaking_seconds("lin: 「别过来。」") == pytest.approx(3 / 4.5)
    assert not [
        e for e in _errors([_panel(0, 2, "lin: 一、二、三，好了，走吧！"), _panel(2, 15, None)])
        if "cannot be spoken" in e
    ]


def test_narrator_line_is_billed_to_the_shot_but_not_to_the_panel():
    # ShotPromptAgent strips narrator lines before the video prompt, so the
    # video model never lip-syncs them inside a panel window — but the words
    # still have to fit the film, so the shot total keeps counting them.
    long_narration = "narrator: " + "远处的钟楼在傍晚敲了六下风把晾着的床单吹得鼓起来又落下" * 4
    errs = _errors([_panel(0, 2, long_narration), _panel(2, 15, None)])
    assert not [e for e in errs if "cannot be spoken in the panel's own window" in e], errs
    assert [e for e in errs if "of speech" in e], errs


def test_zero_length_panel_is_reported_instead_of_a_budget_error():
    errs = _errors([_panel(0, 0, "lin: 你好"), _panel(0, 15, None)])
    assert [e for e in errs if "has zero duration" in e], errs
    assert not [e for e in errs if "cannot be spoken in the panel's own window" in e], errs


def test_many_overfilled_panels_produce_one_error_per_shot():
    # base_evaluator only feeds the first few structural errors back as rework
    # notes, so this rule must stay O(shots), not O(panels).
    line = "lin: " + "记住手心这股劲它咬住线你才给线它软下去你就得往怀里收" * 2
    errs = _errors([_panel(i * 3, i * 3 + 3, line) for i in range(5)])
    hits = [e for e in errs if "cannot be spoken in the panel's own window" in e]
    assert len(hits) == 1, errs
    assert "5 panel(s)" in hits[0]


def test_short_line_in_short_panel_has_grace():
    # 2s panel, 9 chars ≈ 2.0s: over 2*1.25 = 2.5? no — but a 12-char line
    # (2.7s) would trip the ratio alone; the 1s grace keeps a natural short
    # line from being flagged.
    errs = _errors([_panel(0, 2, "lin: 别跑！站稳脚跟，放！"), _panel(2, 15, None)])
    assert not [e for e in errs if "cannot be spoken" in e], errs


def test_shot_total_is_capped_even_when_each_panel_passes():
    # Five 3s panels each carrying a line that passes per-panel thanks to the
    # grace (3*1.25+1 = 4.75s ≈ 21 chars) but together exceed 15*1.25 = 18.75s.
    line = "lin: " + "一二三四五六七八九十一二三四五六七八九十"  # 20 chars ≈ 4.4s
    errs = _errors([_panel(i * 3, i * 3 + 3, line) for i in range(5)])
    assert not [e for e in errs if "cannot be spoken in the panel's own window" in e], errs
    assert [e for e in errs if "carries ~22s of speech" in e], errs


def test_alphabetic_lines_are_counted_by_word():
    # 30 words ≈ 12s in a 3s panel → flagged; the same 30 words across 15s → fine.
    words = "lin: " + " ".join(["word"] * 30)
    assert [e for e in _errors([_panel(0, 3, words), _panel(3, 15, None)]) if "cannot be spoken" in e]
    assert not [e for e in _errors([_panel(0, 15, words)]) if "cannot be spoken" in e or "carries" in e]
