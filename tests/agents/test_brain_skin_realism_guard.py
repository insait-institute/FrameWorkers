"""Human faces must stay low-detail, and the rule must be stated ONCE.

Measured 2026-09-11: ARK refuses a reference sheet whose people read as real
(``InputImageSensitiveContentDetected``) and the shot is lost, not degraded —
one sheet was refused 12 submits out of 12. The load-bearing fix is that the
brains no longer ASK for face detail: the field specs used to open with
"concrete visual — face / hair / build" and demand ">=2 specific sensory
markers", the markers landed on the face, and that beat any later instruction
telling the model not to render skin. A prompt that argues with itself is
decided by whichever half is more concrete.

There is deliberately no keyword blocklist here. One existed for about an hour
and failed both ways: "面庞油亮" passed it, and "non-photorealistic" / "no pore
detail" — the compliant answer — tripped it, burning all three FilmStoryAgent
attempts and forcing a replan on run 710a40a1. Negation, paraphrase and two
languages belong to the LLM judge (``render_safety`` in creative_dimensions),
not to a word list.
"""
from __future__ import annotations

import importlib

import pytest

from agents._shot_craft.brain_common import CHARACTER_DETAIL_BUDGET

BRAINS = ["film_story", "adaptation", "travelogue",
          "explainer", "news_broadcast", "advertisement"]


def _prompt(brain: str) -> str:
    mod = importlib.import_module(f"agents.{brain}.agent")
    cls = next(
        getattr(mod, n) for n in dir(mod)
        if n.endswith("Agent") and isinstance(getattr(mod, n), type)
        and getattr(mod, n).__module__ == mod.__name__
    )
    return cls.system_prompt(cls.__new__(cls))


@pytest.mark.parametrize("brain", BRAINS)
def test_every_brain_states_where_identity_may_live(brain):
    assert CHARACTER_DETAIL_BUDGET in _prompt(brain)


@pytest.mark.parametrize("brain", BRAINS)
def test_no_brain_asks_for_the_face_it_is_told_not_to_render(brain):
    """The contradiction that actually caused the refusals."""
    prompt = _prompt(brain)
    assert "face / hair / build" not in prompt
    assert "sensory markers" not in prompt


def test_the_rule_is_judged_semantically_not_by_a_word_list():
    from agents._shot_craft import brain_evaluator as ev

    names = [n for n, _ in ev.StoryBrainEvaluator.creative_dimensions]
    assert "render_safety" in names

    desc = next(d for n, d in ev.StoryBrainEvaluator.creative_dimensions
                if n == "render_safety")
    # A judge has to be told that denial passes — that is the case the old
    # substring check got backwards.
    assert "DENYING" in desc
    # ...and that world detail is not what is being policed, or the brains
    # would start flattening sets and materials to be safe.
    assert "WORLD" in desc

    # The blocklist must not creep back in.
    for gone in ("_SKIN_REALISM_IN_STYLE", "_SKIN_DETAIL_IN_LOOK", "_positive_hits"):
        assert not hasattr(ev, gone), f"{gone} is back — see this module's docstring"
