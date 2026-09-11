"""One output language, pinned in every producer.

Measured 2026-09-11 (booth run 8b07a94d): the visitor typed an ENGLISH sentence
— "An old chef recounts his forty years of craftsmanship in his noodle shop." —
and got Mandarin dialogue with Mandarin burned-in subtitles. Nothing was broken:
the brains are told to take the spoken language from the goal "when stated,
otherwise INFER from `setting`", and a noodle shop infers Mandarin. Two of three
English probes went that way; the third ("why the sky is blue") stayed English
only because it had no region to infer from.

So the language cannot ride on what the visitor typed. It is pinned in
agents/output_language.py and every producer reads it from there.
"""
from __future__ import annotations

import importlib

import pytest

from agents import output_language as L

BRAINS = ["film_story", "travelogue", "explainer",
          "news_broadcast", "advertisement", "adaptation"]


def _prompt(module_path: str) -> str:
    mod = importlib.import_module(module_path)
    cls = next(
        getattr(mod, n) for n in dir(mod)
        if n.endswith("Agent") and isinstance(getattr(mod, n), type)
        and getattr(mod, n).__module__ == mod.__name__
    )
    return cls.system_prompt(cls.__new__(cls))


def test_the_policy_is_on_and_self_consistent():
    assert L.FORCED
    assert L.TAG == "en" and L.NAME == "English" and L.FULL_TAG == "en-US"


@pytest.mark.parametrize("tag,expect", [
    ("en", "en"), ("en-US", "en"), ("EN-gb", "en"), ("zh-CN", "zh"), ("", ""),
])
def test_primary_subtag_normalises_both_tag_shapes(tag, expect):
    """The compositor compared 'en' against 'en-US' with exact equality, matched
    nothing, and fell through to burning EVERY track — the opposite of the
    no-double-subtitle guarantee it was written to provide."""
    assert L.primary_subtag(tag) == expect


@pytest.mark.parametrize("brain", BRAINS)
def test_every_brain_carries_the_language_rule(brain):
    assert "OUTPUT LANGUAGE IS FIXED" in _prompt(f"agents.{brain}.agent")


@pytest.mark.parametrize("brain", BRAINS)
def test_no_brain_still_infers_the_language_from_the_setting(brain):
    """The exact clause that produced Mandarin from an English brief."""
    p = _prompt(f"agents.{brain}.agent")
    assert "INFER from" not in p
    assert "infer from `setting`" not in p


@pytest.mark.parametrize("brain", BRAINS)
def test_the_rule_also_covers_the_strings_not_just_the_field(brain):
    """Explainer and NewsBroadcast put every spoken word in shot.notes as `VO:`
    lines and never bound those strings to dialogue_language — pinning the field
    alone would have left both chains speaking whatever the model felt like."""
    p = _prompt(f"agents.{brain}.agent")
    assert "`VO:` line" in p and "dialogue`" in p


def test_the_illustrated_chain_is_pinned_too():
    p = _prompt("agents.illustrated_story.agent")
    assert "LANGUAGE: 'en-US', fixed" in p
    assert "infer from the setting anchor" not in p


def test_the_narrator_does_not_re_detect_the_language():
    """agents/tts re-derived the language from the prose (Chinese characters ->
    'zh'), which overrode whatever tag the script carried."""
    p = _prompt("agents.tts.agent")
    assert "OVERRIDE: this deployment ships one language" in p


def test_shot_prompt_pins_the_language_it_hands_the_video_model():
    """Seedance pronounces the dialogue string; the empty-value branch told it to
    keep 'its own language', which is how a travelogue (instructed to leave
    dialogue_language empty) escaped the pin."""
    import inspect

    from agents.shot_prompt import agent as sp
    src = inspect.getsource(sp)
    assert "_OUT_LANG.FORCED" in src and "_OUT_LANG.NAME" in src


def test_the_evaluator_fails_a_wrong_language_instead_of_shipping_it():
    import inspect

    from agents._shot_craft import brain_evaluator as ev
    src = inspect.getsource(ev.StoryBrainEvaluator.check_structure)
    assert "dialogue_language is" in src and "subtitle_language is" in src


# --- Gaps the adversarial pass found in the first cut of this change ---------
# Each of these was a real hole in the naive "pin the two fields" fix.

def test_the_burn_language_comes_from_code_not_from_an_llm_copy():
    """plan.subtitle_language is the compositor LLM's copy of an OPTIONAL,
    semantically-recalled story label — two chains never set it at all, and an
    empty value burns EVERY track. The 'none' sentinel must survive, since it is
    a user intent (an ad that must show no captions), not a language."""
    import inspect

    from agents.compositor import materializer as cm
    src = inspect.getsource(cm)
    assert "_OUT_LANG.FORCED" in src and "_OUT_LANG.TAG" in src
    assert '!= "none"' in src


def test_an_unmatched_language_burns_nothing_rather_than_everything():
    from agents.compositor.materializer import _select_burn_srts

    pairs = [("zh", "ZH-SRT"), ("ja", "JA-SRT")]
    assert _select_burn_srts(pairs, "en") == []


def test_an_untagged_track_still_counts_as_a_match():
    """VoiceoverAgent and the slideshow narrator both emit ``lang or "und"``, and
    a raw SRT body arrives with "" — excluding those sent every such film to the
    burn-everything fallback."""
    from agents.compositor.materializer import _select_burn_srts

    assert _select_burn_srts([("und", "A")], "en") == ["A"]
    assert _select_burn_srts([("", "B")], "en") == ["B"]


def test_only_one_spoken_track_is_burned():
    """Rule 7 appends a transcript to every film, so a narrated plan carries BOTH
    the authored VO SRT and an ASR transcript of that same VO — same words, same
    language. Burning both stacks two caption rows on the picture."""
    from agents.compositor.materializer import _select_burn_srts

    got = _select_burn_srts([("en", "AUTHORED"), ("en-US", "TRANSCRIPT")], "en")
    assert got == ["TRANSCRIPT"], "prefer the transcript of the delivered cut"


def test_the_none_sentinel_still_suppresses_every_track():
    from agents.compositor.materializer import _select_burn_srts

    assert _select_burn_srts([("en", "A")], "none") == []


def test_the_tts_read_marker_is_not_hardcoded_mandarin():
    """The only literal language left in the audio stack. Every narrated line on
    both TTS paths is wrapped in it, so a Mandarin "read this aloud" around an
    English line pulls the delivery toward a Mandarin reading."""
    from inference.generation.audio_generators import gemini_tts as g

    assert g._OUT_LANG_TAG == "en" and g._OUT_LANG_NAME == "English"
    import inspect
    assert "请用上述风格" not in inspect.getsource(g.GeminiTTSService.generate_speech).split("_read_marker")[0]


def test_an_empty_subtitle_language_is_a_violation():
    """Empty means "burn every track" downstream — the exact failure the pin
    exists to prevent — so it cannot be tolerated as "unset"."""
    import inspect

    from agents._shot_craft import brain_evaluator as ev
    src = inspect.getsource(ev.StoryBrainEvaluator.check_structure)
    assert '!= "none"' in src
