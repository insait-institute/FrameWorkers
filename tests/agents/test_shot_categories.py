"""Every ShotCategory must carry a one-line definition (rendered into the six
brains' prompts) AND a guidance doc (loaded by ShotPromptAgent). A member
missing either degrades silently: the brain guesses the label's meaning, or
the shot renders without that craft vocabulary."""
from __future__ import annotations

from agents._shot_craft.brain_common import CATEGORY_LIST
from agents._shot_craft.categories import CATEGORY_DEFINITIONS, ShotCategory
from agents.shot_prompt.guidance_loader import _GUIDANCE_DIR, load_guidance


def test_every_category_has_a_definition_and_it_is_rendered():
    for c in ShotCategory:
        assert c in CATEGORY_DEFINITIONS, c
        assert f"- {c.value} — " in CATEGORY_LIST, c


def test_every_category_has_a_guidance_doc():
    missing = [c.value for c in ShotCategory if not (_GUIDANCE_DIR / f"{c.value}.md").is_file()]
    assert missing == []
    text = load_guidance([ShotCategory.COMEDIC_BEAT, ShotCategory.QUIET_SLICE_OF_LIFE])
    assert "# comedic_beat" in text and "# quiet_slice_of_life" in text


def test_action_fight_definition_excludes_everyday_motion():
    assert "NOT for everyday motion" in CATEGORY_DEFINITIONS[ShotCategory.ACTION_FIGHT]


def test_new_categories_are_reconciled_in_every_brain_that_enumerates_them():
    """A brain that hand-lists which categories to prefer or ban must account for
    the two new gentle values, or an ad / bulletin can be tagged with them and
    pull in the wrong craft guidance."""
    import importlib

    for brain, must_mention in [
        ("advertisement", ["quiet_slice_of_life", "comedic_beat"]),
        ("news_broadcast", ["comedic_beat", "quiet_slice_of_life"]),
        ("explainer", ["comedic_beat"]),
    ]:
        mod = importlib.import_module(f"agents.{brain}.agent")
        cls = next(
            getattr(mod, n) for n in dir(mod)
            if n.endswith("Agent") and isinstance(getattr(mod, n), type)
            and getattr(mod, n).__module__ == mod.__name__
        )
        prompt = cls.system_prompt(cls.__new__(cls))
        head = prompt.split("{CATEGORY_LIST}")[0]
        for value in must_mention:
            assert value in head, f"{brain} never says what to do with {value}"
