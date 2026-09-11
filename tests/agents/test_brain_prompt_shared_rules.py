"""Rules the SHARED evaluator enforces, or the shared image path depends on,
must be stated in every brain that can trip them — otherwise a brain is judged
by a rule it was never told, and the six copies drift apart again.
"""
from __future__ import annotations

import importlib

import pytest

from agents._shot_craft.brain_common import (
    DIALOGUE_SPEAKING_BUDGET,
    LOOK_DIVERSITY,
    RENDER_QUALITY_FLOOR,
    STYLIZED_MEDIUM_MENU,
)

BRAINS = [
    "film_story", "adaptation", "travelogue",
    "explainer", "news_broadcast", "advertisement",
]


def _prompt(brain: str) -> str:
    mod = importlib.import_module(f"agents.{brain}.agent")
    cls = next(
        getattr(mod, n) for n in dir(mod)
        if n.endswith("Agent") and isinstance(getattr(mod, n), type)
        and getattr(mod, n).__module__ == mod.__name__
    )
    return cls.system_prompt(cls.__new__(cls))


@pytest.mark.parametrize("brain", BRAINS)
def test_every_brain_states_the_rules_the_shared_evaluator_enforces(brain):
    prompt = _prompt(brain)
    # StoryBrainEvaluator measures panel dialogue against the panel window for
    # all six brains, so all six must carry the budget.
    assert DIALOGUE_SPEAKING_BUDGET in prompt
    assert LOOK_DIVERSITY in prompt
    assert STYLIZED_MEDIUM_MENU in prompt
    assert RENDER_QUALITY_FLOOR in prompt


@pytest.mark.parametrize("brain", BRAINS)
def test_no_brain_asks_for_a_studio_or_director_name(brain):
    """The image stage pastes style_anchor verbatim into every anchor and sheet
    prompt, so a famous name renders the same picture for every visitor. The
    template used to REQUIRE one ('aesthetic reference (film, director, era,
    painter)'), which is why 11 of 16 sampled stories named Pixar or Ghibli."""
    assert "aesthetic reference" not in _prompt(brain)


@pytest.mark.parametrize("brain", BRAINS)
def test_the_stylized_menu_defaults_to_polished_3d(brain):
    """Reverses test_the_stylized_menu_does_not_lead_with_3d (2026-09-09).

    That test froze a decision — spread the medium around so the booth board is
    not 13/16 3D — which turned out to cost more than it bought: at a 480p
    deliverable the hand-made mediums lose exactly the fine texture that makes
    them worth choosing, and the first real booth run came back reading as flat
    cheap illustration. Variety now lives in palette / hour / register
    (LOOK_DIVERSITY) and the finish has a floor (RENDER_QUALITY_FLOOR); the
    medium defaults to polished 3D CG, which survives the downscale, holds up
    under i2v, and keeps identity across shots. See the block comment on
    STYLIZED_MEDIUM_MENU for the three constraints behind it.
    """
    prompt = _prompt(brain)
    assert "polished 3D CG animation — THE DEFAULT" in prompt
    # The contradictory terms are what made 2ef795d9 render flat 2D: the image
    # model cannot resolve "painterly 3D" and settles it toward the 2D half.
    assert "painterly 3D" not in prompt
    assert "stylized 3D" not in prompt


@pytest.mark.parametrize("brain", BRAINS)
def test_the_quality_floor_is_orthogonal_to_the_medium(brain):
    """A floor that only applied to 3D would just be "3D looks expensive" again;
    it has to bind ink-wash and stop-motion too, or picking one of those becomes
    a silent downgrade."""
    prompt = _prompt(brain)
    assert "RENDER AT A PREMIUM FINISH" in prompt
    assert "it applies to every medium on the menu" in prompt


@pytest.mark.parametrize("brain", BRAINS)
def test_the_quality_floor_does_not_authorise_photoreal_people(brain):
    """Measured, not theorised (2026-09-11): raising the finish pushed faces far
    enough toward photography that ARK refused the sheet outright —
    ``InputImageSensitiveContentDetected.PrivacyInformation``, HTTP 400 on both
    accounts, shot lost. It refused one sheet and accepted another from the same
    run, so the threshold is not "how big is the face" and a style that merely
    usually passes is a booth lottery. The floor therefore has to say out loud
    which half of "premium" it does NOT mean."""
    prompt = _prompt(brain)
    assert "SPEND NONE OF IT ON FACIAL REALISM" in prompt
    assert "REFUSES" in prompt
    # The first version of this floor asked for "subsurface scattering on skin"
    # and "simplified skin with no pore detail" in the same breath; the model
    # picked a side per run, which is why the same brief rendered stylized once
    # and near-photoreal the next time. Premium finish is for the world only.
    assert "subsurface scattering on skin" not in prompt
    assert "no skin subsurface scattering" in prompt
