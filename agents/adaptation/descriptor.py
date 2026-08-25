"""AdaptationAgent descriptor — assembled via the shared make_brain_descriptor.

AdaptationAgent is the FAITHFUL-ADAPTATION story brain (faithful to a SOURCE,
not invented). Its build_input / build_captions / AgentSpec scaffolding + the
I/O schema + evaluator live in the shared
``agents/_shot_craft/brain_descriptor.py`` / ``agents/_shot_craft``; this
descriptor REUSES them and collapses to a single ``make_brain_descriptor(...)``
call carrying only the genre-specific copy. It IS registered in
``agents/__init__.py::AGENT_REGISTRY`` and visible to the planner under
FW_CINE_CHAIN=new (the default).
"""

from __future__ import annotations

from .._shot_craft.brain_descriptor import make_brain_descriptor
from .agent import AdaptationAgent


DESCRIPTOR = make_brain_descriptor(
    agent_id="AdaptationAgent",
    agent_factory=lambda llm: AdaptationAgent(llm_client=llm),
    output_description=(
        "shot-rich FAITHFUL ADAPTATION plan of an existing source (title, "
        "logline, setting, style_anchor, dialogue/subtitle language, "
        "characters, props, locations, and a list of 15s shots each with "
        "timed storyboard panels: categories, moment_description, dialogue, "
        "characters_present). Same shape as the narrative story plan — events, "
        "outcomes, order, and iconic lines are the source's, not invented. "
        "Drives the keyframe / storyboard / audio cinematic line."
    ),
    purpose_and_trigger=(
        "First creative step when the task is to FAITHFULLY ADAPT an existing "
        "literary SOURCE into a short film — NOT to invent an original story. "
        "Trigger: the brief supplies a source to dramatize — EITHER pasted "
        "source text (a scene, chapter, short story, the user's own prose) OR a "
        "named canonical / public-domain work (novel, myth, classic) plus the "
        "specific scene to adapt — and asks to render it to screen faithfully "
        "(verbs like 'adapt', 'dramatize', 'turn this passage / chapter / story "
        "into a film', 'film this scene'). The defining signal is a CONCRETE "
        "SOURCE to stay faithful to — this brain preserves the source's events "
        "and iconic lines rather than inventing the plot freely. A reference video "
        "used purely as a tonal seed (via an upstream video analysis report) is "
        "allowed and does not disqualify this trigger. Emits a rich shot/panel "
        "plan, not a high-level blueprint."
    ),
    brief_desc=(
        "A natural-language adaptation brief containing a SOURCE to dramatize — "
        "EITHER pasted source text (a scene / chapter / short story / the user's "
        "own prose) OR a named canonical / public-domain work plus the scene to "
        "adapt — together with the target medium / tone. NOT a shot list, NOT "
        "timings. The caption describes it as a creative brief / adaptation "
        "source / project intent description. If an enriched brief (one that "
        "integrates image reference descriptions) is available, prefer it over "
        "the raw text brief. Pick the single most recent / most authoritative "
        "such brief."
    ),
    input_preamble=(
        "I am the pipeline entry point for FAITHFUL literary adaptation. I take "
        "a brief that carries a source text (or a named canonical work + scene) "
        "and translate that source to screen as a shot-rich plan (timed "
        "storyboard panels per shot) — selecting the most cinematic beats, never "
        "inventing plot."
    ),
)
