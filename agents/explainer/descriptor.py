"""ExplainerAgent descriptor — assembled via the shared make_brain_descriptor.

ExplainerAgent is the GROUNDED-EXPLAINER genre brain. Its build_input /
build_captions / AgentSpec scaffolding lives in the shared
``agents/_shot_craft/brain_descriptor.py`` and is reused WITHOUT hand-copying;
this descriptor collapses to a single ``make_brain_descriptor(...)`` call
carrying only the genre-specific copy. It declares NO own schema / evaluator —
the shared StoryBrainInput / StoryBrainOutput contract + StoryBrainEvaluator are
wired in by make_brain_descriptor.

It IS registered in ``agents/__init__.py::AGENT_REGISTRY`` and visible to the
planner under FW_CINE_CHAIN=new (the default).
"""

from __future__ import annotations

from .._shot_craft.brain_descriptor import make_brain_descriptor
from .agent import ExplainerAgent


DESCRIPTOR = make_brain_descriptor(
    agent_id="ExplainerAgent",
    agent_factory=lambda llm: ExplainerAgent(llm_client=llm),
    output_description=(
        "grounded-explainer plan (信息播报 / 知识科普): title, logline, setting, "
        "style_anchor, dialogue/subtitle language, optional cast/locations, and "
        "a list of 15s shots each with timed storyboard panels (categories — "
        "mostly explainer_demo / infographic_motion, moment_description, and "
        "per-shot narration VO in notes). dialogue is always null (narration-"
        "only). Drives the keyframe / storyboard / narration cinematic line."
    ),
    purpose_and_trigger=(
        "First creative step for a task that produces a NEW short GROUNDED-"
        "INFORMATIONAL video (an explainer / 科普 / 信息播报) from scratch — one "
        "that explains ONE thing clearly and truthfully and invents nothing. "
        "Trigger: requests to explain a concept / principle, an event / piece of "
        "history, a dataset / process, or a correct behaviour / how-to / safety "
        "procedure, where the user supplies the CORRECT CONTENT (facts / steps / "
        "figures) to convey faithfully. Choose this over NarrativeAgent when the "
        "goal is comprehension of real information, NOT a dramatic story; and "
        "when the user is creating new content, NOT transforming / editing an "
        "existing source video. A reference video used purely as a tone / pacing "
        "seed (via an upstream video analysis report) is allowed and does not "
        "disqualify this trigger; never lift facts from it. Emits a rich, "
        "narration-driven shot/panel plan, not a high-level blueprint."
    ),
    brief_desc=(
        "A natural-language brief for a grounded explainer / 科普 video: the "
        "audience, tone, hard constraints, AND the correct content to convey "
        "faithfully (the facts / explanation chain / steps / figures / examples "
        "and the points to cover). May be a short topic ('explain why the sky is "
        "blue') or a detailed fact sheet. The caption describes it as a creative "
        "brief / project intent description. If an enriched brief (one that "
        "integrates image reference descriptions) is available, prefer it over "
        "the raw text brief. Pick the single most recent / most authoritative "
        "such brief."
    ),
    input_preamble=(
        "I am the pipeline entry point for grounded-explainer planning. I take a "
        "natural-language brief carrying the correct content (facts / steps / "
        "figures) and structure it faithfully into a narration-driven, shot-rich "
        "plan (timed storyboard panels per shot) — explaining one thing clearly "
        "and truthfully, inventing nothing."
    ),
)
