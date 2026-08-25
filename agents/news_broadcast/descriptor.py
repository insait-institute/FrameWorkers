"""NewsBroadcastAgent descriptor — assembled via the shared make_brain_descriptor.

NewsBroadcastAgent is the NEWS-BROADCAST genre brain. Its build_input /
build_captions / AgentSpec scaffolding lives in the shared
``agents/_shot_craft/brain_descriptor.py``, so this descriptor collapses to a
single ``make_brain_descriptor(...)`` call carrying only the genre-specific
routing copy. It declares NO own schema and NO own evaluator — both come from
agents._shot_craft (StoryBrainInput / StoryBrainOutput + StoryBrainEvaluator).
It IS registered in ``agents/__init__.py::AGENT_REGISTRY`` and visible to the
planner under FW_CINE_CHAIN=new (the default).
"""

from __future__ import annotations

from .._shot_craft.brain_descriptor import make_brain_descriptor
from .agent import NewsBroadcastAgent


DESCRIPTOR = make_brain_descriptor(
    agent_id="NewsBroadcastAgent",
    agent_factory=lambda llm: NewsBroadcastAgent(llm_client=llm),
    output_description=(
        "grounded news-broadcast plan (title, logline, setting, style_anchor, "
        "narrator/anchor + subtitle language, ONE virtual anchor character, "
        "generic brand-free studio + B-roll locations, and a list of 15s shots "
        "each with timed storyboard panels: categories, wordless "
        "moment_description, null dialogue, characters_present, and a VO: "
        "narrator line per beat in shot.notes). Reports EXACTLY the brief's "
        "items / facts / figures, unchanged. Drives the keyframe / storyboard / "
        "narration cinematic line."
    ),
    purpose_and_trigger=(
        "First creative step for a NEWS / INFORMATION BULLETIN short — a virtual "
        "anchor objectively reporting a set of GIVEN news items (新闻 / 资讯播报). "
        "Trigger: requests to produce a news bulletin / news roundup / news "
        "report video where the brief supplies the specific items, facts, and "
        "figures to report (e.g. 'make a 45s tech news bulletin covering these "
        "two stories'). The register stays strictly neutral and "
        "objective with NO call-to-action and NO invented content — it reports "
        "exactly the given items and never fabricates a headline / number / "
        "quote. Not for an opinion piece, a how-to explainer, or a fictional "
        "narrative."
    ),
    brief_desc=(
        "A natural-language news brief stating which items to report, what each "
        "item says (the headlines, facts, figures, names, quotes to convey), "
        "and the audience / tone / language. The caption describes it as a "
        "creative brief / project intent description. The brief's stated news "
        "content is authoritative and must be reported verbatim (no invention). "
        "If an enriched brief (one that integrates image reference descriptions) "
        "is available, prefer it over the raw text brief. Pick the single most "
        "recent / most authoritative such brief."
    ),
    input_preamble=(
        "I am the pipeline entry point for news-broadcast planning. I take a "
        "natural-language news brief (the items / facts / figures to report) "
        "and structure it into a grounded shot-rich bulletin plan: a virtual "
        "anchor, per-item segments with B-roll, and a narrator VO line per beat "
        "(timed storyboard panels per shot, all in-frame text-free)."
    ),
)
