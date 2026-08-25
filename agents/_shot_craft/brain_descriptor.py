"""Shared descriptor scaffolding for the 7 story BRAINS.

Every story brain consumes the same two input labels (a required
``creative_brief`` + an optional ``reference_analysis``), builds its typed
input the same loose-in way, and emits the same role-caption shape. Moved out
of ``agents/narrative/descriptor.py`` so each brain's ``descriptor.py``
collapses to a single ``make_brain_descriptor(...)`` call — no hand-copied
``build_input`` / ``build_captions`` / ``AgentSpec`` to drift.

What stays per-brain (passed as args to ``make_brain_descriptor``):
  - agent_id + agent_factory (the brain's own NarrativeAgent / TravelogueAgent …)
  - output_description / purpose_and_trigger (genre-specific routing copy)
  - brief_desc (the creative_brief label description — genre wording)
  - input_preamble (the InputResolver-facing "I am …" line)

What is shared (assembled here):
  - the two InputLabelSpec slots (creative_brief single + reference_analysis
    single optional), the reference_analysis description (identical wording),
    the loose-in build_input, the role-caption build_captions, and the wiring
    to ``StoryBrainEvaluator`` via ``SubAgentDescriptor.from_spec``.
"""

from __future__ import annotations

import json
from typing import Callable

from pydantic import BaseModel

from ..common_schema import ResolvedArtifactEntry
from ..descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .brain_evaluator import StoryBrainEvaluator
from .story_schema import StoryBrainInput


# ---------------------------------------------------------------------------
# Shared input-label names (the dict keys build_input reads)
# ---------------------------------------------------------------------------

INPUT_LABEL_CREATIVE_BRIEF = "creative_brief"
INPUT_LABEL_REFERENCE_ANALYSIS = "reference_analysis"

# The reference_analysis label description is identical across all brains.
_REFERENCE_ANALYSIS_DESC = (
    "Optional scene-level video-analysis report of an inspiration / "
    "reference video. Use cases include 'analyse this hit clip and make me "
    "a same-genre piece' — the LLM reads its genre, mood, scene summaries, "
    "and entities as creative seeds to shape tone and pacing of the NEW "
    "shot plan, without copying plot verbatim. Skip this label when there "
    "is no reference video being analysed."
)


# ---------------------------------------------------------------------------
# Shared build_input — loose-in JSON-text pass-through
# ---------------------------------------------------------------------------

def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    """Loose-in pass-through: dump upstream payload as raw JSON text.

    No Python key-access on the upstream payload — the brain's LLM reads
    the JSON text and finds the creative intent from whatever shape it has.
    """
    brief = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_CREATIVE_BRIEF)
    )
    reference = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_REFERENCE_ANALYSIS)
    )
    return StoryBrainInput(
        creative_brief_json_text=json.dumps(
            brief.payload or {}, ensure_ascii=False, indent=2
        ),
        reference_analysis_json_text=json.dumps(
            reference.payload, ensure_ascii=False, indent=2
        ) if reference.payload else "",
    )


# ---------------------------------------------------------------------------
# Shared build_captions — role caption with derived shot/char counts
# ---------------------------------------------------------------------------

def build_captions(agent_id: str, output_dict: dict) -> dict:
    # Caption role: signal "shot-rich story" to the downstream cinematic line
    # (keyframe / storyboard / audio). Counts are neutral derived signal; the
    # free-form creative content (logline / setting / style) lives in payload,
    # NOT in the caption. See MEMORY:feedback_caption_role_not_content.
    content = output_dict.get("content", {})
    shot_count = len(content.get("shots", []))
    char_count = len(content.get("characters", []))
    return {
        agent_id: {
            "caption": (
                f"Shot-rich story: {shot_count} shot(s), {char_count} "
                f"character(s) — drives keyframe/storyboard/audio."
            ),
            "scope": "global",
        },
    }


# ---------------------------------------------------------------------------
# make_brain_descriptor — collapses each brain's descriptor to one call
# ---------------------------------------------------------------------------

def make_brain_descriptor(
    agent_id: str,
    agent_factory: Callable[..., object],
    output_description: str,
    purpose_and_trigger: str,
    brief_desc: str,
    input_preamble: str,
) -> SubAgentDescriptor:
    """Assemble a story-brain ``SubAgentDescriptor`` from the per-brain bits.

    Wires the shared two-input ``AgentSpec`` (creative_brief single +
    reference_analysis single optional), the shared loose-in ``build_input``,
    the shared role ``build_captions``, and ``StoryBrainEvaluator`` into a
    ``SubAgentDescriptor``. The caller supplies only the genre-specific copy
    and its own agent factory.

    Args:
        agent_id: e.g. ``"NarrativeAgent"``.
        agent_factory: ``(LLMClient) -> BaseAgent`` for this brain.
        output_description: planner-facing description of the output.
        purpose_and_trigger: planner-facing purpose / trigger copy.
        brief_desc: the ``creative_brief`` label description (genre wording).
        input_preamble: InputResolver-facing "I am …" preamble.
    """
    spec = AgentSpec(
        agent_id=agent_id,
        inputs=[
            InputLabelSpec(
                name=INPUT_LABEL_CREATIVE_BRIEF,
                cardinality="single",
                description=brief_desc,
            ),
            InputLabelSpec(
                name=INPUT_LABEL_REFERENCE_ANALYSIS,
                cardinality="single",
                optional=True,
                description=_REFERENCE_ANALYSIS_DESC,
            ),
        ],
        output_description=output_description,
        purpose_and_trigger=purpose_and_trigger,
        input_preamble=input_preamble,
    )
    return SubAgentDescriptor.from_spec(
        spec,
        agent_factory=agent_factory,
        evaluator_factory=StoryBrainEvaluator,
        build_input=build_input,
        build_captions=build_captions,
    )
