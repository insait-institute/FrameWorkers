"""Per-shot video-prompt agent (agents/ framework FORM).

Authors, from a shot-rich story BRAIN output + the keyframe-sheet package (both
consumed loose-in as JSON text) + the rendered per-shot storyboard sheets, the
per-shot Seedance video-generation prompts — one item per shot, each carrying:

  * the full 9-section Chinese prompt
    [设定] [风格] [参考图] [镜头] [物理] [时间轴] [对白] [音效] [约束] in order, with
    the deterministic no-text + conditional-audio negatives appended;
  * the storyboard-sheet image refs ([Image N]) the clip stage pairs with it.

One agents/ execution crafts EVERY shot (the agent fans out over shots with
``asyncio.gather`` — the same per-shot parallelism the sub_agents pipeline ran
at the orchestration level, folded into one execution so the chain stays
story BRAIN -> keyframe_sheet -> shot_prompt -> clip).

This is the agents/ framework FORM around the verified ``sub_agents/shot_prompt``
CRAFT (the 9-section contract, the role/grid [参考图] table, the conditional
audio negatives, the deterministic no-dialogue [对白] guard, per-category
guidance loading). Pure LLM + text assembly — NO materializer / media service.

NOT registered in ``agents/__init__.py::AGENT_REGISTRY`` — the runtime does not
discover or invoke it yet (it integrates with the rest of the new cinematic
chain at cutover).
"""

from .agent import ShotPromptAgent
from .descriptor import DESCRIPTOR
from .evaluator import ShotPromptEvaluator
from .schema import (
    ShotPromptAgentInput,
    ShotPromptItem,
    ShotPromptOutput,
)

__all__ = [
    "ShotPromptAgent",
    "ShotPromptAgentInput",
    "ShotPromptItem",
    "ShotPromptOutput",
    "ShotPromptEvaluator",
    "DESCRIPTOR",
]
