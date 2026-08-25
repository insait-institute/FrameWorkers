"""ExplainerAgent — the GROUNDED-EXPLAINER 'explainer' brain (agents/ framework form).

Structures a grounded creative brief (信息播报 / 知识科普) into a shot-rich,
narration-driven plan (StoryBrainOutput: Meta + content[title..shots] + metrics).
It explains ONE thing clearly and truthfully and invents nothing — facts come
from the brief, not the model's memory.

This is the agents/ FORM around the verified sub_agents 'explainer' brain CRAFT
(``sub_agents/explainer/agent.py``); it mirrors brain #1 (agents/narrative/),
differing ONLY in the genre system prompt + agent_id + purpose_and_trigger, and
reuses the shared StoryBrainInput / StoryBrainOutput contract + StoryBrainEvaluator
+ make_brain_descriptor. NOT registered in AGENT_REGISTRY — the runtime does not
discover it until integration.
"""
