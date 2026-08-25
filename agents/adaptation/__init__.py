"""AdaptationAgent — the FAITHFUL-ADAPTATION story brain (agents/ framework form).

Adapts an existing literary SOURCE (a pasted scene / chapter, or a named
public-domain work) into a shot-rich cinematic plan (StoryBrainOutput: Meta +
content[title..shots] + metrics). Unlike NarrativeAgent ("brain #1"), which
INVENTS a story from a spark, AdaptationAgent is BOUND TO A SOURCE — it selects
and translates the source's own beats, never invents plot.

This is the agents/ FORM around the verified sub_agents 'adaptation' brain CRAFT
(``sub_agents/adaptation/agent.py``). It mirrors agents/narrative/ exactly,
differing ONLY in the genre system prompt + agent_id + purpose_and_trigger, and
REUSES the shared contract from agents/_shot_craft (schema / evaluator /
descriptor scaffolding). NOT registered in AGENT_REGISTRY — the runtime does
not discover it until integration.
"""
