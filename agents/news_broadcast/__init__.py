"""NewsBroadcastAgent — the NEWS-BROADCAST 'news' brain (agents/ framework form).

Structures a natural-language news brief into a grounded shot / panel bulletin
plan (StoryBrainOutput: Meta + content[title..shots] + metrics): ONE virtual
anchor, generic brand-free studio + B-roll, a narrator VO line per beat, every
frame text-free. This is the agents/ FORM around the verified sub_agents
'news_broadcast' brain CRAFT; it mirrors NarrativeAgent (brain #1) and REUSES
the shared contract (agents._shot_craft) WITHOUT re-declaring schema /
evaluator. NOT registered in AGENT_REGISTRY — the runtime does not discover it
until integration.
"""
