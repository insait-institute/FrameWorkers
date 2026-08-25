"""AdvertisementAgent — the shot-rich ADVERTISEMENT / PROMO brain (agents/ framework form).

Grows a natural-language ad / promo brief (product / brand / organization +
value proposition + tone + desired CTA + assets) into a rich shot / panel
cinematic plan (StoryBrainOutput: Meta + content[title..shots] + metrics),
grounded to the REAL product / logo / people in the supplied references.

This is a sibling of NarrativeAgent ("brain #1"): it reuses the SHARED story
contract (StoryBrainInput / StoryBrainOutput), the shared StoryBrainEvaluator,
and the shared make_brain_descriptor scaffolding from ``agents._shot_craft``;
only the genre CRAFT (system prompt) + agent_id + routing copy differ. It is
the agents/ FORM around the verified ``sub_agents/advertisement`` brain CRAFT.
NOT registered in AGENT_REGISTRY — the runtime does not discover it until
integration.
"""
