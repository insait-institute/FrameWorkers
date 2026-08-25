"""TravelogueAgent — the OBSERVATIONAL (tour / vignette) story brain (agents/ form).

Grows a natural-language subject brief (a place / process / object / atmosphere /
concept) into a rich shot / panel cinematic plan (StoryBrainOutput: Meta +
content[title..shots] + metrics) — but as a TOUR, not a narrative arc. This is the
agents/ FORM around the verified ``sub_agents/travelogue/`` brain CRAFT; it follows
"brain #1" (agents/narrative/) and REUSES the shared contract from
``agents/_shot_craft`` (schema / evaluator / descriptor scaffolding) without
re-declaring it. NOT registered in AGENT_REGISTRY — the runtime does not discover it.
"""
