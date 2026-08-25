"""Shared shot-craft for the integrated (agents/) cinematic chain.

COPIED from sub_agents/ (the verified craft layer) into agents/ so the integrated
chain carries NO import dependency on sub_agents — preserves the agents <-> sub_agents
decoupling (a sub_agents redesign must not break the registered agents).

Holds the bits shared by the story BRAIN family + keyframe + shot_prompt:
  - categories.ShotCategory  (per-panel shot category enum)
  - brain_common.{CATEGORY_LIST, OUTPUT_JSON_ONLY, BRAIN_FIELD_CHECKLIST}
  - story_schema.{StoryBrainInput, StoryContent, StoryBrainMetrics,
    StoryBrainOutput, Character, Location, Prop, StoryboardPanel, ShotIntent}
    — the ONE shared I/O contract all 7 story brains use
  - brain_evaluator.StoryBrainEvaluator  (shared L1 structure + L2 dimensions)
  - brain_descriptor.{build_input, build_captions, make_brain_descriptor}
    — shared descriptor scaffolding (collapses each brain's descriptor to one call)
"""
