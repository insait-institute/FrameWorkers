"""PSA / explainer brain — a StoryAgent sibling for non-narrative public-service
& science-education shorts (健康科普 / 安全教育 / 公益宣传).

Same ``StoryOutput`` contract as StoryAgent / TravelogueAgent so the downstream
KeyframeAgent + ShotPromptAgent + VideoAgent stay agnostic to which brain
produced the plan. The difference is purely in the SYSTEM PROMPT: a grounded,
message-first didactic plan instead of an invented dramatic arc.
"""
