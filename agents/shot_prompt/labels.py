"""Consumer-declared input label names for ShotPromptAgent.

Single source of truth shared by descriptor and (potentially) the agent within
this package. Each label corresponds to a ``[label_name]`` header in
``descriptor.input_needs_description`` and is the dict key in the
``resolved_artifacts`` dict that ``descriptor.build_input`` receives.

ShotPromptAgent is a MID-pipeline step in the cinematic chain
(story BRAIN -> keyframe_sheet -> shot_prompt -> clip). Its upstreams are the
shot-rich story plan and the keyframe-sheet package (anchors + per-shot
storyboard sheets). It MUST NOT declare ``creative_brief`` — that is a
pipeline-entry label consumed only by the story brains; declaring it here
would let the planner mis-route the raw brief to a mid-pipeline crafter.
"""

INPUT_LABEL_STORY = "story"
INPUT_LABEL_KEYFRAMES = "keyframes"
INPUT_LABEL_STORYBOARD_SHEETS = "storyboard_sheets"
