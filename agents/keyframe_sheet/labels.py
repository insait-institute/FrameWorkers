"""Consumer-declared input label names for KeyframeSheetAgent.

Single source of truth shared by descriptor, materializer, and evaluator
within this package. Each label corresponds to a ``[label_name]`` header in
``descriptor.input_needs_description`` and is used as the dict key in the
``resolved_artifacts`` dict that ``descriptor.build_input`` receives.

Mirrors ``agents/keyframe/labels.py`` (the OLD 3-layer model) — same four
reference labels — but the primary upstream is a story BRAIN output
(``StoryBrainOutput``) rather than a screenplay, so the primary label is
``story`` instead of ``screenplay``.
"""

INPUT_LABEL_STORY = "story"
INPUT_LABEL_CHARACTER_REFERENCE = "character_reference"
INPUT_LABEL_LOCATION_REFERENCE = "location_reference"
INPUT_LABEL_PROP_REFERENCE = "prop_reference"
INPUT_LABEL_STYLE_REFERENCE = "style_reference"
