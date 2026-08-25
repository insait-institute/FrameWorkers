"""Input-label names for ClipAgent (the dict keys ``build_input`` reads).

Kept in a tiny module so the descriptor, schema, and any test reference the
SAME string constants (no stray literal typos that silently break resolution).

The new cinematic chain is:
    7 story BRAINS -> keyframe_sheet -> shot_prompt -> clip

ClipAgent (this package) is the terminal video stage. It consumes:
  * ``shot_prompts``       — the upstream shot_prompt stage's per-shot prompt
                             .txt FILES (COLLECTION; one file per shot, sys_id
                             ``shot_prompt_{shot_id}``, scope ``shot:{shot_id}``).
                             These ride the FILE/PATH channel: the MATERIALIZER
                             reads each prompt off disk verbatim — the LLM never
                             touches the prompt text.
  * ``storyboard_sheets``  — the per-shot multi-panel storyboard SHEET image
                             artifacts (sys_id ``img_{shot_id}_storyboard``,
                             scope ``shot:{shot_id}``) produced by keyframe_sheet.
  * ``keyframes``          — the keyframe_sheet planning JSON (loose-in JSON
                             text) — shot list / durations / panel structure.
"""

from __future__ import annotations

INPUT_LABEL_SHOT_PROMPTS = "shot_prompts"
INPUT_LABEL_STORYBOARD_SHEETS = "storyboard_sheets"
INPUT_LABEL_KEYFRAMES = "keyframes"
