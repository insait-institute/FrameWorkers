"""Consumer-declared input label names for VoiceoverAgent (cine post-render VO)."""

from __future__ import annotations

# The shot-rich story plan (a brain's StoryBrainOutput) — VoiceoverAgent reads
# each shot's authored VO (notes prefixed ``VO:``), the spoken language, the
# genre/tone (for the narrator voice direction) and the PLANNED per-shot
# durations (the condense budget). Loose-in: read as raw JSON text.
INPUT_LABEL_STORY = "story"

# The rendered per-shot video clips (the cinematic chain's ``clip_{shot_id}``
# mp4s). The materializer ffprobes each for its ACTUAL duration so the VO is
# placed on the real assembled timeline (planned durations are only the LLM's
# condense budget; placement uses the rendered truth). Optional/collection —
# absent → fall back to the story's planned durations.
INPUT_LABEL_SHOT_CLIPS = "shot_clips"
