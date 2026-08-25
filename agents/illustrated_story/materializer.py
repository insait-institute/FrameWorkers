"""IllustratedStory materializer — register the narrator VOICE spec artifact.

WHY this exists (the principle): the illustrated-storytelling BRAIN
(IllustratedStoryAgent's LLM) casts the read-aloud narrator voice — it authors
``content.voice`` (optional explicit voice name) + ``content.voice_instructions``
(free-form register-matched TTS direction). That decision is a verbatim-feed
payload for the downstream TTS engine (like a prompt / an image): it must travel
through the typed artifact/path channel and be read back by the consumer's
MATERIALIZER, NOT be re-derived / paraphrased by the downstream narrator step's
LLM.

Ported from the retired ``agents/storybook`` head when StorybookAgent was merged
into IllustratedStoryAgent — the voice-casting craft belongs to the merged head
(the merge originally dropped it; downstream SlideshowNarratorAgent's optional
``narrator_voice`` label had nothing to recall).

This mirrors exactly how ``shot_prompt`` writes each shot's authored video-gen
prompt to a per-shot ``.txt`` artifact that the clip materializer reads off disk
and feeds to the video model verbatim. Here the brain's voice decision rides a
single ``narrator_voice_spec.json`` artifact; the narrator's build_input recalls
it into typed_input and its materializer passes it to ``generate_speech``
untouched.

Responsibility boundary (CLAUDE.md):
  * Reads ONLY the agent's OWN output (``asset_dict["content"]``) — the brain's
    own ``voice`` + ``voice_instructions``. NO upstream / resolved_artifacts
    access.
  * Returns ``list[MediaAsset]`` and does NOT write files to disk — Assistant
    persists them via ``MaterializeContext.persist_binary``.
  * No external service is needed (pure dict -> JSON bytes), so the descriptor
    wires no service_factories for this materializer.

The ``narrator_voice_spec`` sys_id matches the caption the agent's
``build_captions`` registers (scope ``global``), so InputResolver recalls it by
caption into the narrator's optional ``narrator_voice`` label.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from ..descriptor import BaseMaterializer, MediaAsset

if TYPE_CHECKING:
    from ..base_agent import MaterializeContext

logger = logging.getLogger(__name__)

VOICE_SPEC_SYS_ID = "narrator_voice_spec"


class IllustratedStoryMaterializer(BaseMaterializer):
    """Emit ONE ``narrator_voice_spec.json`` MediaAsset carrying the brain's
    voice decision.

    No constructor args / no service — this is a pure dict -> JSON-bytes
    generator.
    """

    async def materialize(
        self,
        ctx: "MaterializeContext",
        asset_dict: dict[str, Any],
    ) -> list[MediaAsset]:
        """Register the brain's chosen narrator voice as a flat JSON artifact.

        System-generated asset id (prefix included):
          Voice spec -- ``narrator_voice_spec``  (scope global via build_captions)

        Returns ``[]`` when the brain authored no ``voice_instructions`` so no
        empty voice spec rides the channel and the narrator falls back to its
        default TTS voice.
        """
        content = asset_dict.get("content", {}) or {}
        voice = str(content.get("voice", "") or "")
        voice_instructions = str(content.get("voice_instructions", "") or "")

        if not voice_instructions:
            logger.info(
                "IllustratedStoryMaterializer: no voice_instructions authored "
                "for %s — skipping narrator_voice_spec artifact",
                ctx.step_id,
            )
            return []

        data = json.dumps(
            {"voice": voice, "voice_instructions": voice_instructions},
            ensure_ascii=False,
        ).encode("utf-8")

        logger.info(
            "IllustratedStoryMaterializer complete for %s (voice=%r, %d-char "
            "instructions)",
            ctx.step_id, voice, len(voice_instructions),
        )
        return [MediaAsset(
            sys_id=VOICE_SPEC_SYS_ID,
            data=data,
            extension="json",
            uri_holder={"asset_id": VOICE_SPEC_SYS_ID, "format": "json"},
        )]
