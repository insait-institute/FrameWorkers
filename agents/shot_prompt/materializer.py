"""ShotPrompt materializer — write each shot's authored video-gen prompt to a
per-shot ``.txt`` FILE so it rides the FILE/PATH artifact channel into the clip
stage (recalled by caption, read from disk by ClipMaterializer), instead of
being re-emitted by the downstream ClipAgent LLM.

WHY this exists (the principle): the Seedance video-API prompt is a verbatim-feed
payload (like an image) — it must travel through the typed path/artifact channel
and be read back from a file by the consumer's MATERIALIZER, NOT be paraphrased /
re-copied by the consumer's LLM. This mirrors exactly how ``storyboard_sheets``
already ride ``ImageReferenceEntry.path`` into the clip materializer.

Responsibility boundary (CLAUDE.md):
  * Reads ONLY the agent's OWN output (``asset_dict``) — the per-shot list of
    items, each carrying ``shot_id`` + ``text_prompt`` (the author's record).
    Reading the agent's own asset_dict is allowed (it is not an upstream
    payload). NO upstream / resolved_artifacts access.
  * Returns ``list[MediaAsset]`` and does NOT write files to disk — Assistant
    persists them via ``MaterializeContext.persist_binary``.
  * No external service is needed (pure text → bytes), so the descriptor wires
    no service_factories for this materializer.

The ``shot_prompt_{shot_id}`` sys_id matches the per-shot caption the agent's
``build_captions`` already registers (scope ``shot:sh_NNN``), so InputResolver
recalls each .txt by caption and the clip materializer pairs it to its shot by
scope.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ..descriptor import BaseMaterializer, MediaAsset

if TYPE_CHECKING:
    from ..base_agent import MaterializeContext

logger = logging.getLogger(__name__)


class ShotPromptMaterializer(BaseMaterializer):
    """Emit one ``shot_prompt_{shot_id}.txt`` MediaAsset per shot.

    No constructor args / no service — this is a pure text → bytes generator.
    """

    async def materialize(
        self,
        ctx: "MaterializeContext",
        asset_dict: dict[str, Any],
    ) -> list[MediaAsset]:
        """Write each shot's authored ``text_prompt`` to a per-shot .txt asset.

        System-generated asset ids (prefix included):
          Shot prompt -- ``shot_prompt_{shot_id}``  e.g. ``shot_prompt_sh_001``
                         (scope shot:… via build_captions)
        """
        content = asset_dict.get("content", []) or []
        pending: list[MediaAsset] = []

        for item in content:
            if not isinstance(item, dict):
                continue
            shot_id = str(item.get("shot_id", "") or "").strip()
            text_prompt = str(item.get("text_prompt", "") or "")
            if not shot_id or not text_prompt:
                continue
            sys_id = f"shot_prompt_{shot_id}"
            pending.append(MediaAsset(
                sys_id=sys_id,
                data=text_prompt.encode("utf-8"),
                extension="txt",
                uri_holder={"asset_id": sys_id, "format": "txt"},
            ))

        logger.info(
            "ShotPromptMaterializer complete for %s (%d prompt file(s))",
            ctx.step_id, len(pending),
        )
        return pending
