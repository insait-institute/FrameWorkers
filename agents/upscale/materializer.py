"""Upscale materializer — video super-resolution via the upscale service.

Reads the source video from the PATH channel (``ctx.typed_input.
source_video_path``), loads the bytes, calls the upscale service at the
LLM-chosen target resolution, and emits the HD mp4 as a standalone artifact.
The upscale service grafts the SOURCE audio back 1:1, so Seedance native
foley / lip-synced dialogue survives the super-res pass.
"""

from __future__ import annotations

import logging
import os
from typing import Any, TYPE_CHECKING

from ..base_agent import DEFAULT_ASSET_RETRIES
from ..descriptor import BaseMaterializer, MediaAsset
from inference.generation.upscale_generators.service import UpscaleService

if TYPE_CHECKING:
    from ..base_agent import MaterializeContext
    from .schema import UpscaleAgentInput

logger = logging.getLogger(__name__)


class UpscaleMaterializer(BaseMaterializer):
    """Super-resolve the source video via the upscale service."""

    def __init__(self, upscale_service: UpscaleService) -> None:
        self.svc = upscale_service

    async def materialize(
        self,
        ctx: "MaterializeContext",
        asset_dict: dict[str, Any],
    ) -> list[MediaAsset]:
        typed_input: UpscaleAgentInput = ctx.typed_input
        content = asset_dict.get("content", {})
        spec = content.get("upscale_spec", {})
        # ``FW_UPSCALE_TARGET`` is an OPERATOR override (batch / cost / final-
        # deliverable pin) that WINS over the LLM-chosen target_resolution.
        # Re-absorbed from sub_agents/upscale/agent.py:115 — there it was an env
        # FALLBACK (explicit script arg > env > default); here it OVERRIDES,
        # because the "explicit" target is now the LLM's choice, not a human's,
        # so a human operator's env must trump it. Empty env → use the LLM spec.
        target = (
            os.getenv("FW_UPSCALE_TARGET", "").strip()
            or spec.get("target_resolution")
            or "1080p"
        ).strip().lower()

        # Local uri_holder — Pattern B. The persisted content JSON has no
        # asset block; the upscaled mp4 is a standalone artifact under
        # sys_id ``upscale_output`` discovered via caption-based routing.
        uri_holder: dict[str, Any] = {}

        # Read the source video from the PATH channel — a binary payload the
        # LLM never sees. Missing / unreadable path is structural (not a
        # transient gen error): raise immediately with a clear message.
        src_path = (typed_input.source_video_path or "").strip()
        if not src_path or not os.path.isfile(src_path):
            raise RuntimeError(
                f"UpscaleMaterializer: source video path is missing or "
                f"unreadable: {src_path!r} — the upscale stage needs an "
                f"existing video file on disk (recalled via the source_video "
                f"label) to super-resolve."
            )
        video_bytes = await _read_bytes(src_path)

        # Upscale with partial-resume retry budget for transient backend
        # failures (network / server still loading / occasional model
        # error). On exhaustion, raise so the outer run loop sees the
        # failure and can rework + retry.
        last_exc: Exception | None = None
        result_bytes: bytes | None = None
        for attempt in range(1, DEFAULT_ASSET_RETRIES + 1):
            try:
                result_bytes = await self.svc.upscale(
                    video_bytes,
                    target_resolution=target,
                )
                if result_bytes:
                    break
                last_exc = RuntimeError("upscale returned empty bytes")
            except Exception as exc:
                last_exc = exc
            logger.warning(
                "[attempt %d/%d] UpscaleMaterializer.upscale failed: %s",
                attempt, DEFAULT_ASSET_RETRIES, last_exc,
            )

        if not result_bytes:
            raise RuntimeError(
                f"UpscaleMaterializer.upscale failed after "
                f"{DEFAULT_ASSET_RETRIES} attempts: {last_exc}"
            )

        return [MediaAsset(
            sys_id="upscale_output",
            data=result_bytes,
            extension="mp4",
            uri_holder=uri_holder,
        )]


async def _read_bytes(path: str) -> bytes:
    import asyncio

    return await asyncio.to_thread(lambda: open(path, "rb").read())
