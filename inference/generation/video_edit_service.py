"""Video editing service — video style transfer.

Provides the inference backend for StyleTransferAgent.

- ``MockVideoEditService``: returns placeholder MP4 bytes (no credits).
- ``FalVideoEditService``: calls fal.ai's creative / style-transfer endpoint.

The ``select_video_edit_service()`` helper in ``__init__.py`` picks the
backend based on ``FW_USE_REAL_MEDIA_GEN``. (The old inpaint / depth-estimation /
object-tracking methods were removed with the retired InpaintAgent — style
transfer is the only video-edit operation in use.)
"""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

from ._mock_data import MOCK_MP4_HEADER
from .fal_helpers import (
    LazyHttpxClientMixin,
    extract_fal_media_url,
    fal_subscribe,
    http_download_bytes,
)

logger = logging.getLogger(__name__)


class VideoEditService:
    """Abstract video editing service."""

    async def style_transfer(
        self,
        *,
        video_path: str,
        prompt: str,
        strength: float = 0.7,
        preserve_motion: bool = True,
        reference_path: str | None = None,
    ) -> bytes:
        raise NotImplementedError


class MockVideoEditService(VideoEditService):
    """Mock video edit service that returns placeholder MP4 bytes."""

    async def style_transfer(self, *, video_path, prompt, strength=0.7, preserve_motion=True, reference_path=None):
        logger.info("[MockVideoEdit] Placeholder style transfer: %.60s (strength=%.2f)", prompt, strength)
        return MOCK_MP4_HEADER


class FalVideoEditService(VideoEditService, LazyHttpxClientMixin):
    """Video style transfer backed by fal.ai.

    Environment variables:
      FAL_API_KEY            — required
      FAL_VIDEO_STYLE_MODEL  — model for style transfer (default: fal-ai/creative-video)
    """

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 300.0,
    ) -> None:
        self._api_key = api_key or os.getenv("FAL_API_KEY", "")
        self.timeout = timeout
        self._http: httpx.AsyncClient | None = None
        self._style_model = os.getenv("FAL_VIDEO_STYLE_MODEL", "").strip()

    async def _upload_file(self, path: str) -> str:
        """Upload a file to fal.ai and return a hosted URL."""
        import asyncio, os
        import fal_client
        previous_key = os.getenv("FAL_KEY")
        if self._api_key:
            os.environ["FAL_KEY"] = self._api_key
        try:
            url = await asyncio.to_thread(fal_client.upload_file, path)
            return url
        finally:
            if previous_key is None:
                os.environ.pop("FAL_KEY", None)
            else:
                os.environ["FAL_KEY"] = previous_key

    async def style_transfer(
        self,
        *,
        video_path: str,
        prompt: str,
        strength: float = 0.7,
        preserve_motion: bool = True,
        reference_path: str | None = None,
    ) -> bytes:
        logger.info("[fal.ai] Style transfer: model=%s, prompt=%.60s", self._style_model, prompt)

        arguments: dict[str, Any] = {
            "prompt": prompt,
            "video_url": await self._upload_file(video_path),
            "strength": strength,
        }
        if reference_path and os.path.isfile(reference_path):
            arguments["reference_image_url"] = await self._upload_file(reference_path)

        result = await fal_subscribe(self._api_key, self._style_model, arguments)
        video_url = extract_fal_media_url(result, media_type="video")
        video_bytes = await http_download_bytes(self.http, video_url)
        logger.info("[fal.ai] Style transfer complete: %d bytes", len(video_bytes))
        return video_bytes
