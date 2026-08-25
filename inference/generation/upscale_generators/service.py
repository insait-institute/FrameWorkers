"""Reusable video super-resolution (upscale) backend services for agents.

Ported from ``sub_agents/upscale/agent.py`` (the craft) into the
``inference.generation`` service pattern so the ``agents/`` framework can call
it via ``service_factories`` + ``select_upscale_service()`` — exactly like
``video_generators/service.py``. This module does NOT import sub_agents; the
logic is copied + restructured around a service class.

The upscaler returns VIDEO-ONLY frames (the SeedVR2 CLI's opencv writer emits
mpeg4 with NO audio). ``upscale()`` grafts the SOURCE audio back 1:1 + normalizes
to h264 via ffmpeg (``_mux_audio_h264``) — the upscale only touches pixels, so
source audio maps frame-for-frame, and Seedance foley / lip-synced dialogue is
load-bearing (do NOT lose it).

Backends (``FW_UPSCALE_BACKEND``):
  - ``seedvr_selfhost`` (DEFAULT): POST base64 mp4 → ``$SEEDVR_ENDPOINT_URL/upscale``
    → base64 mp4, mirroring the self-hosted Hunyuan pattern. Zero per-call cost.
  - ``fal_seedvr``: ``fal-ai/seedvr/upscale/video`` — zero-deploy, $/megapixel.
  - ``fal_topaz``: ``fal-ai/topaz/upscale/video`` — commercial, $/s.

HTTP contract the self-host server must honor (mirrors Hunyuan ``/i2v``)::

    GET  /health             -> {"ok": true}    # false until model loaded
    POST /upscale  request:  {"video_b64": "<base64 mp4>",
                              "target_resolution": "1080p",  # 480p|720p|1080p|2k|4k
                              "seed": 0}
                   response: {"video_b64": "<base64 mp4>",
                              "width": 1920, "height": 1080,
                              "fps": 30, "elapsed_sec": 123.4}
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx

from .._mock_data import MOCK_MP4_HEADER

logger = logging.getLogger(__name__)

# 16:9 pixel dims per target label. The pipeline is 16:9 throughout; these feed
# the upscale request's target resolution.
_RES_DIMS_16x9: dict[str, tuple[int, int]] = {
    "480p": (854, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "2k": (2560, 1440),
    "4k": (3840, 2160),
}

VALID_TARGET_RESOLUTIONS: frozenset[str] = frozenset(_RES_DIMS_16x9.keys())


def resolution_to_dims(target: str, ratio: str = "16:9") -> tuple[int, int]:
    """Map a target label (``480p``/``720p``/``1080p``/``2k``/``4k``) → (w, h).

    Only 16:9 is tabulated (the pipeline's only ratio). Unknown labels fall back
    to 1080p rather than raising, so a typo degrades gracefully.
    """
    if ratio != "16:9":
        raise ValueError(f"resolution_to_dims only knows 16:9 (got {ratio!r})")
    return _RES_DIMS_16x9.get(target.strip().lower(), _RES_DIMS_16x9["1080p"])


async def _has_audio(path: Path) -> bool:
    proc = await asyncio.to_thread(
        subprocess.run,
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    return "audio" in (proc.stdout or "")


async def _mux_audio_h264(upscaled_video: Path, source: Path, out_path: Path) -> None:
    """Re-encode the upscaled (video-only) clip to h264 and graft the source's
    ORIGINAL audio back (1:1 — upscale doesn't change frame count/timing). If the
    source has no audio track, just normalize the video to h264.

    Ported verbatim from sub_agents/upscale/agent.py — load-bearing for keeping
    Seedance native foley / lip-synced dialogue through the upscale stage.
    """
    if not shutil.which("ffmpeg"):
        raise RuntimeError("[upscale] ffmpeg required to mux audio into the upscaled clip")
    has_audio = await _has_audio(source)
    cmd = ["ffmpeg", "-y", "-i", str(upscaled_video)]
    if has_audio:
        cmd += ["-i", str(source)]
    cmd += ["-map", "0:v:0"]
    if has_audio:
        cmd += ["-map", "1:a:0", "-c:a", "copy"]
    cmd += ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out_path)]
    proc = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"[upscale] audio mux / h264 normalize failed: {(proc.stderr or '')[-400:]}"
        )


class UpscaleService:
    """Abstract video super-resolution service.

    Concrete backends implement ``_upscale_video_only`` (return the raw
    upscaled video bytes, audio-free). The base ``upscale`` orchestrates
    grafting the source audio back via ffmpeg so every backend returns an
    mp4 WITH the source audio preserved.
    """

    async def upscale(
        self,
        video_bytes: bytes,
        *,
        target_resolution: str = "1080p",
        seed: int = 0,
    ) -> bytes:
        """Upscale one video → HD mp4 bytes WITH the source audio grafted back.

        Writes the input to a temp file (backends + ffmpeg want a path), runs
        the backend (video-only output), then re-muxes the SOURCE audio back +
        normalizes to h264. Raises on backend / ffmpeg failure — the caller
        (materializer) decides whether a failed upscale is fatal.
        """
        target = (target_resolution or "1080p").strip().lower()
        with tempfile.TemporaryDirectory(prefix="fw_upscale_") as tmp_dir:
            tmp = Path(tmp_dir)
            src = tmp / "source.mp4"
            src.write_bytes(video_bytes)

            raw_out, meta = await self._upscale_video_only(
                video_bytes, src, target_resolution=target, seed=seed,
            )

            raw_path = tmp / "rawupscaled.mp4"
            raw_path.write_bytes(raw_out)
            out_path = tmp / "out.mp4"
            await _mux_audio_h264(raw_path, src, out_path)

            dims = ""
            if meta.get("width") and meta.get("height"):
                dims = f" {meta['width']}x{meta['height']}"
            out_bytes = out_path.read_bytes()
            logger.info(
                "[upscale] OK · %s%s (%.2f MB out)",
                target, dims, len(out_bytes) / 1e6,
            )
            return out_bytes

    async def _upscale_video_only(
        self,
        video_bytes: bytes,
        src_path: Path,
        *,
        target_resolution: str,
        seed: int,
    ) -> tuple[bytes, dict[str, Any]]:
        raise NotImplementedError(
            "UpscaleService._upscale_video_only() must be overridden by a backend."
        )


class MockUpscaleService(UpscaleService):
    """Mock backend that returns minimal placeholder MP4 bytes (no API spend).

    Mirrors ``MockVideoService``: returns ``MOCK_MP4_HEADER`` directly from
    ``upscale`` (bypassing ffmpeg mux entirely so the mock works in
    environments without ffmpeg). The placeholder is decoder-valid enough
    that downstream "is this mp4?" checks pass.
    """

    async def upscale(
        self,
        video_bytes: bytes,
        *,
        target_resolution: str = "1080p",
        seed: int = 0,
    ) -> bytes:
        logger.info(
            "[MockUpscaleService] placeholder upscale → %s (%d bytes in)",
            (target_resolution or "1080p").strip().lower(),
            len(video_bytes or b""),
        )
        return MOCK_MP4_HEADER


class SeedVRSelfHostUpscaleService(UpscaleService):
    """POST base64 mp4 → self-hosted SeedVR2 FastAPI ``/upscale`` → base64 mp4.

    Mirrors ``HunyuanVideoService``: long read timeout (server runs the model
    GPU-resident and serializes requests), base64 in/out. ``SEEDVR_ENDPOINT_URL``
    is e.g. ``http://gpu-node:9300``.
    """

    def __init__(
        self,
        endpoint_url: str | None = None,
        *,
        timeout: float = 7200.0,
    ) -> None:
        self.endpoint = (
            endpoint_url or os.environ.get("SEEDVR_ENDPOINT_URL", "")
        ).strip().rstrip("/")
        self.timeout = timeout

    async def _upscale_video_only(
        self,
        video_bytes: bytes,
        src_path: Path,
        *,
        target_resolution: str,
        seed: int,
    ) -> tuple[bytes, dict[str, Any]]:
        if not self.endpoint:
            raise RuntimeError(
                "SEEDVR_ENDPOINT_URL is required for the seedvr_selfhost backend. "
                "Set it to the FastAPI endpoint of your running SeedVR2 server, "
                "e.g. http://gpu-node:9300 (see this module's docstring for the "
                "POST /upscale contract the server must honor)."
            )

        body = {
            "video_b64": base64.b64encode(video_bytes).decode("ascii"),
            "target_resolution": target_resolution,
            "seed": int(seed),
        }

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, read=self.timeout)
        ) as client:
            try:
                h = await client.get(f"{self.endpoint}/health", timeout=10.0)
                if h.status_code == 200 and not (h.json() or {}).get("ok", False):
                    raise RuntimeError(
                        f"[upscale] SeedVR2 server {self.endpoint} reports not-ready "
                        f"(model still loading?) — retry once /health returns ok:true"
                    )
            except httpx.HTTPError:
                # No /health (or unreachable) — fall through and let /upscale
                # surface the real error rather than masking it as health.
                pass

            resp = await client.post(f"{self.endpoint}/upscale", json=body)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"[upscale] SeedVR2 /upscale HTTP {resp.status_code}: {resp.text[:800]}"
                )
            data = resp.json()

        if not data.get("video_b64"):
            raise RuntimeError(f"[upscale] SeedVR2 response missing video_b64: {data!r}")
        return base64.b64decode(data["video_b64"]), data
