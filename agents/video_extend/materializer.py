"""Video extend materializer — generates continuation clip via video service.

Extracts the last frame from the source video as the starting frame,
then calls the video generation service in image-to-video mode
with the continuation prompt.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, TYPE_CHECKING

from ..base_agent import DEFAULT_ASSET_RETRIES
from ..descriptor import BaseMaterializer, MediaAsset
from inference.generation.video_generators.service import VideoService

if TYPE_CHECKING:
    from ..base_agent import MaterializeContext
    from .schema import VideoExtendAgentInput

logger = logging.getLogger(__name__)


class VideoExtendMaterializer(BaseMaterializer):
    """Generate video continuation via the video service."""

    def __init__(self, video_service: VideoService) -> None:
        self.svc = video_service

    async def materialize(
        self,
        ctx: "MaterializeContext",
        asset_dict: dict[str, Any],
    ) -> list[MediaAsset]:
        typed_input: VideoExtendAgentInput = ctx.typed_input
        content = asset_dict.get("content", {})
        spec = content.get("extension_spec", {})

        # Local uri_holder — the persisted content JSON has no asset block;
        # ArtifactWriter still needs a dict to stamp uri into for ArtifactRef.
        uri_holder: dict[str, Any] = {}

        # Extract last frame from source video — frame extraction is
        # deterministic (ffmpeg), so a failure is structural, not transient:
        # raise immediately rather than retry.
        last_frame = await self.svc.extract_last_frame(typed_input.source_video_path)
        if not last_frame:
            raise RuntimeError(
                f"VideoExtendMaterializer: could not extract last frame from "
                f"{typed_input.source_video_path}"
            )

        # Generate continuation with partial-resume retry budget for
        # transient gen failures (network / rate-limit / occasional model
        # error). On exhaustion, raise so the outer run loop sees the
        # failure and can rework + retry.
        last_exc: Exception | None = None
        result_bytes: bytes | None = None
        for attempt in range(1, DEFAULT_ASSET_RETRIES + 1):
            try:
                result = await self.svc.generate_clip(
                    shot_id="extend_001",
                    keyframe_images=[last_frame],
                    prompt=spec.get("continuation_prompt", ""),
                    duration_sec=spec.get("target_duration_seconds", 5.0),
                )
                result_bytes = result.bytes if hasattr(result, "bytes") else result
                if result_bytes:
                    break
                last_exc = RuntimeError("generate_clip returned empty bytes")
            except Exception as exc:
                last_exc = exc
            logger.warning(
                "[attempt %d/%d] VideoExtendMaterializer.generate_clip failed: %s",
                attempt, DEFAULT_ASSET_RETRIES, last_exc,
            )

        if not result_bytes:
            raise RuntimeError(
                f"VideoExtendMaterializer.generate_clip failed after "
                f"{DEFAULT_ASSET_RETRIES} attempts: {last_exc}"
            )

        # APPEND the continuation onto the source — the deliverable is the FULL
        # extended video (source + generated tail), not just the tail. Uses the
        # ffmpeg concat FILTER (per-input scale+pad), NOT VideoService.concat_clips
        # (the concat DEMUXER): the source and the ARK-generated tail almost always
        # differ in resolution, and the demuxer silently keeps only the first
        # clip's stream on a mismatch. Fall back to the tail alone if concat fails.
        extended = await asyncio.to_thread(
            self._concat_source_and_tail, typed_input.source_video_path, result_bytes,
        )
        if not extended:
            logger.warning(
                "VideoExtendMaterializer: source+tail concat failed; "
                "returning the generated tail only",
            )
            extended = result_bytes

        return [MediaAsset(
            sys_id="video_extend_output",
            data=extended,
            extension="mp4",
            uri_holder=uri_holder,
        )]

    @staticmethod
    def _concat_source_and_tail(source_path: str, tail_bytes: bytes) -> bytes:
        """ffmpeg concat-FILTER: [source + generated tail] -> one clip.

        Per-input scale+pad to a common 1280x720 canvas (letterbox, no stretch),
        so a source/tail resolution mismatch is handled instead of dropping the
        tail. Tries with audio (a=1); falls back to video-only (a=0) when an
        input lacks an audio stream; returns b'' on failure so the caller keeps
        the tail-only deliverable.
        """
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg or not tail_bytes or not source_path:
            return b""
        _vf = ("scale=1280:720:force_original_aspect_ratio=decrease,"
               "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24")
        with tempfile.TemporaryDirectory(prefix="fw_extend_concat_") as d:
            tail = Path(d) / "tail.mp4"
            out = Path(d) / "out.mp4"
            tail.write_bytes(tail_bytes)
            attempts = [
                # with audio
                (f"[0:v]{_vf}[v0];[1:v]{_vf}[v1];"
                 "[0:a]aresample=async=1[a0];[1:a]aresample=async=1[a1];"
                 "[v0][a0][v1][a1]concat=n=2:v=1:a=1[outv][outa]",
                 ["-map", "[outv]", "-map", "[outa]", "-c:a", "aac", "-b:a", "192k"]),
                # video-only (an input lacks audio)
                (f"[0:v]{_vf}[v0];[1:v]{_vf}[v1];[v0][v1]concat=n=2:v=1:a=0[outv]",
                 ["-map", "[outv]"]),
            ]
            for filter_complex, maps in attempts:
                if out.exists():
                    out.unlink()
                proc = subprocess.run(
                    [ffmpeg, "-y", "-i", source_path, "-i", str(tail),
                     "-filter_complex", filter_complex, *maps,
                     "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                    capture_output=True,
                )
                if proc.returncode == 0 and out.exists() and out.stat().st_size > 0:
                    return out.read_bytes()
        return b""
