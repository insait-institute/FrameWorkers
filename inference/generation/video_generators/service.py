"""Reusable video backend services for agents."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx

from .._mock_data import MOCK_MP4_HEADER
from ..fal_helpers import (
    LazyHttpxClientMixin,
    ensure_fal_runtime_env_loaded,
    extract_fal_media_url,
    fal_subscribe,
    http_download_bytes,
    require_fal_model_var,
)
from ..wavespeed_predict import (
    wavespeed_download_video,
    wavespeed_poll_until_done,
    wavespeed_submit_image_to_video,
    wavespeed_submit_text_to_video,
)
from .types import ShotSemanticContext, VideoClipResult

logger = logging.getLogger(__name__)

# Keys in the fal API ``arguments`` dict that carry base64 image data URLs.
# Stripped before recording the submitted payload in ``VideoClipResult.resolved_payload``
# so audit logs don't balloon with inline image bytes.
_FAL_IMAGE_PAYLOAD_KEYS: frozenset[str] = frozenset(
    {"image_url", "image_urls", "start_image_url", "end_image_url", "tail_image_url"}
)


class VideoService:
    """Abstract video generation service.

    Concrete implementations accept either:

    * ``semantic_context``: a ``ShotSemanticContext`` describing the shot
      in model-neutral language. The service is responsible for turning
      it into a backend-specific text prompt and structured payload.
    * ``prompt``: a pre-composed text prompt string (legacy / direct
      path, used by callers that don't go through ``ShotSemanticContext``
      — e.g. the UniVA video materializer and the smoke scripts).

    When both are provided, ``semantic_context`` takes precedence.
    """

    async def generate_clip(
        self,
        *,
        shot_id: str,
        keyframe_images: list[bytes],
        prompt: str = "",
        semantic_context: ShotSemanticContext | None = None,
        duration_sec: float = 0.0,
        fps: int = 24,
        width: int = 1024,
        height: int = 576,
        **kwargs: Any,
    ) -> VideoClipResult:
        raise NotImplementedError(
            "VideoService.generate_clip() must be overridden by a concrete backend."
        )

    async def assemble_scene(
        self,
        *,
        scene_id: str,
        clip_bytes_list: list[bytes],
        transitions: list[dict[str, Any]],
    ) -> bytes:
        return await self._concat_mp4_segments(
            clip_bytes_list,
            label=f"scene:{scene_id}",
        )

    async def assemble_final(
        self,
        *,
        scene_bytes_list: list[bytes],
    ) -> bytes:
        return await self._concat_mp4_segments(
            scene_bytes_list,
            label="final",
        )

    async def extract_last_frame(self, video_path: str) -> bytes:
        """Extract the last frame from a video file as PNG bytes.

        Uses ffmpeg to seek to the last frame and output a single PNG.
        """
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin or not os.path.isfile(video_path):
            logger.warning("extract_last_frame: ffmpeg or video not available")
            return b""

        with tempfile.TemporaryDirectory(prefix="fw_lastframe_") as tmp_dir:
            out_path = Path(tmp_dir) / "last_frame.png"

            def _try(cmd: list[str]) -> bytes | None:
                if out_path.exists():
                    out_path.unlink()
                p = subprocess.run(cmd, capture_output=True, check=False,
                                   text=True, timeout=30)
                if p.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
                    return out_path.read_bytes()
                return None

            # Attempt 1: fast seek-from-end (works for most mp4s).
            data = _try([ffmpeg_bin, "-y", "-sseof", "-0.1", "-i", video_path,
                         "-frames:v", "1", "-update", "1", str(out_path)])
            if data is not None:
                return data

            # Attempt 2: some valid mp4s don't support -sseof (no seekable index
            # from EOF) — seek to (duration - 0.1s) with a forward -ss instead.
            dur = 0.0
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=nw=1:nk=1", video_path],
                capture_output=True, check=False, text=True,
            )
            try:
                dur = float((probe.stdout or "").strip())
            except (ValueError, TypeError):
                dur = 0.0
            if dur > 0.15:
                data = _try([ffmpeg_bin, "-y", "-ss", f"{max(0.0, dur - 0.1):.3f}",
                             "-i", video_path, "-frames:v", "1", "-update", "1",
                             str(out_path)])
                if data is not None:
                    return data

            # Attempt 3: last resort — decode the whole clip and keep the final
            # decoded frame (slow but format-agnostic).
            data = _try([ffmpeg_bin, "-y", "-i", video_path,
                         "-vf", "reverse", "-frames:v", "1", "-update", "1",
                         str(out_path)])
            if data is not None:
                return data

            logger.warning("extract_last_frame failed after fallbacks: %s",
                           (probe.stderr or "").strip()[-160:])
            return b""

    async def clip_segment(
        self, video_path: str, start: float, end: float,
    ) -> bytes:
        """Extract a segment [start, end] from a video file.

        Returns the clipped MP4 bytes.
        """
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin or not os.path.isfile(video_path):
            logger.warning("clip_segment: ffmpeg or video not available")
            return b""

        duration = end - start
        if duration <= 0:
            return b""

        with tempfile.TemporaryDirectory(prefix="fw_clip_") as tmp_dir:
            out_path = Path(tmp_dir) / "clip.mp4"
            proc = subprocess.run(
                [
                    ffmpeg_bin, "-y",
                    # Accurate seek + RE-ENCODE, not stream copy. With
                    # ``-c copy`` the cut can only land on a keyframe, so the
                    # segment's container claims N seconds while decoding
                    # fewer — every clip of a highlight reel came out short
                    # and the concatenation inherited the shortfall (topic-42:
                    # a 56s reel holding 35s of frames). Re-encoding is the
                    # only way a cut is frame-accurate.
                    "-ss", f"{start:.3f}",
                    "-i", video_path,
                    "-t", f"{duration:.3f}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k",
                    "-avoid_negative_ts", "make_zero",
                    "-movflags", "+faststart",
                    str(out_path),
                ],
                capture_output=True, check=False, text=True, timeout=60,
            )
            if proc.returncode == 0 and out_path.exists():
                return out_path.read_bytes()
            logger.warning("clip_segment failed: %s", (proc.stderr or "").strip()[-200:])
            return b""

    async def concat_clips(self, clip_bytes_list: list[bytes]) -> bytes:
        """Concatenate clip bytes into a single MP4."""
        return await self._concat_mp4_segments(clip_bytes_list, label="highlight")

    async def _concat_mp4_segments(self, segments: list[bytes], *, label: str) -> bytes:
        """Concatenate mp4 segments with ffmpeg concat demuxer.

        Falls back to legacy byte-join only when ffmpeg is unavailable or concat
        fails, so callers still receive a non-empty payload.
        """
        non_empty = [seg for seg in segments if isinstance(seg, (bytes, bytearray)) and seg]
        if not non_empty:
            return b""
        if len(non_empty) == 1:
            return bytes(non_empty[0])

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            logger.warning(
                "[VideoService] ffmpeg not found; fallback to byte-join for %s",
                label,
            )
            return b"".join(non_empty)

        try:
            return await asyncio.to_thread(
                self._concat_mp4_segments_sync,
                ffmpeg_bin,
                [bytes(seg) for seg in non_empty],
                label,
            )
        except Exception as exc:
            logger.warning(
                "[VideoService] ffmpeg concat failed for %s; fallback to byte-join: %s",
                label,
                exc,
            )
            return b"".join(non_empty)

    @staticmethod
    def _concat_mp4_segments_sync(ffmpeg_bin: str, segments: list[bytes], label: str) -> bytes:
        with tempfile.TemporaryDirectory(prefix="fw_video_concat_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            parts_file = tmp_path / "parts.txt"
            out_file = tmp_path / "out.mp4"

            lines: list[str] = []
            for idx, payload in enumerate(segments):
                clip_path = tmp_path / f"part_{idx:04d}.mp4"
                clip_path.write_bytes(payload)
                lines.append(f"file '{clip_path.as_posix()}'")
            parts_file.write_text("\n".join(lines), encoding="utf-8")

            # Verified, not trusted: fed heterogeneous streams the concat
            # demuxer exits 0 and writes a file whose LATER segments decode to
            # nothing (topic-42's pack: a 54s container holding 26s of frames).
            # ffprobe must be found, not guessed: a wrong path returns "" for
            # every probe, which reads as "0s expected" and silently disables
            # the very verification this block exists to perform.
            probe_bin = shutil.which("ffprobe")
            if not probe_bin:
                sibling = Path(ffmpeg_bin).with_name("ffprobe")
                probe_bin = str(sibling) if sibling.exists() else ""

            def _probe(args: list[str], path: str) -> str:
                if not probe_bin:
                    return ""
                return subprocess.run([probe_bin, "-v", "error"] + args + [path],
                                      capture_output=True, text=True).stdout.strip()

            def _dur(path: str) -> float:
                try:
                    return float(_probe(["-show_entries", "format=duration",
                                         "-of", "csv=p=0"], path) or 0)
                except ValueError:
                    return 0.0

            def _decodable_sec(path: str) -> float:
                out = _probe(["-select_streams", "v:0", "-count_frames",
                              "-show_entries", "stream=r_frame_rate,nb_read_frames",
                              "-of", "csv=p=0"], path)
                try:
                    rate, nframes = out.split(",")[:2]
                    num, den = rate.split("/")
                    fps = float(num) / float(den or 1)
                    return int(nframes) / fps if fps else 0.0
                except Exception:
                    return 0.0

            def _has_audio(path: str) -> bool:
                return bool(_probe(["-select_streams", "a:0", "-show_entries",
                                    "stream=index", "-of", "csv=p=0"], path))

            def _v_shape(path: str) -> dict[str, str]:
                """Codec + geometry + rate — everything -c copy needs equal.
                Parsed by KEY: ffprobe emits csv fields in its own struct
                order, not the order they were asked for."""
                raw = _probe(["-select_streams", "v:0", "-show_entries",
                              "stream=codec_name,width,height,r_frame_rate,pix_fmt",
                              "-of", "default=noprint_wrappers=1"], path)
                out: dict[str, str] = {}
                for line in raw.splitlines():
                    key, _, value = line.partition("=")
                    out[key.strip()] = value.strip()
                return out

            part_paths = [
                str(tmp_path / f"part_{i:04d}.mp4") for i in range(len(segments))
            ]
            part_durations = [_dur(p) for p in part_paths]
            part_has_audio = [_has_audio(p) for p in part_paths]
            expected_total = sum(part_durations)

            # Attempt 1: -c copy (zero quality loss) — but ONLY when every part
            # already shares one stream shape. Asking the demuxer to copy
            # mismatched parts does not fail; it writes a file with a plausible
            # container duration and a stream the later parts never reach
            # (topic-42: a 65s container holding 29s of frames from a pack of
            # 1080p29.97 / 720p25 / vertical sources). Checking the precondition
            # is deterministic; inferring the breakage afterwards is not.
            part_shapes = [_v_shape(p) for p in part_paths]
            shapes = {tuple(sorted(s.items())) for s in part_shapes}
            uniform = len(shapes) == 1 and len(set(part_has_audio)) == 1
            if not uniform:
                logger.info(
                    "[VideoService] %s: %d distinct stream shape(s) across %d "
                    "parts — skipping -c copy, joining through the concat filter",
                    label, len(shapes), len(part_paths),
                )
                proc = None
            else:
                proc = subprocess.run(
                    [
                        ffmpeg_bin, "-y",
                        "-f", "concat", "-safe", "0",
                        "-i", str(parts_file),
                        "-c", "copy",
                        str(out_file),
                    ],
                    capture_output=True, text=True,
                )

            # Attempt 2: Hunyuan-I2V occasionally returns shots at different
            # 720p preset dims (1280×704 vs 1248×704 vs 1136×704) when input
            # keyframes have varying aspect ratios. -c copy fails on dim
            # mismatch. Re-encode with scale+pad to a fixed 1280×720 canvas:
            # the smaller-dim shots get letterboxed, no shot is stretched.
            copy_ok = proc is not None and proc.returncode == 0 and out_file.exists()
            if copy_ok and expected_total > 0:
                # Both halves matter: the frames must be THERE (decodable), and
                # the timeline must not be stretched. A demuxer join can leave
                # a container claiming twice the real running time, which every
                # downstream ffprobe / player then believes.
                got = _decodable_sec(str(out_file))
                container = _dur(str(out_file))
                if got < expected_total * 0.9 or container > expected_total * 1.1:
                    logger.warning(
                        "[VideoService] concat -c copy produced a BROKEN stream for "
                        "%s (%.1fs decodable, %.1fs container, vs %.1fs of input) "
                        "— re-encoding through the concat filter",
                        label, got, container, expected_total,
                    )
                    copy_ok = False
            if not copy_ok:
                # The canvas is the pack's OWN modal geometry, not a fixed
                # 720p box: an HD travel pack must not be downscaled just
                # because one vertical phone clip is in the mix (that clip
                # letterboxes into the canvas instead).
                shape_counts: dict[tuple[int, int], int] = {}
                fps_counts: dict[str, int] = {}
                for shape in part_shapes:
                    try:
                        wh = (int(shape["width"]), int(shape["height"]))
                        shape_counts[wh] = shape_counts.get(wh, 0) + 1
                    except (KeyError, ValueError):
                        pass
                    rate = shape.get("r_frame_rate", "")
                    if rate and rate != "0/0":
                        fps_counts[rate] = fps_counts.get(rate, 0) + 1
                cw, ch = max(
                    shape_counts, key=lambda s: (shape_counts[s], s[0] * s[1])
                ) if shape_counts else (1280, 720)
                # Even dimensions only — yuv420p cannot encode an odd axis.
                cw, ch = cw - cw % 2, ch - ch % 2
                out_fps = max(fps_counts, key=lambda r: fps_counts[r]) if fps_counts else "25"
                logger.info(
                    "[VideoService] concat -c copy unusable for %s; re-encoding "
                    "through the concat FILTER onto a %dx%d @ %s canvas",
                    label, cw, ch, out_fps,
                )
                if out_file.exists():
                    out_file.unlink()
                # The demuxer cannot be rescued by a -vf: with mismatched
                # inputs it still emits only the first stream (7s out of a 38s
                # pack). Heterogeneous input needs the concat FILTER — one
                # decode branch per input, each fitted into the canvas (padded,
                # never stretched, so vertical clips letterbox), fixed fps and
                # square pixels, then joined.
                n_in = len(segments)
                cmd = [ffmpeg_bin, "-y"]
                for path in part_paths:
                    cmd += ["-i", path]
                # ``concat`` requires the same stream layout from every input,
                # and a footage pack mixes clips that carry sound with clips
                # that don't — so a mute input gets a synthesized silent track
                # of its own length. Mapping video only would otherwise drop
                # the sound of the whole reel because ONE source was mute.
                #
                # When NOTHING in the pack has audio, the join stays video-only
                # instead: a fabricated silent track is not neutral downstream —
                # it looks like real audio to every later step, and an ASR model
                # handed pure silence invents speech rather than returning none.
                any_audio = any(part_has_audio)
                branches: list[str] = []
                joins: list[str] = []
                for i in range(n_in):
                    branches.append(
                        f"[{i}:v]scale={cw}:{ch}:force_original_aspect_ratio=decrease,"
                        f"pad={cw}:{ch}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,"
                        f"fps={out_fps},format=yuv420p[v{i}];"
                    )
                    if not any_audio:
                        joins.append(f"[v{i}]")
                        continue
                    if part_has_audio[i]:
                        branches.append(
                            f"[{i}:a]aresample=48000,"
                            f"aformat=sample_fmts=fltp:channel_layouts=stereo[a{i}];"
                        )
                    else:
                        branches.append(
                            f"anullsrc=r=48000:cl=stereo:d={part_durations[i]:.3f},"
                            f"aformat=sample_fmts=fltp[a{i}];"
                        )
                    joins.append(f"[v{i}][a{i}]")
                a_flag = 1 if any_audio else 0
                maps = ["-map", "[outv]"] + (["-map", "[outa]"] if any_audio else [])
                outs = "[outv][outa]" if any_audio else "[outv]"
                proc = subprocess.run(
                    cmd + [
                        "-filter_complex",
                        f"{''.join(branches)}{''.join(joins)}"
                        f"concat=n={n_in}:v=1:a={a_flag}{outs}",
                    ] + maps + [
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                        "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "192k",
                        "-movflags", "+faststart",
                        str(out_file),
                    ],
                    capture_output=True, text=True,
                )
                if proc.returncode != 0 or not out_file.exists():
                    stderr_tail = (proc.stderr or "").strip()[-500:]
                    raise RuntimeError(
                        f"ffmpeg concat (scale+pad re-encode) failed for {label} "
                        f"(code={proc.returncode}): {stderr_tail}"
                    )
                # Same verification as the copy path: the re-encode is the
                # LAST chance to notice that the joined stream is shorter than
                # the parts that went into it.
                if expected_total > 0:
                    got = _decodable_sec(str(out_file))
                    if got < expected_total * 0.9:
                        raise RuntimeError(
                            f"ffmpeg concat re-encode for {label} produced "
                            f"{got:.1f}s of decodable video from "
                            f"{expected_total:.1f}s of input"
                        )

            merged = out_file.read_bytes()
            if not merged:
                raise RuntimeError(f"ffmpeg concat produced empty output for {label}")
            return merged


class MockVideoService(VideoService):
    """Mock backend that returns minimal placeholder MP4 bytes."""

    async def generate_clip(
        self,
        *,
        shot_id: str,
        keyframe_images: list[bytes] | None = None,
        prompt: str = "",
        semantic_context: ShotSemanticContext | None = None,
        duration_sec: float = 0.0,
        fps: int = 24,
        width: int = 1024,
        height: int = 576,
        **kwargs: Any,
    ) -> VideoClipResult:
        logger.info(
            "[MockVideoService] Generating placeholder clip for %s (%.1fs)",
            shot_id,
            duration_sec,
        )
        return VideoClipResult(bytes=MOCK_MP4_HEADER, resolved_prompt=prompt)

    async def assemble_scene(
        self,
        *,
        scene_id: str,
        clip_bytes_list: list[bytes],
        transitions: list[dict[str, Any]] | None = None,
    ) -> bytes:
        logger.info("[MockVideoService] Assembling scene %s", scene_id)
        return MOCK_MP4_HEADER

    async def assemble_final(
        self,
        *,
        scene_bytes_list: list[bytes],
    ) -> bytes:
        logger.info("[MockVideoService] Assembling final video")
        return MOCK_MP4_HEADER

    async def extract_last_frame(self, video_path: str) -> bytes:
        from .._mock_data import MOCK_PNG
        logger.info("[MockVideoService] Placeholder last frame for %s", video_path)
        return MOCK_PNG

    async def clip_segment(self, video_path: str, start: float, end: float) -> bytes:
        logger.info("[MockVideoService] Placeholder clip %.1f-%.1f", start, end)
        return MOCK_MP4_HEADER

    async def concat_clips(self, clip_bytes_list: list[bytes]) -> bytes:
        logger.info("[MockVideoService] Placeholder concat %d clips", len(clip_bytes_list))
        return MOCK_MP4_HEADER


# Extracted from the retired FalVideoService (was a @staticmethod with no
# instance state) so the kept ARK / Hunyuan / Wavespeed backends reuse the
# same Kling-style prompt composition without instantiating a fal service.
def _compose_video_prompt(
    ctx: ShotSemanticContext,
    *,
    anchor_image_count: int,
) -> str:
    """Render a ShotSemanticContext into a fal-flavored I2V text prompt.

    Encodes the prompt templating decisions this model family expects:
    task-first ordering, ``" | "`` section separators, scene-tone
    omission when an explicit motion hint prefix is present, and the
    per-shot ``"Ref:"`` line that signals to the model the attached
    still is look-consistency-only.

    A module-level function (extracted from the retired ``FalVideoService``
    where it was a ``@staticmethod``) so the ARK / Hunyuan / Wavespeed video
    backends reuse the same Kling-style prompt composition.
    """
    vmh0 = (
        ctx.video_motion_hints[0].strip()
        if ctx.video_motion_hints
        else ""
    )
    motion_active = bool(vmh0)
    omit_scene_tone_blocks = motion_active

    parts: list[str] = [f"Shot {ctx.shot_id}"]
    # Dialogue + emotion go right after the shot header so Kling's
    # speech-synthesis branch sees the line before the visual details.
    # The verbatim line is quoted to mark "say exactly this". Empty
    # dialogue_text skips the clause (action-only shots produce foley
    # only, no speech).
    if ctx.dialogue_text.strip():
        tone = ctx.emotion_hint.strip()
        tone_suffix = f", delivered in a {tone} tone" if tone else ""
        parts.append(
            "DIALOGUE: the character on-screen speaks aloud the "
            "following line, lips in visible sync with each syllable: "
            f"\u300c{ctx.dialogue_text.strip()}\u300d"
            f"{tone_suffix}. AUDIO-ONLY \u2014 do NOT render this line "
            f"as on-screen text, caption, subtitle, or chyron; the "
            f"viewer must HEAR it, not SEE it written."
        )
    # Language directive \u2014 when set, force ALL voiced content (the
    # explicit dialogue line AND any ambient voices the model may
    # auto-generate on action shots) into a single language. Without
    # this, Kling defaults to its English training prior on action
    # shots, producing English battle cries inside e.g. a Three-
    # Kingdoms setting. See ShotSemanticContext.language docstring.
    if ctx.language.strip():
        parts.append(
            f"LANGUAGE: all voiced content in this shot \u2014 both spoken "
            f"dialogue and any ambient voices, shouts, or battle cries \u2014 "
            f"must be in language code '{ctx.language.strip()}'. Do NOT "
            f"emit voices in any other language."
        )
    # Global no-on-screen-text directive. Kling 2.6 Pro empirically
    # burns dialogue text into the frame as a caption when the prompt
    # mentions a spoken line \u2014 and even on action shots can render
    # location names / chyrons. CompositorAgent owns subtitle burn-in
    # at the FINAL stage; per-shot mp4s must come back text-free so
    # they don't double-stack.
    parts.append(
        "NO_ON_SCREEN_TEXT: this clip must contain ZERO rendered "
        "text, captions, subtitles, signs, chyrons, or any other "
        "graphic text in the frame. Spoken / voiced content stays "
        "audio-only."
    )
    if omit_scene_tone_blocks:
        parts.append(
            "Ref: one L3 still for look; motion from text prefix + below."
        )
    else:
        parts.append(
            "Visual reference: a single Layer-3 shot still "
            "(composition, cast, props); use it for look consistency "
            "only — motion/timing follow this text prompt."
        )
    if ctx.shot_type:
        parts.append(f"Type: {ctx.shot_type}")
    if ctx.visual_goal:
        parts.append(f"Visual goal: {ctx.visual_goal}")
    if ctx.action_focus:
        parts.append(f"Action focus: {ctx.action_focus}")
    if ctx.characters_in_frame:
        parts.append(
            "Characters in frame: " + ", ".join(ctx.characters_in_frame)
        )
    if ctx.location_id or ctx.time_of_day:
        scene_bits: list[str] = []
        if ctx.location_id:
            scene_bits.append(f"location_id={ctx.location_id}")
        if ctx.time_of_day:
            scene_bits.append(f"time_of_day={ctx.time_of_day}")
        parts.append("Scene context: " + ", ".join(scene_bits))
    if not omit_scene_tone_blocks and ctx.environment_notes:
        parts.append(
            "Scene environment notes: " + " || ".join(ctx.environment_notes)
        )
    if not omit_scene_tone_blocks and ctx.style_notes:
        parts.append("Scene style notes: " + " || ".join(ctx.style_notes))
    if not omit_scene_tone_blocks and ctx.must_avoid:
        parts.append("Scene must avoid: " + " || ".join(ctx.must_avoid))
    if ctx.camera_angle or ctx.camera_movement:
        camera_bits: list[str] = []
        if ctx.camera_angle:
            camera_bits.append(f"angle={ctx.camera_angle}")
        if ctx.camera_movement:
            camera_bits.append(f"movement={ctx.camera_movement}")
        parts.append("Camera: " + ", ".join(camera_bits))
    if ctx.framing_notes:
        parts.append(f"Framing notes: {ctx.framing_notes}")
    parts.append(f"Anchor images: {anchor_image_count}")
    if ctx.action_focus and not omit_scene_tone_blocks:
        parts.append(
            "Task focus: in this scene, complete this shot action: "
            + ctx.action_focus
        )

    body = " | ".join(parts)
    if motion_active:
        body = vmh0 + " | " + body
    return body


class WavespeedVideoService(VideoService, LazyHttpxClientMixin):
    """Video generation via WaveSpeed.ai (UniVA-compatible T2V / I2V endpoints)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        provider: str | None = None,
        t2v_model: str | None = None,
        i2v_model: str | None = None,
        aspect_ratio: str | None = None,
        timeout: float = 300.0,
        poll_interval_sec: float = 2.0,
    ) -> None:
        ensure_fal_runtime_env_loaded()
        self._api_key = (api_key or os.getenv("WAVESPEED_API_KEY", "")).strip()
        if not self._api_key:
            raise RuntimeError(
                "WAVESPEED_API_KEY is required for WavespeedVideoService. "
                "Set it in `.env` (see `.env.example`) or pass api_key=..."
            )
        self.provider = (provider or os.getenv("WAVESPEED_VIDEO_PROVIDER", "bytedance")).strip()
        self.t2v_model = (
            t2v_model or os.getenv("WAVESPEED_VIDEO_T2V_MODEL", "seedance-v1-pro-t2v-480p")
        ).strip()
        self.i2v_model = (
            i2v_model or os.getenv("WAVESPEED_VIDEO_I2V_MODEL", "seedance-v1-pro-i2v-480p")
        ).strip()
        self.aspect_ratio = (
            aspect_ratio or os.getenv("WAVESPEED_VIDEO_ASPECT_RATIO", "16:9")
        ).strip()
        self.timeout = timeout
        self.poll_interval_sec = poll_interval_sec
        self._http: httpx.AsyncClient | None = None

    @staticmethod
    def _duration_int(duration_sec: float) -> int:
        """Many Seedance-style endpoints accept 5 or 10 second clips."""
        return 10 if float(duration_sec) > 5.5 else 5

    async def generate_clip(
        self,
        *,
        shot_id: str,
        keyframe_images: list[bytes],
        prompt: str = "",
        semantic_context: ShotSemanticContext | None = None,
        duration_sec: float = 0.0,
        fps: int = 24,
        width: int = 1024,
        height: int = 576,
        **kwargs: Any,
    ) -> VideoClipResult:
        del fps, width, height  # WaveSpeed payload uses fixed profile per model
        # WaveSpeed's current integration does not yet consume the semantic
        # context — callers pass a pre-composed ``prompt``. If semantic_context
        # is supplied alongside an empty prompt, ignore it (until a renderer
        # is added) rather than crashing, so legacy and new callers both work.
        del semantic_context
        dur = self._duration_int(duration_sec if duration_sec > 0 else 5.0)
        logger.info(
            "[wavespeed] Generating video shot=%s provider=%s t2v=%s i2v=%s",
            shot_id,
            self.provider,
            self.t2v_model,
            self.i2v_model,
        )
        client = self.http
        if keyframe_images:
            request_id = await wavespeed_submit_image_to_video(
                client,
                self._api_key,
                provider=self.provider,
                model=self.i2v_model,
                prompt=prompt,
                image_png_or_jpeg=keyframe_images[0],
                duration=dur,
            )
            resolved_payload = {
                "provider": self.provider,
                "model": self.i2v_model,
                "duration": dur,
                "mode": "i2v",
            }
        else:
            request_id = await wavespeed_submit_text_to_video(
                client,
                self._api_key,
                provider=self.provider,
                model=self.t2v_model,
                prompt=prompt,
                aspect_ratio=self.aspect_ratio,
                duration=dur,
            )
            resolved_payload = {
                "provider": self.provider,
                "model": self.t2v_model,
                "duration": dur,
                "aspect_ratio": self.aspect_ratio,
                "mode": "t2v",
            }
        out_url = await wavespeed_poll_until_done(
            client,
            self._api_key,
            request_id,
            poll_interval_sec=self.poll_interval_sec,
            timeout_sec=self.timeout,
        )
        clip_bytes = await wavespeed_download_video(client, out_url)
        return VideoClipResult(
            bytes=clip_bytes,
            resolved_prompt=prompt,
            resolved_payload=resolved_payload,
        )


class HunyuanVideoService(VideoService, LazyHttpxClientMixin):
    """Video generation via a self-hosted HunyuanVideo-I2V FastAPI server.

    Talks to the FastAPI wrapper around Tencent's ``HunyuanVideoSampler``
    that runs on a single H200 (see ``hunyuan_server.py`` + the matching
    sbatch in the HunyuanVideo-I2V repo). The server keeps the model
    GPU-resident and serves /i2v requests over HTTP.

    Single-GPU server: requests serialize on the server side (asyncio
    Lock + asyncio.to_thread). Real per-clip latency at 720p × 117
    frames × 25 steps is ~12 minutes on one H200 — set ``timeout``
    accordingly. For end-to-end parallelism across shots, run multiple
    server replicas on separate GPUs and round-robin client-side; this
    service does not orchestrate that itself.

    I2V only: HunyuanVideo-I2V is a specialized fine-tune. The first
    keyframe in ``keyframe_images`` becomes the conditioning frame; t2v
    is unsupported (would need the separate ``Tencent/HunyuanVideo``
    repo + weights). If ``keyframe_images`` is empty we raise.
    """

    def __init__(
        self,
        endpoint_url: str | None = None,
        *,
        infer_steps: int | None = None,
        timeout: float = 43200.0,
    ) -> None:
        self.endpoint_url = (
            endpoint_url or os.getenv("HUNYUAN_VIDEO_ENDPOINT_URL", "")
        ).strip().rstrip("/")
        if not self.endpoint_url:
            raise RuntimeError(
                "HUNYUAN_VIDEO_ENDPOINT_URL is required for HunyuanVideoService. "
                "Set it to the FastAPI endpoint of the running HunyuanVideo-I2V "
                "server, e.g. http://gpu-node:9100"
            )
        env_steps = (os.getenv("HUNYUAN_VIDEO_INFER_STEPS", "25") or "25").strip()
        try:
            default_steps = int(env_steps) if env_steps else 25
        except ValueError:
            default_steps = 25
        self.infer_steps = infer_steps if infer_steps is not None else default_steps
        self.timeout = timeout
        self._http: httpx.AsyncClient | None = None

    async def generate_clip(
        self,
        *,
        shot_id: str,
        keyframe_images: list[bytes],
        prompt: str = "",
        semantic_context: ShotSemanticContext | None = None,
        duration_sec: float = 0.0,
        fps: int = 24,
        width: int = 1024,
        height: int = 576,
        **kwargs: Any,
    ) -> VideoClipResult:
        # The HunyuanVideo server fixes resolution / fps profile to its
        # 720p preset; these caller-supplied dims are advisory only.
        del fps, width, height

        if not keyframe_images:
            raise RuntimeError(
                "HunyuanVideoService is image-to-video only — keyframe_images "
                "must be non-empty (this fine-tune does not support t2v)."
            )

        # Compose prompt the same way Kling does so a Kling-vs-Hunyuan
        # A/B keeps prompt as a controlled variable. ``_compose_video_prompt``
        # is a shared module-level function reused across video backends. When
        # no semantic_context is provided (legacy callers), pass through the
        # raw prompt string verbatim.
        if semantic_context is not None:
            composed_prompt = _compose_video_prompt(
                semantic_context, anchor_image_count=1
            )
        else:
            composed_prompt = prompt

        body: dict[str, Any] = {
            "prompt": composed_prompt,
            "image_b64": base64.b64encode(keyframe_images[0]).decode("ascii"),
            "duration_sec": duration_sec if duration_sec > 0 else 5.0,
            "seed": int(kwargs.get("seed", 0)),
            "negative_prompt": kwargs.get("negative_prompt", "") or "",
            "infer_steps": int(kwargs.get("infer_steps", self.infer_steps)),
        }

        logger.info(
            "[hunyuan] shot=%s endpoint=%s steps=%d duration=%.2fs",
            shot_id,
            self.endpoint_url,
            body["infer_steps"],
            body["duration_sec"],
        )

        resp = await self.http.post(
            f"{self.endpoint_url}/i2v",
            json=body,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()

        clip_bytes = base64.b64decode(data["video_b64"])

        # Strip the b64 image from the audit payload so persisted
        # VideoPackage records don't balloon with hundreds of KB of
        # inline image data per shot. Splice in the server-reported
        # frame / fps / elapsed for log auditing.
        resolved_payload = {k: v for k, v in body.items() if k != "image_b64"}
        for k in ("video_length_frames", "fps", "duration_sec", "elapsed_sec", "seed"):
            if k in data:
                resolved_payload[f"server_{k}"] = data[k]

        return VideoClipResult(
            bytes=clip_bytes,
            resolved_prompt=composed_prompt,
            resolved_payload=resolved_payload,
        )


def _is_privacy_refusal(err: str) -> bool:
    """Is this ARK's reference-image privacy screen (and not a real error)?

    Matched on the error CODE, which ARK returns verbatim, rather than on the
    prose message — the message is localised and has changed wording before.
    """
    e = (err or "").lower()
    return "inputimagesensitivecontentdetected" in e or "privacyinformation" in e


class ArkVideoService(VideoService, LazyHttpxClientMixin):
    """ByteDance Seedance 2.0 reference-to-video via the OFFICIAL Volcano Engine
    (火山引擎) ARK endpoint. Direct ARK billing; up to 9 ref images, 4-15s,
    480p/720p/1080p/2K, native audio (foley + lip-synced speech) when
    ``generate_audio=True``. Model / keys from ``ARK_VIDEO_MODEL`` /
    ``ARK_API_KEY`` / ``ARK_BASE_URL`` (.env).

    Async ARK flow: submit task → poll until ``succeeded`` → download (the URL
    expires ~24h). Refs are cited with ARK's native ``@图片N`` syntax; a
    backend-neutral ``[Image N]`` marker in the prompt is regex-translated.
    (Canonical ARK implementation — sub_agents/volcano_video.py predates this.)

    MULTI-ACCOUNT: ``ARK_API_KEY`` accepts a COMMA-SEPARATED list of keys (one
    per ARK account). Each job goes to whichever account currently carries the
    FEWEST unfinished jobs, so N accounts share the load and a booth burst
    drains ~N× faster. Over-cap work is not refused by ARK — a job beyond an
    account's 并发数 just waits in that account's server-side queue — so this
    balances queue DEPTH rather than throttling submission; holding work back
    locally would only postpone entering the queue.
    A task belongs to the account that created it, so the SAME key that
    submitted is used for that task's poll (the download URL is pre-signed and
    needs no key). If a submit is refused, the next account is tried; only when
    EVERY key has failed does the call raise — so one account going overdue
    mid-event costs throughput, not the pipeline.
    """

    _DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
    _DEFAULT_MODEL = "doubao-seedance-2-0-260128"
    _TERMINAL_FAIL = frozenset({"failed", "expired", "cancelled"})

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        *,
        timeout: float | None = None,
        poll_interval: float = 5.0,
    ) -> None:
        self._api_keys = self._parse_keys(
            api_key if api_key is not None else os.getenv("ARK_API_KEY", "")
        )
        if not self._api_keys:
            raise RuntimeError("ArkVideoService needs ARK_API_KEY in .env")
        # Jobs currently submitted-but-not-downloaded, per account. ARK does
        # NOT refuse work above an account's 并发数 (3 on a new account) — it
        # queues it server-side — so throttling here would only delay entering
        # that queue. We submit immediately and instead keep the QUEUES EVEN,
        # sending each new job to whichever account is carrying the least.
        self._inflight = [0] * len(self._api_keys)
        # Tie-break cursor: with every account equally idle, spread rather than
        # always loading the first one.
        self._key_cursor = 0
        self.base_url = (base_url or os.getenv("ARK_BASE_URL") or self._DEFAULT_BASE_URL).rstrip("/")
        self.model = (model or os.getenv("ARK_VIDEO_MODEL") or self._DEFAULT_MODEL).strip()
        # Poll ceiling, not a wait: polling returns the moment the task is
        # `succeeded`, so a generous value costs nothing when ARK is healthy
        # while a tight one costs a whole film — the clip step FAILS, the
        # visitor gets nothing, and ARK still bills the generation it already
        # ran. Sized off measured worst cases, which vary far more than the
        # nominal spec suggests: 4x15s in parallel took 157-187s on 2026-09-09
        # and 312-420s on 2026-09-10 for byte-identical usage, and a single 30s
        # segment took 513s. 900s left only 2.1x over the 2026-09-10 tail.
        self.timeout = (
            timeout if timeout is not None
            else float(os.getenv("ARK_VIDEO_TIMEOUT_SEC", "1800"))
        )
        self.poll_interval = poll_interval
        # ARK screens the REFERENCE IMAGE and refuses anything whose people read
        # as real (InputImageSensitiveContentDetected.PrivacyInformation). Three
        # properties make that worth retrying hard, and retrying HERE:
        #   * it is not deterministic. Measured 2026-09-11 on one refused sheet:
        #     refused 4x then accepted on the 5th; a second took 12 tries; a
        #     third was still refused at 12. So per-attempt acceptance on a
        #     "bad" image runs about 8-20%.
        #   * a refusal is rejected at SUBMIT — it comes back in a second and
        #     bills nothing. Only the eventual acceptance costs, and that is the
        #     cost of the shot anyway.
        #   * the alternative is losing the film. The generic per-asset retry is
        #     3 attempts, which recovers 22-49% of these; run b36f0b64 fell in
        #     the other half and the visitor got nothing after ten minutes.
        # Kept out of DEFAULT_ASSET_RETRIES on purpose: that budget also covers
        # slow and expensive failure modes, which must NOT spin 40 times.
        self.privacy_retries = int(
            os.getenv("ARK_PRIVACY_REFUSAL_RETRIES", "40") or 40
        )
        self._http: httpx.AsyncClient | None = None
        if len(self._api_keys) > 1:
            logger.info("[ark] %d API keys in rotation", len(self._api_keys))

    @staticmethod
    def _parse_keys(raw: str) -> list[str]:
        """Split a comma/newline-separated key list, preserving order.

        One key is the ordinary case and yields a single-element list, so the
        rotation below is a no-op for existing single-account setups.
        """
        return [k.strip() for k in (raw or "").replace("\n", ",").split(",") if k.strip()]

    @staticmethod
    def _mask(key: str) -> str:
        """Log-safe key label — enough to tell two accounts apart, not enough
        to use."""
        return f"{key[:12]}…" if len(key) > 12 else "…"

    def _pick_key(self, exclude: set[int]) -> int:
        """Index of the least-loaded usable account.

        Least-in-flight beats plain round-robin here because jobs are long
        (2-9 min) and not uniform: round-robin keeps handing work to an
        account that is already at its cap while the other sits idle.
        """
        n = len(self._api_keys)
        candidates = [i for i in range(n) if i not in exclude]
        if not candidates:
            return -1
        start = self._key_cursor
        self._key_cursor = (self._key_cursor + 1) % n
        # Rotating the tie-break order keeps equally-idle accounts even.
        candidates.sort(key=lambda i: (self._inflight[i], (i - start) % n))
        return candidates[0]

    @contextlib.asynccontextmanager
    async def _slot(self, idx: int):
        """Count one job against account ``idx`` for its whole lifetime.

        Held from submit through download, because a task occupies the
        account's queue until it finishes — releasing at submit time would
        make every concurrent picker see an idle account and pile onto it.
        """
        self._inflight[idx] += 1
        try:
            yield
        finally:
            self._inflight[idx] -= 1

    @staticmethod
    def _resolution_label(height: int) -> str:
        h = int(height) if height else 720
        if h <= 480:
            return "480p"
        if h <= 720:
            return "720p"
        if h <= 1080:
            return "1080p"
        return "2k"

    async def generate_clip(
        self,
        *,
        shot_id: str,
        keyframe_images: list[bytes],
        prompt: str = "",
        semantic_context: ShotSemanticContext | None = None,
        duration_sec: float = 0.0,
        fps: int = 24,
        width: int = 1024,
        height: int = 576,
        **kwargs: Any,
    ) -> VideoClipResult:
        import re
        import time as _time

        del fps, width
        composed = (
            _compose_video_prompt(
                semantic_context, anchor_image_count=len(keyframe_images or [])
            )
            if semantic_context is not None else prompt
        )
        # ARK cites refs as @图片N; translate the backend-neutral [Image N] marker.
        ark_prompt = re.sub(r"\[Image\s+(\d+)\]", r"@图片\1", composed)

        content: list[dict[str, Any]] = [{"type": "text", "text": ark_prompt}]
        for img in (keyframe_images or [])[:9]:  # ARK cap = 9
            data_uri = f"data:image/png;base64,{base64.b64encode(img).decode('ascii')}"
            content.append(
                {"type": "image_url", "image_url": {"url": data_uri}, "role": "reference_image"}
            )

        gen_audio = kwargs.get("generate_audio")
        if gen_audio is None:
            gen_audio = (os.getenv("ARK_GENERATE_AUDIO", "true") or "").strip().lower() \
                not in {"0", "false", "no", "off"}
        body = {
            "model": self.model,
            "content": content,
            "resolution": kwargs.get("resolution") or self._resolution_label(height),
            "ratio": kwargs.get("ratio", "16:9"),
            "duration": int(round(duration_sec)) if duration_sec > 0 else 5,
            "generate_audio": bool(gen_audio),
            "watermark": bool(kwargs.get("watermark", False)),
        }
        logger.info(
            "[ark] shot=%s model=%s %ds %s %s audio=%s %d ref(s)",
            shot_id, self.model, body["duration"], body["resolution"],
            body["ratio"], body["generate_audio"], len(content) - 1,
        )

        client = self.http
        _t_submit = _time.monotonic()
        # Take a slot on the least-loaded account and submit there. A refused
        # submit (account overdue, or a limit the slot cap did not model)
        # releases that slot and moves the whole job to the next account, so
        # one dead account degrades throughput instead of failing the shot.
        # Whichever account accepts it keeps the job: the task lives in THAT
        # account, so its key polls and its slot stays held until download.
        tried: set[int] = set()
        last_err = ""
        privacy_round = 0
        while True:
            idx = self._pick_key(tried)
            if idx < 0:
                # Every account refused. If they all refused for the privacy
                # screen, that is the stochastic one — clear the tried set and
                # offer the same image again rather than losing the shot.
                if _is_privacy_refusal(last_err) and privacy_round < self.privacy_retries:
                    privacy_round += 1
                    tried.clear()
                    logger.warning(
                        "[ark] shot=%s refused by the privacy screen on every key; "
                        "resubmitting unchanged (round %d/%d — the screen is not "
                        "deterministic and a refusal is not billed)",
                        shot_id, privacy_round, self.privacy_retries,
                    )
                    await asyncio.sleep(min(2.0 + privacy_round * 0.5, 10.0))
                    continue
                if _is_privacy_refusal(last_err):
                    raise RuntimeError(
                        f"[ark] shot={shot_id} refused by the privacy screen "
                        f"{privacy_round + 1} times on every key — the reference "
                        f"image reads as a real person. Regenerate the keyframe "
                        f"with plainly animated people rather than resubmitting. "
                        f"last: {last_err}"
                    )
                raise RuntimeError(
                    f"[ark] create-task failed on all {len(self._api_keys)} "
                    f"key(s); last: {last_err}"
                )
            key = self._api_keys[idx]
            headers = {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            }
            async with self._slot(idx):
                # A transport error here used to propagate straight out of
                # generate_clip and kill the shot. httpx timeout exceptions
                # carry an EMPTY message (str(httpx.ReadTimeout()) == ""), so
                # the director wrote "" into failed_error and the replanner had
                # nothing to reason about — the same blindness that the HTTP-404
                # wrapping fixed on the backend side (see api_client). Treat it
                # like any other refusal: name it, move to the next account.
                try:
                    resp = await client.post(
                        f"{self.base_url}/contents/generations/tasks",
                        json=body, headers=headers, timeout=60.0,
                    )
                except Exception as exc:  # noqa: BLE001 — reported, then rotated
                    last_err = (
                        f"{type(exc).__name__} on create-task"
                        + (f": {exc}" if str(exc) else " (no message — a timeout)")
                    )
                    tried.add(idx)
                    logger.warning(
                        "[ark] shot=%s create-task transport error on key %s "
                        "(%d/%d): %s",
                        shot_id, self._mask(key), len(tried),
                        len(self._api_keys), last_err,
                    )
                    continue
                if resp.status_code >= 400:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    task_id = ""
                else:
                    task_id = resp.json().get("id") or ""
                    if not task_id:
                        last_err = f"no task id in create response: {resp.text[:300]}"
                if not task_id:
                    tried.add(idx)
                    logger.warning(
                        "[ark] shot=%s submit refused by key %s (%d/%d): %s",
                        shot_id, self._mask(key), len(tried),
                        len(self._api_keys), last_err,
                    )
                    continue
                logger.info(
                    "[ark] shot=%s submitted task %s on key %s (in-flight %s)",
                    shot_id, task_id, self._mask(key),
                    "/".join(str(v) for v in self._inflight),
                )
                return await self._await_clip(
                    client=client, headers=headers, task_id=task_id,
                    shot_id=shot_id, body=body, ark_prompt=ark_prompt,
                    ref_count=len(content) - 1, t_submit=_t_submit,
                )

    async def _await_clip(
        self, *, client, headers, task_id, shot_id, body, ark_prompt,
        ref_count, t_submit,
    ) -> VideoClipResult:
        """Poll one submitted task to completion and download it.

        Split out of ``generate_clip`` only so the account slot acquired for
        the submit stays held (via ``async with``) across the whole wait —
        an in-flight task occupies the account's concurrency until it is done.
        """
        import time as _time

        deadline = _time.monotonic() + self.timeout
        video_url = ""
        while True:
            await asyncio.sleep(self.poll_interval)
            if _time.monotonic() > deadline:
                raise TimeoutError(f"[ark] task {task_id} not done after {self.timeout:g}s")
            r = await client.get(
                f"{self.base_url}/contents/generations/tasks/{task_id}", headers=headers, timeout=60.0,
            )
            if r.status_code >= 400:
                raise RuntimeError(f"[ark] poll HTTP {r.status_code}: {r.text[:600]}")
            data = r.json()
            status = data.get("status", "")
            if status == "succeeded":
                video_url = (data.get("content") or {}).get("video_url", "")
                if not video_url:
                    raise RuntimeError(f"[ark] succeeded but no video_url: {data!r}")
                break
            if status in self._TERMINAL_FAIL:
                raise RuntimeError(f"[ark] task {task_id} {status}: {data.get('error') or data!r}")

        # Per-shot elapsed. With N shots rendered concurrently (see
        # agents/clip/materializer.py's gather + Semaphore) the step's wall
        # clock is the MAX of these, not their sum — without this line that
        # distinction is not measurable from the log.
        logger.info(
            "[ark] shot=%s done in %.1fs (task %s)",
            shot_id, _time.monotonic() - t_submit, task_id,
        )
        dl = await client.get(video_url, timeout=180.0)
        dl.raise_for_status()

        resolved_payload = {k: v for k, v in body.items() if k != "content"}
        resolved_payload["ref_image_count"] = ref_count
        return VideoClipResult(
            bytes=dl.content, resolved_prompt=ark_prompt, resolved_payload=resolved_payload,
        )


class VeoVideoService(VideoService, LazyHttpxClientMixin):
    """Google Veo 3.1 (fast) SINGLE-keyframe image-to-video via the native-gemini
    CF worker — the SAME video backend the paper baselines (Anim-Director /
    MovieAgent) use, so FrameWorkers can be compared on an identical media stack
    (only ORCHESTRATION differs). One start image + a motion prompt -> a <=8s clip
    with native audio (audio is default-ON on this endpoint and NOT toggleable).

    Single-frame by design: NO lastFrame, NO multi-image refs — this matches the
    baselines' single-keyframe i2v exactly. (Selected only via FW_VIDEO_BACKEND=veo;
    the default ark/Seedance storyboard-sheet path is untouched.)

    Async port of the verified sync path in
    ``references/baseline_eval/api_backends/video.py``:
      submit ``{base}/v1beta/models/{model}:predictLongRunning`` (header
      ``x-goog-api-key``) -> poll ``{base}/v1beta/{op}`` until ``done`` -> extract
      ``.response.generateVideoResponse.generatedSamples[0].video.uri`` -> rewrite
      the official Google host to the worker base -> download. Keys/base/model from
      ``VEO_*`` env, falling back to ``GEMINI_*`` (same worker as the image backend).
    NOTE: generateAudio / personGeneration / sampleCount are intentionally NOT sent
    (this endpoint returns HTTP 400 for them; audio is native default-ON).
    """

    _DEFAULT_MODEL = "veo-3.1-fast-generate-preview"
    _MAX_SECONDS = 8

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        *,
        timeout: float = 600.0,
        poll_interval: float = 10.0,
    ) -> None:
        self._api_key = (
            api_key or os.getenv("VEO_API_KEY") or os.getenv("GEMINI_API_KEY", "")
        ).strip()
        if not self._api_key:
            raise RuntimeError("VeoVideoService needs VEO_API_KEY or GEMINI_API_KEY in .env")
        base = (base_url or os.getenv("VEO_BASE_URL") or os.getenv("GEMINI_BASE_URL", "")).strip()
        if not base:
            raise RuntimeError("VeoVideoService needs VEO_BASE_URL or GEMINI_BASE_URL in .env")
        self.base_url = base.rstrip("/")
        self.model = (model or os.getenv("VEO_VIDEO_MODEL") or self._DEFAULT_MODEL).strip()
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._http: httpx.AsyncClient | None = None

    @staticmethod
    def _resolution_label(height: int) -> str:
        h = int(height) if height else 720
        if h <= 720:
            return "720p"
        if h <= 1080:
            return "1080p"
        return "4k"

    async def generate_clip(
        self,
        *,
        shot_id: str,
        keyframe_images: list[bytes],
        prompt: str = "",
        semantic_context: ShotSemanticContext | None = None,
        duration_sec: float = 0.0,
        fps: int = 24,
        width: int = 1024,
        height: int = 576,
        **kwargs: Any,
    ) -> VideoClipResult:
        import re
        import time as _time

        del fps, width
        composed = (
            _compose_video_prompt(
                semantic_context, anchor_image_count=len(keyframe_images or [])
            )
            if semantic_context is not None else prompt
        )
        # Veo takes ONE start image + a text prompt; the backend-neutral [Image N]
        # markers (Seedance's @图片N multi-ref syntax) are meaningless for a single
        # image — strip them (mechanical, mirrors ArkVideoService's regex).
        veo_prompt = re.sub(r"\[Image\s+\d+\]", "", composed).strip()
        if not veo_prompt:
            veo_prompt = "cinematic motion"

        dur = int(round(duration_sec)) if duration_sec > 0 else 8
        dur = max(1, min(dur, self._MAX_SECONDS))

        instance: dict[str, Any] = {"prompt": veo_prompt}
        if keyframe_images:
            instance["image"] = {
                "bytesBase64Encoded": base64.b64encode(keyframe_images[0]).decode("ascii"),
                "mimeType": "image/png",
            }
        # Veo accepts ONLY 720p/1080p/4k — callers (e.g. the cine ClipMaterializer)
        # may pass Seedance's "480p", which Veo rejects with HTTP 400. Normalize any
        # non-Veo value to 720p, which is exactly what the paper baselines
        # (MovieAgent / Anim-Director) run Veo at (references/baseline_eval/
        # api_backends/video.py default) — so all three systems share 720p.
        del height  # not used; resolution is pinned to the baseline 720p for parity
        req_res = str(kwargs.get("resolution") or "").strip().lower()
        resolution = req_res if req_res in ("720p", "1080p", "4k") else "720p"
        parameters: dict[str, Any] = {
            "aspectRatio": kwargs.get("ratio", "16:9"),
            "durationSeconds": dur,
            "resolution": resolution,
        }
        neg = kwargs.get("negative_prompt")
        if neg:
            parameters["negativePrompt"] = neg
        body = {"instances": [instance], "parameters": parameters}
        headers = {"x-goog-api-key": self._api_key, "Content-Type": "application/json"}

        logger.info(
            "[veo] shot=%s model=%s %ds %s %s img=%s",
            shot_id, self.model, dur, parameters["resolution"],
            parameters["aspectRatio"], "yes" if keyframe_images else "no",
        )

        client = self.http
        submit_url = f"{self.base_url}/v1beta/models/{self.model}:predictLongRunning"
        resp = await client.post(submit_url, json=body, headers=headers, timeout=120.0)
        if resp.status_code >= 400:
            raise RuntimeError(f"[veo] submit HTTP {resp.status_code}: {resp.text[:600]}")
        op_name = resp.json().get("name")
        if not op_name:
            raise RuntimeError(f"[veo] submit returned no operation name: {resp.text[:600]}")

        deadline = _time.monotonic() + self.timeout
        data: dict[str, Any] = {}
        while True:
            await asyncio.sleep(self.poll_interval)
            if _time.monotonic() > deadline:
                raise TimeoutError(f"[veo] operation {op_name} not done after {self.timeout:g}s")
            poll_url = f"{self.base_url}/v1beta/{op_name.lstrip('/')}"
            r = await client.get(poll_url, headers=headers, timeout=60.0)
            if r.status_code >= 400:
                raise RuntimeError(f"[veo] poll HTTP {r.status_code}: {r.text[:600]}")
            data = r.json()
            if data.get("done"):
                if "error" in data:
                    raise RuntimeError(f"[veo] operation failed: {data['error']}")
                break

        samples = (
            data.get("response", {})
            .get("generateVideoResponse", {})
            .get("generatedSamples", [])
        )
        if not samples:
            raise RuntimeError(f"[veo] response has no generatedSamples: {data}")
        uri = (samples[0].get("video") or {}).get("uri")
        if not uri:
            raise RuntimeError(f"[veo] sample missing video.uri: {samples[0]}")
        # The uri targets the official Google host; our key only authenticates
        # through the worker — rewrite host to the worker base before downloading.
        dl_url = uri.replace("https://generativelanguage.googleapis.com", self.base_url)
        dl = await client.get(dl_url, headers=headers, timeout=300.0, follow_redirects=True)
        dl.raise_for_status()

        resolved_payload = {k: v for k, v in parameters.items()}
        resolved_payload["image"] = bool(keyframe_images)
        resolved_payload["model"] = self.model
        return VideoClipResult(
            bytes=dl.content, resolved_prompt=veo_prompt, resolved_payload=resolved_payload,
        )
