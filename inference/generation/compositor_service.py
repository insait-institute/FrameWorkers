"""Compositor service — FFmpeg-based video+audio mux with subtitle burn-in.

Composes a final deliverable MP4 from:
  - Video track (MP4)
  - Audio track (WAV)
  - Subtitle file (SRT, optional)
  - Composition plan (color grade — applied via ffmpeg eq filter)
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from typing import Any

from ._mock_data import MOCK_MP4_HEADER

logger = logging.getLogger(__name__)


# Common color-name → 6-hex aliases. The LLM frequently emits a CSS-like
# named color or a 3-hex shorthand instead of a 6-hex string; without
# normalization the ASS PrimaryColour ends up as "&H00white&" /
# "&H00fff&" and libass renders a corrupt color (typically falls back
# to a default / nothing).
_NAMED_COLOR_HEX = {
    "white": "ffffff",
    "black": "000000",
    "red": "ff0000",
    "green": "00ff00",
    "blue": "0000ff",
    "yellow": "ffff00",
    "cyan": "00ffff",
    "magenta": "ff00ff",
    "gray": "808080",
    "grey": "808080",
}


def _normalize_hex_color(value: str, default: str) -> str:
    """Return a lowercase 6-hex color string for use in an ASS force_style.

    Accepts:
      - 6-hex with or without leading ``#`` (``"#FFFFFF"`` / ``"FFFFFF"``)
      - 3-hex shorthand with or without ``#`` (``"#fff"`` / ``"fff"``)
      - common named colors (``"white"``, ``"black"``, ...)
      - bad / empty input → falls back to ``default``

    The returned string is always 6 lowercase hex characters with no
    leading ``#``, ready to be spliced directly into ``&H00<hex>&``.
    """
    if not isinstance(value, str):
        return default
    s = value.strip().lower().lstrip("#")
    if not s:
        return default
    if s in _NAMED_COLOR_HEX:
        return _NAMED_COLOR_HEX[s]
    if len(s) == 3 and all(c in "0123456789abcdef" for c in s):
        return "".join(c * 2 for c in s)
    if len(s) == 6 and all(c in "0123456789abcdef" for c in s):
        return s
    logger.warning(
        "CompositorService: unrecognized font_color %r, falling back to %s",
        value, default,
    )
    return default


def _resolution_height(plan: dict[str, Any]) -> int:
    """Parse ``plan["output_resolution"]`` (``"WxH"``) and return the H.

    Falls back to 1080 when missing / malformed so the caller's caller
    sees the documented default behavior.
    """
    res = plan.get("output_resolution", "")
    if isinstance(res, str) and "x" in res:
        try:
            return int(res.split("x", 1)[1])
        except (ValueError, IndexError):
            pass
    return 1080


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


_OVERLAY_POS = {
    "top_left":     ("{m}", "{m}"),
    "top_right":    ("W-w-{m}", "{m}"),
    "bottom_left":  ("{m}", "H-h-{m}"),
    "bottom_right": ("W-w-{m}", "H-h-{m}"),
    "center":       ("(W-w)/2", "(H-h)/2"),
}


def _probe_width(video_path: str) -> int:
    """Source frame width in pixels (0 when it cannot be read)."""
    probe = shutil.which("ffprobe")
    if not probe:
        return 0
    r = subprocess.run(
        [probe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width", "-of", "csv=p=0", video_path],
        capture_output=True, text=True, check=False,
    )
    try:
        return int((r.stdout or "").strip().split(",")[0])
    except (ValueError, IndexError):
        return 0


def _overlay_xy(position: str, margin: int) -> tuple[str, str]:
    """ffmpeg x/y expressions for a named corner. Unknown names fall back to
    bottom-right, the conventional spot for a brand bug."""
    x, y = _OVERLAY_POS.get(
        str(position or "").strip().lower().replace("-", "_"),
        _OVERLAY_POS["bottom_right"],
    )
    return x.format(m=margin), y.format(m=margin)


def _normalize_tracks(subtitle_srts: Any) -> list[dict[str, Any]]:
    """Normalize the subtitle-track list to ``[{srt, role, style}]``.

    Accepts the historical bare-string form (a spoken-line caption track)
    and the styled form ``{"srt": ..., "role": "card", "style": {...}}``
    used for AUTHORED on-screen text (key-point cards / end-card slogans),
    which needs its own size and screen position. Empty / blank tracks are
    dropped, so the caller can pass optional tracks unconditionally.
    """
    out: list[dict[str, Any]] = []
    for item in subtitle_srts or []:
        if isinstance(item, dict):
            srt = str(item.get("srt") or "")
            if not srt.strip():
                continue
            out.append({
                "srt": srt,
                "role": str(item.get("role") or "caption"),
                "style": item.get("style") or {},
            })
            continue
        if isinstance(item, str) and item.strip():
            out.append({"srt": item, "role": "caption", "style": {}})
    return out


class CompositorService:
    """FFmpeg-based video compositor."""

    async def compose(
        self,
        *,
        video_path: str,
        audio_path: str = "",
        subtitle_srts: list[str | dict[str, Any]] | None = None,
        plan: dict[str, Any] | None = None,
        overlays: list[dict[str, Any]] | None = None,
    ) -> bytes:
        """Compose final video from video + audio + subtitles + image overlays.

        ``overlays`` composites user-supplied images onto the picture — a
        brand logo held in a corner, a product still cut in for a few seconds.
        Each entry is ``{path, start_sec, end_sec, position, scale, margin}``:
        ``position`` is one of top_left / top_right / bottom_left /
        bottom_right / center, ``scale`` is the overlay width as a FRACTION of
        the frame width (0.18 reads as a logo bug), and the time window is
        optional (omit for the whole film). An edited video could not carry a
        logo at all before this: the edit chain does not generate frames, so
        compositing is the only way an uploaded mark reaches the screen.

        ``subtitle_srts`` is a list of subtitle TRACKS. Each entry is
        either a bare SRT blob — a spoken-line caption track; every such
        track is stacked with an increasing ``MarginV`` so bilingual /
        multilingual captions sit on top of each other instead of
        overlapping — or a dict ``{"srt": ..., "role": "card", "style":
        {font_size, font_color, outline_color, position, margin}}`` for
        AUTHORED on-screen text (key-point card / end-card slogan), which
        renders bold in its own size at its own screen position (default
        top-center) instead of joining the caption stack. Pass an empty
        list / None for no subtitles.

        Returns the composited MP4 bytes.
        """
        if not video_path or not os.path.isfile(video_path):
            logger.warning("CompositorService: video_path missing or not a file: %s", video_path)
            return MOCK_MP4_HEADER

        plan = plan or {}
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            logger.warning("CompositorService: ffmpeg not found, returning raw video")
            with open(video_path, "rb") as fh:
                return fh.read()

        temp_dir = tempfile.mkdtemp(prefix="fw_compositor_")
        out_path = os.path.join(temp_dir, "composed.mp4")
        srt_paths: list[str] = []

        try:
            cmd: list[str] = [ffmpeg_bin, "-y"]

            # Input: video
            cmd += ["-i", video_path]

            # Input: audio (if available)
            has_audio = bool(audio_path) and os.path.isfile(audio_path)
            if has_audio:
                cmd += ["-i", audio_path]

            # Build filter chain
            vfilters: list[str] = []

            # Subtitle burn-in — one filter per track, stacked by MarginV
            # so bilingual flows render with track #1 at bottom and each
            # subsequent track above it.
            # FontName is forced to a CJK-capable family so Chinese /
            # Japanese / Korean cues render real glyphs instead of libass's
            # default-font tofu; the name resolves through fontconfig, which
            # falls back to Latin automatically for non-CJK text.
            style = plan.get("subtitle_style", {})
            # Scale font_size + margins by output_resolution height so a
            # 4K render gets proportionally larger subs than a 1080p one;
            # otherwise the ``font_size=24`` default reads tiny on 4K and
            # bilingual stacks slip off the bottom edge. Baseline:
            # 1080p × 24pt with 10px bottom margin and (font_size+10)px
            # row spacing.
            res_height = _resolution_height(plan)
            scale = res_height / 1080.0
            base_font_size = style.get("font_size", 24)
            try:
                base_font_size = int(base_font_size)
            except (TypeError, ValueError):
                base_font_size = 24
            font_size = max(12, int(round(base_font_size * scale)))
            margin_base = max(10, int(round(10 * scale)))
            row_step = font_size + margin_base
            font_color = _normalize_hex_color(
                style.get("font_color", "#FFFFFF"), "ffffff",
            )
            outline_color = _normalize_hex_color(
                style.get("outline_color", "#000000"), "000000",
            )
            font_name = style.get("font_name", "Noto Sans CJK SC")
            # Tracks may be bare SRT strings (spoken-line captions, stacked by
            # MarginV) or ``{"srt": ..., "role": "card", "style": {...}}`` dicts.
            # A ``card`` track is AUTHORED on-screen text (key-point card /
            # end-card slogan) with no audio counterpart: it renders in its own
            # style at its own screen position, so the viewer reads it as a card
            # rather than as one more caption row. Per-track force_style is a
            # native ffmpeg capability (each subtitles= filter is an independent
            # libass instance); only this loop had flattened it to one style.
            tracks = _normalize_tracks(subtitle_srts)
            caption_idx = 0
            for idx, track in enumerate(tracks):
                srt_path = os.path.join(temp_dir, f"subs_{idx}.srt")
                with open(srt_path, "w", encoding="utf-8") as fh:
                    fh.write(track["srt"])
                srt_paths.append(srt_path)
                t_style = track.get("style") or {}
                if track.get("role") == "card":
                    t_font = max(12, int(round(
                        _coerce_int(t_style.get("font_size"), base_font_size + 10) * scale
                    )))
                    t_color = _normalize_hex_color(
                        t_style.get("font_color", "#FFFFFF"), "ffffff")
                    t_outline = _normalize_hex_color(
                        t_style.get("outline_color", "#000000"), "000000")
                    # Alignment uses the LEGACY SSA bitfield here, NOT the
                    # ASS-v4+ numpad layout: 1=left / 2=center / 3=right,
                    # +4 = toptitle, +8 = midtitle. So top-center is 6 and
                    # bottom-center is 2 — the numpad value 8 renders
                    # MIDDLE-LEFT. Verified empirically against this ffmpeg
                    # build by burning each value onto a blank frame and
                    # measuring the glyph rows (8→343-380 mid-left,
                    # 6→84-121 top-center, 2→602-638 bottom-center on 720p).
                    # Cards default to the top so they never fight the caption
                    # rows growing upward from the bottom.
                    align = 2 if str(t_style.get("position", "top")).lower() == "bottom" else 6
                    margin_v = max(10, int(round(
                        _coerce_int(t_style.get("margin", 40), 40) * scale
                    )))
                    vfilters.append(
                        f"subtitles={srt_path}:force_style="
                        f"'FontName={font_name},"
                        f"FontSize={t_font},"
                        f"PrimaryColour=&H00{t_color}&,"
                        f"OutlineColour=&H00{t_outline}&,"
                        f"Outline=3,"
                        f"Shadow=1,"
                        f"Bold=1,"
                        f"Alignment={align},"
                        f"MarginV={margin_v}'"
                    )
                    continue
                margin_v = margin_base + caption_idx * row_step
                caption_idx += 1
                vfilters.append(
                    f"subtitles={srt_path}:force_style="
                    f"'FontName={font_name},"
                    f"FontSize={font_size},"
                    f"PrimaryColour=&H00{font_color}&,"
                    f"OutlineColour=&H00{outline_color}&,"
                    f"Outline=2,"
                    f"Shadow=1,"
                    f"MarginV={margin_v}'"
                )

            # Color grading
            cg = plan.get("color_grade", {})
            brightness = cg.get("brightness", 0.0)
            contrast = cg.get("contrast", 0.0)
            saturation = cg.get("saturation", 0.0)
            if any(abs(v) > 0.001 for v in [brightness, contrast, saturation]):
                b = brightness
                c = 1.0 + contrast
                s = 1.0 + saturation
                vfilters.append(f"eq=brightness={b}:contrast={c}:saturation={s}")

            # Image overlays need extra INPUTS, so they cannot ride the -vf
            # chain: the whole thing moves to -filter_complex, with the
            # subtitle / grade filters becoming the base branch and each
            # overlay chained onto it in order.
            usable = [
                o for o in (overlays or [])
                if isinstance(o, dict) and os.path.isfile(str(o.get("path") or ""))
            ]
            for o in (overlays or []):
                if o not in usable:
                    logger.warning(
                        "CompositorService: skipping overlay with no readable "
                        "file: %r", (o or {}).get("path"),
                    )
            if usable:
                # ``scale`` has no W/H of the MAIN input — those exist only
                # inside ``overlay``. So the fraction is resolved to pixels
                # here, against the source's real width.
                src_w = _probe_width(video_path) or 1920
                first_overlay_input = 2 if has_audio else 1
                for o in usable:
                    cmd += ["-i", str(o["path"])]
                base = "[0:v]" + (",".join(vfilters) if vfilters else "null")
                chain = [f"{base}[bg0];"]
                for i, o in enumerate(usable):
                    inp = first_overlay_input + i
                    try:
                        frac = float(o.get("scale", 0.18))
                    except (TypeError, ValueError):
                        frac = 0.18
                    frac = min(max(frac, 0.02), 1.0)
                    margin = _coerce_int(o.get("margin", 40), 40)
                    x, y = _overlay_xy(o.get("position", "bottom_right"), margin)
                    ov_w = max(2, int(round(src_w * frac)) // 2 * 2)
                    chain.append(f"[{inp}:v]scale={ov_w}:-1[ov{i}];")
                    enable = ""
                    s, e = o.get("start_sec"), o.get("end_sec")
                    if s is not None and e is not None:
                        try:
                            enable = f":enable='between(t,{float(s):.3f},{float(e):.3f})'"
                        except (TypeError, ValueError):
                            enable = ""
                    chain.append(
                        f"[bg{i}][ov{i}]overlay={x}:{y}{enable}[bg{i+1}];"
                    )
                graph = "".join(chain).rstrip(";")
                cmd += ["-filter_complex", graph, "-map", f"[bg{len(usable)}]"]
            elif vfilters:
                cmd += ["-vf", ",".join(vfilters)]

            # Map streams
            if not usable:
                cmd += ["-map", "0:v:0"]
            if has_audio:
                cmd += ["-map", "1:a:0", "-c:a", "aac"]
            else:
                # No separate audio track supplied — carry the source video's
                # OWN embedded audio (e.g. Seedance native foley baked into
                # the clips; dropping it silenced the topic-19 ad). '0:a?' is
                # an optional map, so an audio-less source still composes.
                cmd += ["-map", "0:a?", "-c:a", "aac"]
            cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "23"]
            cmd += ["-movflags", "+faststart", out_path]

            proc = subprocess.run(
                cmd, capture_output=True, check=False, text=True, timeout=300,
            )

            if proc.returncode != 0 or not os.path.exists(out_path):
                logger.warning(
                    "CompositorService ffmpeg failed (code=%s): %s",
                    proc.returncode, (proc.stderr or "").strip()[-500:],
                )
                with open(video_path, "rb") as fh:
                    return fh.read()

            with open(out_path, "rb") as fh:
                result = fh.read()
            logger.info("CompositorService: composed %d bytes", len(result))
            return result

        except Exception as exc:
            logger.warning("CompositorService error: %s", exc)
            with open(video_path, "rb") as fh:
                return fh.read()
        finally:
            for p in [out_path, *srt_paths]:
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            try:
                shutil.rmtree(temp_dir, ignore_errors=True)
            except OSError:
                pass


    async def compose_slideshow(
        self,
        *,
        images_with_durations: list[tuple[str, float]],
        audio_path: str = "",
        subtitle_srts: list[str | dict[str, Any]] | None = None,
        plan: dict[str, Any] | None = None,
    ) -> bytes:
        """Compose a slideshow video: still-image sequence + audio + subtitles.

        Pipeline:
          1. ffmpeg concat demuxer on the (image, duration) list → a
             silent slideshow mp4 at the plan's ``output_fps`` (default
             30 if absent / invalid). Images are force-scaled/padded to
             the plan's ``output_resolution`` so a run with mixed image
             dimensions still renders cleanly.
          2. Delegate to ``self.compose()`` using the intermediate
             slideshow as ``video_path`` — reuses audio mux, subtitle
             burn-in, color grade from the existing pipeline with zero
             duplication.
        """
        real_entries = [
            (p, float(d)) for (p, d) in images_with_durations
            if p and os.path.isfile(p) and float(d) > 0
        ]
        if not real_entries:
            logger.warning(
                "CompositorService.compose_slideshow: no usable "
                "(image, duration) pairs — returning mock bytes",
            )
            return MOCK_MP4_HEADER

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            logger.warning(
                "CompositorService.compose_slideshow: ffmpeg not found",
            )
            return MOCK_MP4_HEADER

        plan = plan or {}
        resolution = str(plan.get("output_resolution", "1920x1080"))
        try:
            width, height = [int(x) for x in resolution.lower().split("x", 1)]
        except Exception:
            width, height = 1920, 1080
        # plan-driven fps; default 30 when absent / invalid. CompositorEvaluator
        # already range-validates output_fps to [1,120], so by here the value
        # is either valid or fell back to default.
        try:
            target_fps = int(plan.get("output_fps") or 30)
            if target_fps < 1 or target_fps > 120:
                target_fps = 30
        except (TypeError, ValueError):
            target_fps = 30

        temp_dir = tempfile.mkdtemp(prefix="fw_slideshow_")
        filelist_path = os.path.join(temp_dir, "filelist.txt")
        slideshow_path = os.path.join(temp_dir, "slideshow.mp4")

        try:
            # Write ffmpeg concat demuxer filelist. Per the concat format:
            # each image needs a ``file`` line + a ``duration`` line; the
            # LAST image also needs to be repeated WITHOUT a duration
            # because concat ignores the trailing duration otherwise.
            with open(filelist_path, "w", encoding="utf-8") as fh:
                for i, (img_path, dur) in enumerate(real_entries):
                    fh.write(f"file {_quote_ffmpeg_path(img_path)}\n")
                    fh.write(f"duration {dur:.3f}\n")
                # Repeat last file without duration per the concat spec.
                fh.write(f"file {_quote_ffmpeg_path(real_entries[-1][0])}\n")

            # Exact total duration so ffmpeg doesn't stretch the trailing
            # ``file <last>`` repeat beyond its stated segment slot. The
            # concat demuxer's default-1s behavior for stills without a
            # duration line was previously padding the output to
            # (sum(durations) + 1s * last-repeat + rounding) ≈ +13s of
            # freeze-frame. ``-t`` caps cleanly to the narrator timeline.
            total_seconds = sum(d for _, d in real_entries)
            scale_filter = (
                f"scale={width}:{height}:force_original_aspect_ratio="
                f"decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:"
                f"color=black,setsar=1,fps={target_fps},format=yuv420p"
            )
            cmd = [
                ffmpeg_bin, "-y",
                "-f", "concat", "-safe", "0",
                "-i", filelist_path,
                "-vf", scale_filter,
                "-vsync", "cfr",
                "-t", f"{total_seconds:.3f}",
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-movflags", "+faststart",
                slideshow_path,
            ]
            proc = subprocess.run(
                cmd, capture_output=True, check=False, text=True, timeout=600,
            )
            if proc.returncode != 0 or not os.path.exists(slideshow_path):
                logger.warning(
                    "compose_slideshow ffmpeg concat failed (code=%s): %s",
                    proc.returncode, (proc.stderr or "").strip()[-500:],
                )
                return MOCK_MP4_HEADER

            # Delegate audio mux + subtitle burn-in to the existing
            # compose() pipeline — keeps all FFmpeg logic in one place.
            return await self.compose(
                video_path=slideshow_path,
                audio_path=audio_path,
                subtitle_srts=subtitle_srts,
                plan=plan,
            )

        except Exception as exc:
            logger.warning("compose_slideshow error: %s", exc)
            return MOCK_MP4_HEADER
        finally:
            for p in [filelist_path, slideshow_path]:
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            try:
                shutil.rmtree(temp_dir, ignore_errors=True)
            except OSError:
                pass


def _quote_ffmpeg_path(p: str) -> str:
    """Wrap a path in single quotes for ffmpeg's concat demuxer, escaping
    embedded single quotes with the '\\''-ish dance concat expects."""
    escaped = p.replace("'", "'\\''")
    return f"'{escaped}'"


class MockCompositorService(CompositorService):
    """Mock compositor that returns placeholder MP4 bytes."""

    async def compose(
        self,
        *,
        video_path: str,
        audio_path: str = "",
        subtitle_srts: list[str | dict[str, Any]] | None = None,
        plan: dict[str, Any] | None = None,
        overlays: list[dict[str, Any]] | None = None,
    ) -> bytes:
        logger.info("[MockCompositor] Placeholder compose for %s", video_path)
        return MOCK_MP4_HEADER

    async def compose_slideshow(
        self,
        *,
        images_with_durations: list[tuple[str, float]],
        audio_path: str = "",
        subtitle_srts: list[str | dict[str, Any]] | None = None,
        plan: dict[str, Any] | None = None,
    ) -> bytes:
        logger.info(
            "[MockCompositor] Placeholder compose_slideshow for %d images",
            len(images_with_durations),
        )
        return MOCK_MP4_HEADER
