"""Shared picture-book composition helpers (ffmpeg).

A "picture-book" = a sequence of still illustrations, each HELD for its own
(narration audio + pause) duration, over a concatenated narrator track, with a
burned read-along subtitle. Used by:
  - StorybookAgent (full-film 有声绘本 / 故事读物) — uses these directly.

The helpers are STRUCTURALLY typed — a "page" is any object exposing:
    text: str
    image_path: str
    audio_path: str
    audio_duration_sec: float
    pause_after_ms: int
(StorybookPage satisfies this, no import coupling.)
"""
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path


async def ffprobe_duration(wav_path: Path) -> float:
    """Return audio duration in seconds via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(wav_path),
    ]
    result = await asyncio.to_thread(
        subprocess.run, cmd, check=True, capture_output=True,
    )
    return float(result.stdout.decode().strip())


def format_srt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:  # rounding edge
        ms = 0
        s += 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(pages) -> str:
    """Read-along SRT from each page's text + cumulative timing.

    Each page's caption shows for the duration of its spoken audio (the
    pause_after_ms gap is NOT captioned — silent on-screen, like a page turn).
    """
    lines: list[str] = []
    cursor = 0.0
    for i, pg in enumerate(pages, start=1):
        start = cursor
        end = cursor + pg.audio_duration_sec
        lines.append(str(i))
        lines.append(f"{format_srt_time(start)} --> {format_srt_time(end)}")
        lines.append(pg.text)
        lines.append("")
        cursor = end + pg.pause_after_ms / 1000.0
    return "\n".join(lines)


async def concat_audio_with_pauses(pages, out_path: Path) -> None:
    """Concat per-page wav files with inter-page silence pads via ffmpeg
    apad + concat (single call, no intermediate silence files)."""
    n = len(pages)
    cmd = ["ffmpeg", "-y"]
    for pg in pages:
        cmd.extend(["-i", pg.audio_path])
    apad_chain = ""
    concat_inputs = ""
    for i, pg in enumerate(pages):
        pad_dur = pg.pause_after_ms / 1000.0
        if pad_dur > 0:
            apad_chain += f"[{i}:a]apad=pad_dur={pad_dur}[a{i}];"
            concat_inputs += f"[a{i}]"
        else:
            concat_inputs += f"[{i}:a]"
    filter_complex = f"{apad_chain}{concat_inputs}concat=n={n}:v=0:a=1[out]"
    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-c:a", "pcm_s16le",
        str(out_path),
    ])
    result = await asyncio.to_thread(
        subprocess.run, cmd, check=False, capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"audio concat failed: {result.stderr.decode('utf-8', errors='replace')[:500]}"
        )


async def compose_picture_book(
    pages,
    full_audio_path: Path,
    srt_path: Path,
    out_path: Path,
    *,
    font_name: str = "Noto Sans CJK SC",
    font_size: int = 28,
    margin_v: int = 60,
) -> None:
    """ffmpeg compose: image sequence (each page image held for its audio+pause
    duration) + concatenated audio + burn-in read-along SRT.

    Style defaults: Noto Sans CJK SC 28pt, bottom-center, white fill + 2px
    black outline + slight shadow — readable on any background and handles
    both CJK and Latin text.
    """
    n = len(pages)
    cmd = ["ffmpeg", "-y"]
    for pg in pages:
        total_dur = pg.audio_duration_sec + pg.pause_after_ms / 1000.0
        cmd.extend(["-loop", "1", "-t", f"{total_dur:.3f}", "-i", pg.image_path])
    cmd.extend(["-i", str(full_audio_path)])

    srt_escaped = str(srt_path).replace(":", r"\:")
    subtitle_style = (
        f"Fontname={font_name},FontSize={font_size},Alignment=2,MarginV={margin_v},"
        "PrimaryColour=&Hffffff&,OutlineColour=&H000000&,Outline=2,Shadow=1"
    )
    video_inputs = "".join(f"[{i}:v]" for i in range(n))
    filter_complex = (
        f"{video_inputs}concat=n={n}:v=1:a=0[concat];"
        f"[concat]subtitles={srt_escaped}:force_style='{subtitle_style}'[v]"
    )
    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[v]",
        "-map", f"{n}:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out_path),
    ])
    result = await asyncio.to_thread(
        subprocess.run, cmd, check=False, capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"picture-book compose failed: {result.stderr.decode('utf-8', errors='replace')[:500]}"
        )
