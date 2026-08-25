"""Evidence extraction for video review: time-ordered frame sampling + a speech
transcript. Both are cheap and feed the pointed-VLM evaluator the same way
keyframe evidence (images) is attached — frames as image attachments, the
transcript as text. ffmpeg/ffprobe run in a thread so parallel per-shot review
doesn't block the event loop.
"""
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Optional

from inference.clients import LLMClient

from ..subtitle.agent import transcribe_segments


def _probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float((out.stdout or "").strip())
    except (ValueError, TypeError):
        return 0.0


def _extract_frames(clip_path: Path, fps: float, max_frames: int, out_dir: Path, width: int) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = _probe_duration(clip_path)
    if dur <= 0:  # unprobeable → single grab so the evaluator still gets one frame
        p = out_dir / "f00.png"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip_path),
             "-frames:v", "1", "-vf", f"scale={width}:-1", str(p)], check=False,
        )
        return [str(p)] if p.exists() else []
    # ~fps frames per second of the clip: n = round(duration × fps), capped at
    # max_frames. Sample the MIDPOINTS of n equal slices → spans the clip, skips
    # the very-first / very-last frame (often a hard cut / black).
    n = max(1, min(max_frames, round(dur * fps)))
    paths: list[str] = []
    for i in range(n):
        t = dur * (i + 0.5) / n
        p = out_dir / f"f{i:02d}.png"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.3f}",
             "-i", str(clip_path), "-frames:v", "1", "-vf", f"scale={width}:-1", str(p)],
            check=False,
        )
        if p.exists():
            paths.append(str(p))
    return paths


async def sample_frames(clip_path, *, fps: float = 1.0, max_frames: int = 30, width: int = 512, out_dir=None) -> list[str]:
    """Return paths to frames sampled in time order at ``fps`` frames per second of
    the clip (≈ one per second by default), capped at ``max_frames``. Scaled to
    ``width`` px wide to keep the VLM payload small. Frames go next to the clip in
    ``_review_<stem>/`` (overwritten each run) unless ``out_dir`` is given.
    """
    clip_path = Path(clip_path)
    out_dir = Path(out_dir) if out_dir else clip_path.parent / f"_review_{clip_path.stem}"
    return await asyncio.to_thread(_extract_frames, clip_path, fps, max_frames, out_dir, width)


async def clip_speech_text(clip_path, *, llm: Optional[LLMClient] = None) -> str:
    """Whisper ASR of the clip's audio → joined speech text, or '' if silent.

    Used for the audio rules: a no-dialogue shot whose transcript is non-empty
    has invented speech; a dialogue shot's transcript language can be checked.
    """
    try:
        cues = await transcribe_segments(Path(clip_path), llm=llm)
    except Exception:
        return ""
    return " ".join((c.get("text") or "").strip() for c in cues if c.get("text")).strip()
