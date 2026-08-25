"""VideoAnalysisAgent (sub_agents port) — deep structured analysis of an
EXISTING user video. The INGEST + ANALYZE entry of the 视频精修 cluster.

ffprobe the duration → ffmpeg-extract evenly-spaced still frames covering the
WHOLE video → attach as image inputs (with timestamps quoted) to a vision LLM →
structured scene segments (boundaries / mood / tension / climax) + a summary.
(Inline-video attachment caps at ~20MB and ~1fps, silently truncating long
clips; full-duration stills trade motion fidelity for full coverage — the task
is frame-level, not motion-level.)

Ported from agents/video_analysis: same system prompt + frame sampling, but a
standalone async run() (no BaseAgent / descriptor / evaluator / workspace), a
local Pydantic schema, and output written to a file — mirroring sub_agents
narration / upscale / subtitle.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from inference.clients import LLMClient

from .. import DEFAULT_LLM_MODEL
from .schema import SceneSegment, VideoAnalysisOutput, VideoSummary

# Sampling: one frame every _FRAME_SAMPLE_INTERVAL_SEC, clamped to
# [_FRAME_MIN_COUNT, _FRAME_MAX_COUNT].
_FRAME_SAMPLE_INTERVAL_SEC = 2.0
_FRAME_MIN_COUNT = 8
_FRAME_MAX_COUNT = 30


def _ffprobe_duration_sec(video_path: str) -> Optional[float]:
    """Video duration in seconds, or None if ffprobe missing / unreadable."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            capture_output=True, check=False, text=True, timeout=15,
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0:
        return None
    try:
        d = float((proc.stdout or "").strip())
    except ValueError:
        return None
    return d if d > 0 else None


def _extract_sample_frames(video_path: str, out_dir: str) -> list[tuple[str, float]]:
    """ffmpeg-extract evenly-spaced still frames covering the entire video.
    Returns ``[(frame_path, timestamp_sec), ...]`` (empty when ffprobe/ffmpeg fail)."""
    duration = _ffprobe_duration_sec(video_path)
    if duration is None:
        return []
    target_n = int(round(duration / _FRAME_SAMPLE_INTERVAL_SEC))
    target_n = max(_FRAME_MIN_COUNT, min(_FRAME_MAX_COUNT, target_n))
    epsilon = min(0.5, duration * 0.05)
    if target_n == 1 or duration <= 2 * epsilon:
        timestamps = [duration / 2.0]
    else:
        step = (duration - 2 * epsilon) / (target_n - 1)
        timestamps = [epsilon + i * step for i in range(target_n)]

    frames: list[tuple[str, float]] = []
    for i, ts in enumerate(timestamps, start=1):
        out_path = os.path.join(out_dir, f"frame_{i:03d}.png")
        proc = subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.3f}", "-i", video_path,
             "-vframes", "1", "-q:v", "2", out_path],
            capture_output=True, check=False, text=True, timeout=30,
        )
        if proc.returncode == 0 and os.path.isfile(out_path):
            frames.append((out_path, ts))
    return frames


_SYSTEM = (
    "You are VideoAnalysisAgent: analyze video content and produce "
    "a structured breakdown.\n\n"
    "=== INPUT FORMAT ===\n"
    "You receive a sequence of evenly-spaced sampled frames "
    "covering the ENTIRE source video, NOT the raw video itself. "
    "The user message lists each frame's timestamp (in seconds "
    "from video start). Use those timestamps to anchor scene "
    "boundaries (start_time / end_time) in your output. Frames "
    "between the samples are not provided — describe what you "
    "see across consecutive samples AS A SCENE rather than as "
    "discrete frames; if the visual content is similar across "
    "many adjacent samples, that is one continuous scene "
    "spanning their timestamp range.\n\n"
    "=== YOUR TASK ===\n"
    "Analyze the provided sampled frames and produce:\n"
    "1. A high-level video_summary with title, summary, genre, and "
    "language detection (note: language detection from frames "
    "alone is unreliable when there's no on-screen text — emit "
    "empty string when uncertain).\n"
    "2. A list of scene segments with detected boundaries, visual "
    "descriptions, settings, mood, and entities.\n\n"
    "=== SCENE DETECTION RULES ===\n"
    "1. A scene changes when there's a significant shift in "
    "location, time, or visual content (not just camera angle).\n"
    "2. scene_id format: scene_NNN (3-digit zero-padded, starting "
    "at scene_001).\n"
    "3. Timestamps should be in seconds with one decimal place.\n"
    "4. Description should capture WHAT HAPPENS visually, not just "
    "what's there (actions, movements, interactions).\n"
    "5. Entities: list specific people (by appearance if name "
    "unknown), objects, animals that are prominent in the scene.\n"
    "6. tension_score: 0.0-1.0 scalar for narrative / dramatic "
    "intensity. Calibration - quiet dialogue / exposition ~0.1-0.3, "
    "rising conflict / suspense ~0.4-0.6, action peaks / emotional "
    "climaxes / shocking reversals ~0.7-1.0.\n"
    "7. is_climax_candidate: true ONLY for scenes that look like "
    "climaxes, major reversals, or emotional peaks of the whole "
    "video. Typically 1-3 per video; emit zero for slice-of-life / "
    "purely informational footage with no dramatic arc. Use "
    "sparingly.\n\n"
    "=== OUTPUT FORMAT ===\n"
    "JSON only; no markdown; match the user-message template exactly."
)

_OUTPUT_TEMPLATE = """{
  "content": {
    "video_summary": {
      "title": "<suggested title>",
      "summary": "<2-4 sentence overall summary>",
      "genre": "<genre/category>",
      "language": "<detected spoken language or empty>"
    },
    "scenes": [
      {
        "scene_id": "scene_001",
        "start_time": 0.0,
        "end_time": 10.5,
        "description": "<visual description of what happens in this scene>",
        "setting": "<location / environment>",
        "mood": "<emotional tone>",
        "entities": ["<person/object 1>", "<person/object 2>"],
        "tension_score": 0.3,
        "is_climax_candidate": false
      }
    ]
  }
}"""


def _user_prompt(video_path: str, frames: list[tuple[str, float]]) -> str:
    if frames:
        ts_lines = "\n".join(
            f"  Frame {i + 1}: timestamp {ts:.2f}s"
            for i, (_p, ts) in enumerate(frames)
        )
        timing = (
            f"\n=== ATTACHED FRAME TIMESTAMPS ===\n"
            f"{len(frames)} sampled frames covering ~{frames[-1][1]:.1f}s of "
            f"source video. Anchor scene boundaries to these timestamps:\n"
            f"{ts_lines}\n=== END ATTACHED FRAME TIMESTAMPS ===\n\n"
        )
    else:
        timing = ""
    return (
        f"Analyze this video: {video_path}\n{timing}"
        "Produce a structured analysis in EXACTLY this shape:\n\n"
        f"{_OUTPUT_TEMPLATE}\n\nReturn JSON only."
    )


async def run(
    video_path: str | Path,
    *,
    output_dir: Path,
    llm: Optional[LLMClient] = None,
    model: Optional[str] = None,
) -> VideoAnalysisOutput:
    """Analyze an existing video into structured scenes; write video_analysis.json."""
    video_path = str(video_path)
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"video_analysis: no such video {video_path!r}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    llm = llm or LLMClient(model=model or DEFAULT_LLM_MODEL)

    print(f"[video_analysis] sampling frames from {video_path} ...")
    with tempfile.TemporaryDirectory(prefix="fw_video_analysis_") as frames_dir:
        frames = await asyncio.to_thread(_extract_sample_frames, video_path, frames_dir)
        print(f"[video_analysis]   {len(frames)} frames → vision LLM scene analysis")
        media = [{"type": "image", "path": fp} for fp, _ts in frames]
        raw = await llm.chat_json(
            _SYSTEM, _user_prompt(video_path, frames), media_attachments=media or None,
        )

    content = raw.get("content", raw)
    vs = content.get("video_summary", {})
    out = VideoAnalysisOutput(
        video_summary=VideoSummary(**{k: vs.get(k, "") for k in ("title", "summary", "genre", "language")}),
        scenes=[SceneSegment(**s) for s in content.get("scenes", [])],
    )
    # pure-derived: ffprobe is ground truth for duration; count scenes/entities.
    out.scene_count = len(out.scenes)
    out.entity_count = sum(len(s.entities) for s in out.scenes)
    ff_dur = _ffprobe_duration_sec(video_path)
    if ff_dur is not None:
        out.video_summary.duration_seconds = ff_dur

    (output_dir / "video_analysis.json").write_text(out.model_dump_json(indent=2), encoding="utf-8")
    print(f"[video_analysis] OK · {out.scene_count} scenes · {out.video_summary.duration_seconds:.1f}s")
    return out
