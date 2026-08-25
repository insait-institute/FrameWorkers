"""HighlightAgent (sub_agents port) — select the best highlight clips from an
EXISTING video (informed by a VideoAnalysis) and cut + assemble them into a
reel. The 'select + cut + assemble reel' core of the 视频精修 cluster.

Ported from agents/highlight: same selection system prompt, but a standalone
async run() (no BaseAgent / descriptor / evaluator / workspace) and the cut +
concat done with LOCAL ffmpeg directly (the inference VideoService's
clip_segment/concat_clips are pure-local-ffmpeg, but instantiating it resolves
a paid gen backend — so we inline the two ffmpeg ops to stay 100% local/free).
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from inference.clients import LLMClient

from .. import DEFAULT_LLM_MODEL
from ..video_analysis.agent import _extract_sample_frames, _ffprobe_duration_sec
from .schema import HighlightClip, HighlightOutput

_MIN_CLIP_S = 2.0
_MAX_CLIP_S = 30.0


_SYSTEM = (
    "You are HighlightAgent: select the best highlight segments "
    "from a video based on given criteria.\n\n"
    "=== YOUR TASK ===\n"
    "You are given evenly-sampled, TIMESTAMPED frames from the video, "
    "the video's exact DURATION, and optionally a structured analysis. "
    "Select the segments that best match the criteria. For each clip:\n"
    "1. clip_id: clip_NNN (3-digit zero-padded, starting at clip_001).\n"
    "2. start_time / end_time: in seconds. Each clip should be "
    "at least 2 seconds and at most 30 seconds, and MUST lie within "
    "[0, DURATION] — never select past the end of the video.\n"
    "3. reason: explain why this segment is a highlight.\n\n"
    "=== SELECTION RULES ===\n"
    "- Select 3-10 clips typically, sorted by position in video.\n"
    "- Clips should not overlap.\n"
    "- Prefer clips that are self-contained and visually interesting.\n"
    "- If VIDEO ANALYSIS was provided AND the criteria targets "
    "narrative / content concepts (plot beats, reversals, emotional "
    "peaks, character interactions), FIRST consider scenes where "
    "`is_climax_candidate` is true, then sort remaining candidates by "
    "`tension_score` descending. Don't blindly pick top-N by tension "
    "for purely visual criteria (action choreography, VFX, kinetic "
    "B-roll) — those can come from anywhere in the video.\n\n"
    "=== OUTPUT FORMAT ===\n"
    "JSON only; no markdown; match the user-message template exactly."
)

_OUTPUT_TEMPLATE = """{
  "content": {
    "criteria": "<the selection criteria applied>",
    "clips": [
      {
        "clip_id": "clip_001",
        "start_time": 5.0,
        "end_time": 12.5,
        "reason": "<why this segment is a highlight>"
      }
    ]
  }
}"""


def _user_prompt(
    criteria: str,
    analysis_json_text: str,
    duration_s: Optional[float] = None,
    frames: Optional[list[tuple[str, float]]] = None,
) -> str:
    parts = [f"Criteria: {criteria or 'best/most interesting moments'}\n\n"]
    if duration_s is not None:
        parts.append(f"VIDEO DURATION: {duration_s:.2f}s — all clip times must lie within [0, {duration_s:.2f}].\n\n")
    if frames:
        ts_lines = "\n".join(
            f"  Frame {i + 1}: timestamp {ts:.2f}s" for i, (_p, ts) in enumerate(frames)
        )
        parts.append(
            f"=== ATTACHED FRAME TIMESTAMPS ===\n"
            f"{len(frames)} sampled frames from the video. Ground your selections "
            f"in what these frames actually show:\n{ts_lines}\n"
            f"=== END ATTACHED FRAME TIMESTAMPS ===\n\n"
        )
    if analysis_json_text:
        parts.append(
            "=== VIDEO ANALYSIS (use for informed selection) ===\n"
            f"{analysis_json_text}\n=== END ANALYSIS ===\n\n"
        )
    parts.append(
        "Select highlight clips in EXACTLY this shape:\n\n"
        f"{_OUTPUT_TEMPLATE}\n\nReturn JSON only."
    )
    return "".join(parts)


def _sanitize(
    clips: list[HighlightClip], duration_s: Optional[float] = None,
) -> list[HighlightClip]:
    """Inline guards (no evaluator/rework): clamp to video bounds + duration,
    sort, drop overlaps. (Without the bounds clamp an out-of-range clip just
    failed in ffmpeg and was silently dropped.)"""
    cleaned: list[HighlightClip] = []
    for c in sorted(clips, key=lambda x: x.start_time):
        if duration_s is not None:
            c.start_time = max(0.0, min(c.start_time, duration_s))
            c.end_time = max(0.0, min(c.end_time, duration_s))
        if c.end_time - c.start_time < _MIN_CLIP_S:
            continue
        if c.end_time - c.start_time > _MAX_CLIP_S:
            c.end_time = c.start_time + _MAX_CLIP_S
        if cleaned and c.start_time < cleaned[-1].end_time:
            continue  # overlaps the previous kept clip → drop
        cleaned.append(c)
    return cleaned


def _cut_clip_sync(video: str, start: float, end: float, out: str) -> bool:
    """ffmpeg cut one segment (stream-copy, keyframe-aligned, fast)."""
    proc = subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", video,
         "-t", f"{max(0.0, end - start):.3f}", "-c", "copy",
         "-movflags", "+faststart", out],
        capture_output=True, check=False, timeout=120,
    )
    return proc.returncode == 0 and Path(out).is_file() and Path(out).stat().st_size > 0


def _concat_reel_sync(clip_paths: list[str], out: str) -> bool:
    """Concat clips into a reel — Attempt 1 stream-copy, Attempt 2 scale+pad re-encode."""
    if len(clip_paths) == 1:
        import shutil
        shutil.copyfile(clip_paths[0], out)
        return True
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for p in clip_paths:
            f.write(f"file '{p}'\n")
        parts_txt = f.name
    base = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", parts_txt]
    a1 = subprocess.run(base + ["-c", "copy", "-movflags", "+faststart", out],
                        capture_output=True, check=False, timeout=300)
    if a1.returncode == 0 and Path(out).is_file() and Path(out).stat().st_size > 0:
        return True
    a2 = subprocess.run(
        base + ["-vf",
                "scale=1280:720:force_original_aspect_ratio=decrease,"
                "pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,setsar=1",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", out],
        capture_output=True, check=False, timeout=600)
    return a2.returncode == 0 and Path(out).is_file() and Path(out).stat().st_size > 0


async def run(
    video_path: str | Path,
    *,
    output_dir: Path,
    analysis: Optional[dict] = None,
    criteria: str = "",
    render: bool = False,
    llm: Optional[LLMClient] = None,
) -> HighlightOutput:
    """Select highlight clips (LLM, informed by ``analysis``); if ``render``, cut +
    assemble them into output_dir/highlight_reel.mp4 with local ffmpeg."""
    video_path = str(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)

    analysis_text = json.dumps(analysis, ensure_ascii=False, indent=2) if analysis else ""
    duration_s = _ffprobe_duration_sec(video_path)
    print(f"[highlight] selecting clips (criteria={criteria or 'best moments'!r}, duration={duration_s})...")
    # Attach timestamped sample frames so the model SEES the video it selects
    # from (the old call sent analysis text only while the system prompt claimed
    # "Given a video"); duration anchors clip times to the real timeline.
    with tempfile.TemporaryDirectory(prefix="fw_highlight_") as frames_dir:
        frames = await asyncio.to_thread(_extract_sample_frames, video_path, frames_dir)
        media = [{"type": "image", "path": fp} for fp, _ts in frames]
        raw = await llm.chat_json(
            _SYSTEM,
            _user_prompt(criteria, analysis_text, duration_s, frames),
            media_attachments=media or None,
        )
    content = raw.get("content", raw)
    clips = _sanitize([HighlightClip(**c) for c in content.get("clips", [])], duration_s)
    out = HighlightOutput(
        criteria=content.get("criteria", criteria),
        clips=clips,
        clip_count=len(clips),
        total_highlight_seconds=sum(max(0.0, c.end_time - c.start_time) for c in clips),
    )
    print(f"[highlight]   {len(clips)} clips · {out.total_highlight_seconds:.1f}s total")

    if render and clips:
        print(f"[highlight] cutting + assembling reel from {len(clips)} clips...")
        clips_dir = output_dir / "clips"
        clips_dir.mkdir(exist_ok=True)

        async def _cut(i: int, c: HighlightClip) -> Optional[str]:
            cp = str(clips_dir / f"{c.clip_id}.mp4")
            ok = await asyncio.to_thread(_cut_clip_sync, video_path, c.start_time, c.end_time, cp)
            return cp if ok else None

        cut_paths = await asyncio.gather(*[_cut(i, c) for i, c in enumerate(clips)])
        survivors = [p for p in cut_paths if p]
        if not survivors:
            raise RuntimeError("highlight: every clip extraction failed (no reel produced)")
        if len(survivors) < len(clips):
            print(f"[highlight]   warn: {len(clips) - len(survivors)} clip(s) failed to cut, dropped")
        reel_path = output_dir / "highlight_reel.mp4"
        ok = await asyncio.to_thread(_concat_reel_sync, survivors, str(reel_path))
        if not ok:
            raise RuntimeError("highlight: reel concat produced no output")
        out.reel_path = str(reel_path)
        print(f"[highlight] OK · {reel_path}")

    (output_dir / "highlight.json").write_text(out.model_dump_json(indent=2), encoding="utf-8")
    return out
