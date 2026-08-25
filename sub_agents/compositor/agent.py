"""CompositorAgent (sub_agents port) — final polish of a video: color grade +
subtitle burn-in + audio mux, in ONE ffmpeg pass.

The 'color / audio / subtitle polish' stage of the 视频精修 cluster. Reuses the
canonical inference ``CompositorService.compose`` ffmpeg recipe directly (pure
LOCAL ffmpeg, free — no gen backend, instantiated directly so it never mocks)
rather than reimplementing it; this is the thin sub_agents wrapper: direct file
paths in, a written file out (like upscale.run).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

from inference.generation.compositor_service import CompositorService


async def run(
    video_path: Union[str, Path],
    *,
    out_path: Union[str, Path],
    audio_path: Optional[Union[str, Path]] = None,
    srt_paths: Optional[list[Union[str, Path]]] = None,
    color_grade: Optional[dict] = None,
    subtitle_style: Optional[dict] = None,
    resolution: str = "1920x1080",
    fps: int = 30,
) -> Path:
    """Color-grade + burn subtitles + mux audio into ``out_path`` (one ffmpeg pass).

    color_grade   : {'brightness':float,'contrast':float,'saturation':float}
                    (each roughly [-0.1, 0.1]); omit / empty → no grade.
    subtitle_style: {'font_size':int,'font_color':hex,'outline_color':hex,'font_name':str}.
    srt_paths     : SRT files to burn in (multiple = stacked, e.g. bilingual);
                    read into blobs here. None / [] → no subtitles.
    audio_path    : optional audio track to mux over the video.
    """
    video_path = str(video_path)
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"compositor: no such video {video_path!r}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    srt_blobs: list[str] = []
    for p in (srt_paths or []):
        try:
            srt_blobs.append(Path(p).read_text(encoding="utf-8"))
        except OSError:
            pass  # a missing/unreadable SRT is just skipped (no subtitle track)

    plan = {
        "color_grade": color_grade or {},
        "subtitle_style": subtitle_style or {},
        "output_resolution": resolution,
        "output_fps": fps,
    }
    print(
        f"[compositor] polish {Path(video_path).name} → {out_path.name} "
        f"(grade={'y' if color_grade else 'n'}, subs={len(srt_blobs)}, "
        f"audio={'y' if audio_path else 'n'})"
    )
    data = await CompositorService().compose(
        video_path=video_path,
        audio_path=str(audio_path) if audio_path else "",
        subtitle_srts=srt_blobs,
        plan=plan,
    )
    out_path.write_bytes(data)
    print(f"[compositor] OK · {out_path} ({len(data)} bytes)")
    return out_path
