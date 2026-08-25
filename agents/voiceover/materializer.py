"""Voiceover materializer — TTS the authored per-shot VO, place it on the
rendered timeline, emit ONE narrator track + an SRT subtitle track.

Ports the timing/placement CRAFT of ``sub_agents/narration.run_scripted`` (the
authored-VO path) into the agents/ materializer FORM:

  1. ffprobe each rendered shot clip → ACTUAL per-shot durations → cumulative
     shot spans (the real assembled timeline).
  2. TTS each VO line (injected TTS service, voice + voice_instructions).
  3. Per shot, fit its lines into the shot's window [s0, s1]: atempo-compress
     (capped at _MAX_ATEMPO) only when the lines overflow; anchor to the shot
     start; never overlap a prior spill.
  4. Place each line at its global offset into ONE timeline-spanning VO wav
     (ffmpeg adelay + amix + apad). This is a VO-ONLY track — it is NOT mixed
     over the video and NOT ducked/burned here: audio_mix (amix) and compositor
     (libass burn) own those, exactly as for NarratorAgent.

Emits the SAME artifact roles NarratorAgent does, so audio_mix's
``narrator_audio`` label + compositor's ``subtitle_tracks`` label recall them
unchanged:
  * ``aud_voiceover_full`` — the placed narrator wav.
  * ``voiceover_srt``      — SubtitleAgent-shaped track JSON ({content:{tracks:[…]}}).
"""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, TYPE_CHECKING

from ..descriptor import BaseMaterializer, MediaAsset

if TYPE_CHECKING:
    from ..base_agent import MaterializeContext

logger = logging.getLogger(__name__)

VOICEOVER_AUDIO_SYS_ID = "aud_voiceover_full"
VOICEOVER_SRT_SYS_ID = "voiceover_srt"

# Ported from sub_agents/narration (authored-VO path).
_CHARS_PER_SEC = 4.0      # gentle CJK read budget / TTS-duration fallback
_MAX_ATEMPO = 1.6         # beyond this speech gets chipmunky
_MIN_ATEMPO = 1.0
_GAP = 0.25               # silence between consecutive lines
_FALLBACK_SHOT_SEC = 5.0  # used when a clip can't be ffprobed (Mock / missing)


# ─── ffmpeg / ffprobe helpers ───────────────────────────────────────────────

def _ffprobe_duration(path: str) -> float | None:
    """Seconds for an ffprobe-decodable media file, or None on failure
    (a Mock placeholder / missing file is not measurable — the caller falls
    back to an estimate)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            check=True, capture_output=True,
        )
        return float(out.stdout.decode().strip())
    except Exception:
        return None


def _atempo(in_path: Path, out_path: Path, tempo: float) -> bool:
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", str(in_path), "-filter:a", f"atempo={tempo:.4f}", str(out_path)],
            check=False, capture_output=True,
        )
        return r.returncode == 0 and out_path.exists()
    except Exception:
        return False


def _format_srt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:
        ms, s = 0, s + 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _build_srt(cues: list[dict]) -> str:
    """One SRT from placed narrator cues (each {start, end, text}), sorted."""
    ordered = sorted(cues, key=lambda c: c["start"])
    lines: list[str] = []
    for i, c in enumerate(ordered, start=1):
        lines += [str(i), f"{_format_srt_time(c['start'])} --> {_format_srt_time(c['end'])}", c["text"], ""]
    return "\n".join(lines)


def _assemble_vo_track(line_wavs: list[tuple[float, str]], total_dur: float, out_path: Path) -> bool:
    """Place each (global_offset, wav) onto a silent timeline of ``total_dur``
    seconds → one wav (adelay each → amix → apad). VO-only; audio_mix does the
    bed mix/duck downstream."""
    if not line_wavs:
        return False
    cmd = ["ffmpeg", "-y"]
    for _off, w in line_wavs:
        cmd += ["-i", w]
    chains, labels = [], []
    for i, (off, _w) in enumerate(line_wavs):
        delay_ms = int(round(off * 1000))
        chains.append(
            f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,"
            f"adelay={delay_ms}:all=1[d{i}]"
        )
        labels.append(f"[d{i}]")
    n = len(line_wavs)
    if n > 1:
        chains.append("".join(labels) + f"amix=inputs={n}:duration=longest:normalize=0[m]")
    else:
        chains.append(f"{labels[0]}anull[m]")
    chains.append(f"[m]apad=whole_dur={max(total_dur, 0.1):.3f}[out]")
    cmd += ["-filter_complex", ";".join(chains), "-map", "[out]",
            "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(out_path)]
    try:
        r = subprocess.run(cmd, check=False, capture_output=True)
        if r.returncode != 0:
            logger.error("[voiceover] VO-track assembly failed: %s",
                         r.stderr.decode("utf-8", errors="replace")[:400])
            return False
        return out_path.exists()
    except Exception as exc:
        logger.error("[voiceover] VO-track assembly error: %s", exc)
        return False


_SHOT_RE = re.compile(r"(sh_\d{3})")


def _shot_id_of(entry: Any) -> str:
    """Extract sh_NNN from a clip reference's scope (``shot:sh_001``) or caption
    (``… sys_id clip_sh_001 …``)."""
    for field in ("scope", "caption", "path"):
        m = _SHOT_RE.search(str(getattr(entry, field, "") or ""))
        if m:
            return m.group(1)
    return ""


class VoiceoverMaterializer(BaseMaterializer):
    """TTS + place the authored per-shot VO into a narrator track + SRT."""

    def __init__(self, tts_service: Any) -> None:
        self.tts = tts_service

    async def materialize(
        self,
        ctx: "MaterializeContext",
        asset_dict: dict[str, Any],
    ) -> list[MediaAsset]:
        content = asset_dict.get("content", {}) or {}
        voice = str(content.get("voice", "") or "")
        voice_instructions = str(content.get("voice_instructions", "") or "")
        shots = [s for s in (content.get("shots", []) or []) if isinstance(s, dict)]
        if not shots:
            raise RuntimeError("VoiceoverMaterializer: no shots in content")

        typed_input = ctx.typed_input
        clips = list(getattr(typed_input, "shot_clips", []) or [])
        clip_path_by_shot: dict[str, str] = {}
        for c in clips:
            sid = _shot_id_of(c)
            path = str(getattr(c, "path", "") or "").strip()
            if sid and path:
                clip_path_by_shot[sid] = path

        # ── 1. Shot spans from ACTUAL rendered durations (ffprobe; fallback) ──
        spans: list[tuple[str, float, float]] = []
        acc = 0.0
        for s in shots:
            sid = str(s.get("shot_id", "") or "").strip()
            dur = None
            if sid in clip_path_by_shot:
                dur = _ffprobe_duration(clip_path_by_shot[sid])
            if dur is None:
                dur = _FALLBACK_SHOT_SEC
                logger.info("[voiceover] %s: no ffprobe-able clip, using %.1fs fallback", sid, dur)
            spans.append((sid, acc, acc + dur))
            acc += dur
        total_dur = acc

        with tempfile.TemporaryDirectory(prefix="voiceover_") as d:
            dpath = Path(d)

            # ── 2. TTS each line (parallel) ──
            # line entries: {shot_id, idx, text, wav, dur}
            entries: list[dict[str, Any]] = []
            for s in shots:
                sid = str(s.get("shot_id", "") or "").strip()
                for i, line in enumerate(s.get("vo_lines", []) or []):
                    line = str(line or "").strip()
                    if line:
                        entries.append({"shot_id": sid, "idx": i, "text": line})
            if not entries:
                raise RuntimeError("VoiceoverMaterializer: no VO lines to synthesize")

            async def _tts(e: dict) -> None:
                wav = dpath / f"{e['shot_id']}_{e['idx']}.wav"
                result = await self.tts.generate_speech(
                    text=e["text"], voice=voice or None,
                    instructions=voice_instructions or None, response_format="wav",
                )
                wav.write_bytes(result.bytes)
                e["wav"] = str(wav)
                dur = _ffprobe_duration(str(wav))
                # Mock TTS returns an unmeasurable placeholder → estimate by chars.
                e["dur"] = dur if dur is not None else max(0.6, len(e["text"]) / _CHARS_PER_SEC)

            await asyncio.gather(*[_tts(e) for e in entries])

            # ── 3. Place per shot: fit lines into the shot window, anchor to s0 ──
            placed: list[tuple[float, str]] = []   # (global_offset, wav) for the track
            cues: list[dict] = []                   # {start, end, text} for the SRT
            prev_end = 0.0
            for sid, s0, s1 in spans:
                shot_entries = [e for e in entries if e["shot_id"] == sid]
                if not shot_entries:
                    continue
                window = max(0.1, s1 - s0)
                raw = sum(e["dur"] for e in shot_entries) + _GAP * (len(shot_entries) - 1)
                tempo = min(_MAX_ATEMPO, max(_MIN_ATEMPO, raw / window))
                t = max(s0, prev_end)
                for e in shot_entries:
                    wav, dur = e["wav"], e["dur"]
                    if tempo > 1.0:
                        fitted = dpath / f"{e['shot_id']}_{e['idx']}_fit.wav"
                        if _atempo(Path(wav), fitted, tempo):
                            wav = str(fitted)
                            d2 = _ffprobe_duration(wav)
                            dur = d2 if d2 is not None else dur / tempo
                    placed.append((round(t, 3), wav))
                    cues.append({"start": round(t, 3), "end": round(t + dur, 3), "text": e["text"]})
                    t = t + dur + _GAP
                prev_end = t
            if prev_end > total_dur + 0.5:
                logger.info("[voiceover] VO runs to %.1fs vs timeline %.1fs (over %.1fx compression — trim VO notes)",
                            prev_end, total_dur, _MAX_ATEMPO)

            # ── 4. Assemble the VO-only timeline track ──
            track_path = dpath / "voiceover_full.wav"
            if not _assemble_vo_track(placed, max(total_dur, prev_end), track_path):
                raise RuntimeError("VoiceoverMaterializer: failed to assemble the VO track")
            track_bytes = track_path.read_bytes()

        srt_text = _build_srt(cues)
        # SubtitleAgent-shaped envelope (compositor subtitle_tracks reads this).
        import json
        # Tag the track with the spoken (voiceover) language so the compositor
        # can burn ONLY the requested subtitle_language: when this VO is in the
        # source language and a translation is also routed in, the compositor
        # drops this track and keeps the translation (no double subtitles).
        lang = str(content.get("language") or "").strip()
        srt_envelope = {"content": {"tracks": [{"language": lang or "und", "srt_text": srt_text}]}}

        logger.info("[voiceover] %d line(s) across %d shot(s) → %s + %s",
                    len(cues), len(spans), VOICEOVER_AUDIO_SYS_ID, VOICEOVER_SRT_SYS_ID)
        return [
            MediaAsset(sys_id=VOICEOVER_AUDIO_SYS_ID, data=track_bytes, extension="wav", uri_holder={}),
            MediaAsset(
                sys_id=VOICEOVER_SRT_SYS_ID,
                data=json.dumps(srt_envelope, ensure_ascii=False, indent=2).encode("utf-8"),
                extension="json", uri_holder={},
            ),
        ]
