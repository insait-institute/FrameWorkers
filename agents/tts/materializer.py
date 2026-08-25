"""Narrator materializer — TTS each line, concat with pauses, emit SRT + timing.

Produces three registered artifacts per run:

  * ``aud_narrator_full``        — concatenated narrator wav
  * ``narrator_srt``             — subtitle track JSON wrapping a per-line
                                   timed SRT (same shape SubtitleAgent
                                   emits, so Compositor consumes it via
                                   the ``subtitle_tracks`` label without
                                   special-casing)
  * ``narrator_segment_timing``  — per-segment start/end/duration JSON,
                                   consumed by the slideshow compositor
                                   via the ``segment_timing`` label to
                                   align each illustration to its
                                   narrated duration

Also stamps ``clips`` / ``segment_timings`` / ``srt_text`` /
``total_duration_sec`` back onto ``asset_dict`` so the persisted
snapshot carries the full timing view for debug / replay tools.
"""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import subprocess
import tempfile
import wave
from typing import Any, TYPE_CHECKING

from ..base_agent import DEFAULT_ASSET_RETRIES
from ..descriptor import BaseMaterializer, MediaAsset
from inference.generation._srt import segments_to_srt
from inference.generation.audio_generators.service import AudioService

if TYPE_CHECKING:
    from ..base_agent import MaterializeContext

logger = logging.getLogger(__name__)


# Stable sys_ids for the three standalone artifacts.
NARRATOR_AUDIO_SYS_ID = "aud_narrator_full"
NARRATOR_SRT_SYS_ID = "narrator_srt"
NARRATOR_SEGMENT_TIMING_SYS_ID = "narrator_segment_timing"

# Silence wav (stereo 44.1kHz PCM16) parameters — match AudioService._ffmpeg_run's
# output format so concat inputs line up. Keep fixed so pause silence and TTS
# outputs both pass through ffmpeg without resample drift.
_SILENCE_SAMPLE_RATE = 44100
_SILENCE_CHANNELS = 2
_SILENCE_SAMPLE_WIDTH = 2  # 16-bit


def _audio_duration_sec(audio_bytes: bytes) -> float:
    """Return duration in seconds for any ffmpeg-decodable audio blob.

    Why not ``wave.open``: fal's Minimax TTS returns MPEG audio (mp3
    payload, audio/mpeg content-type) even when we request ``wav``, and
    Python's ``wave`` module only parses real RIFF/WAVE containers. It
    raises on mp3 bytes, and silently returning 0 there made every clip's
    ``end_sec == start_sec`` — the L3 asset check caught it, but only
    after wasting 3 retries.

    Strategy: try ``wave`` first (cheap, zero-subprocess on real WAV);
    fall back to ``ffprobe`` for anything else (catches mp3, m4a, ogg
    — the universe ``AudioService._ffmpeg_concat`` already decodes
    downstream).
    """
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return frames / float(rate)
    except Exception:
        pass

    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        logger.warning(
            "NarratorMaterializer: non-WAV audio and no ffprobe found "
            "— falling back to 0s duration (timing will be wrong)",
        )
        return 0.0

    tmp = tempfile.NamedTemporaryFile(
        suffix=".audio", delete=False, prefix="fw_narrator_dur_",
    )
    try:
        tmp.write(audio_bytes)
        tmp.close()
        proc = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                tmp.name,
            ],
            capture_output=True, text=True, timeout=10, check=False,
        )
        out = (proc.stdout or "").strip()
        if not out:
            logger.warning(
                "NarratorMaterializer: ffprobe returned empty duration "
                "(stderr: %s)", (proc.stderr or "").strip()[-200:],
            )
            return 0.0
        return float(out)
    except Exception as exc:
        logger.warning("NarratorMaterializer: ffprobe failed: %s", exc)
        return 0.0
    finally:
        try:
            os.remove(tmp.name)
        except OSError:
            pass


def _silence_wav_bytes(duration_sec: float) -> bytes:
    """Generate a silent wav blob of the given duration."""
    n_frames = max(0, int(round(duration_sec * _SILENCE_SAMPLE_RATE)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(_SILENCE_CHANNELS)
        wf.setsampwidth(_SILENCE_SAMPLE_WIDTH)
        wf.setframerate(_SILENCE_SAMPLE_RATE)
        wf.writeframes(b"\x00" * n_frames * _SILENCE_CHANNELS * _SILENCE_SAMPLE_WIDTH)
    return buf.getvalue()


def _clips_with_text(
    clips: list[dict[str, Any]], id_to_text: dict[str, str],
) -> list[dict[str, Any]]:
    """Enrich clip entries with their text, in segments_to_srt's expected shape.

    NarratorMaterializer keeps ``clips`` and ``id_to_text`` side-by-side
    for per-line timestamp bookkeeping; the SRT renderer wants a single
    list of ``{start_sec, end_sec, text}`` dicts. This zips them so the
    shared helper can run unchanged.
    """
    out: list[dict[str, Any]] = []
    for clip in clips:
        line_id = str(clip.get("line_id", "") or "")
        out.append({
            "start_sec": clip.get("start_sec", 0.0),
            "end_sec": clip.get("end_sec", 0.0),
            "text": id_to_text.get(line_id, ""),
        })
    return out


class NarratorMaterializer(BaseMaterializer):

    def __init__(
        self,
        audio_service: AudioService,
        transcription_service: Any = None,
    ) -> None:
        self.svc = audio_service
        # STT backend, used ONLY in supplied-audio mode (real timestamps for a
        # user-supplied track). None in TTS-only contexts (unit tests) — mode is
        # never entered without a supplied_audio_path anyway.
        self.stt_svc = transcription_service

    async def materialize(
        self,
        ctx: "MaterializeContext",
        asset_dict: dict[str, Any],
    ) -> list[MediaAsset]:
        content = asset_dict.get("content", {}) or {}
        lines = content.get("lines", []) or []
        language = str(content.get("language", "") or "").strip()
        if not lines:
            raise RuntimeError("NarratorMaterializer: empty lines worklist")

        ti = ctx.typed_input

        # SUPPLIED-AUDIO MODE: a user uploaded their own narration / podcast /
        # recitation. Do NOT TTS — transcribe THAT track for real per-segment
        # timestamps, time the slideshow to them, and mux it as the voiceover.
        supplied_audio_path = str(getattr(ti, "supplied_audio_path", "") or "").strip()
        if supplied_audio_path:
            (full_audio, clips, segment_timings, srt_text,
             total_duration, speaker_used, language) = await self._from_supplied_audio(
                lines, language, supplied_audio_path,
            )
            return self._emit(
                asset_dict, content, full_audio, clips, segment_timings,
                srt_text, total_duration, speaker_used, language,
            )

        # The upstream creative head's narrator-voice decision rides the typed
        # channel (typed_input.voice / .voice_instructions, populated by
        # build_input from the recalled voice-spec artifact). Pass it to the TTS
        # engine VERBATIM — it never passed through this agent's LLM. Empty for
        # the plain IllustratedStoryAgent chain → voice=None + instructions="" (the
        # exact behavior before this channel existed).
        voice = str(getattr(ti, "voice", "") or "")
        voice_instructions = str(getattr(ti, "voice_instructions", "") or "")

        # --- 1. TTS each line; measure duration; insert pause silence ---
        concat_blobs: list[bytes] = []
        clips: list[dict[str, Any]] = []
        id_to_text: dict[str, str] = {}
        cursor = 0.0

        speaker_used = ""
        for i, line in enumerate(lines):
            if not isinstance(line, dict):
                continue
            line_id = str(line.get("line_id", "") or "")
            segment_id = str(line.get("segment_id", "") or "")
            text = str(line.get("text", "") or "").strip()
            pause_ms = int(line.get("pause_after_ms", 0) or 0)

            if not text:
                logger.warning("NarratorMaterializer: line[%d] %s has empty text", i, line_id)
                continue

            id_to_text[line_id] = text

            # Per-line partial-resume retry: TTS gen can transiently fail
            # (network / rate-limit / occasional voice service errors).
            # Exhaustion raises so the outer run loop catches and retries
            # the whole step with rework_notes.
            last_exc: Exception | None = None
            result = None
            wav_bytes: bytes | None = None
            for attempt in range(1, DEFAULT_ASSET_RETRIES + 1):
                try:
                    result = await self.svc.generate_speech(
                        text=text,
                        voice=(voice or None),
                        instructions=voice_instructions,
                    )
                    wav_bytes = result.bytes or b""
                    if wav_bytes:
                        break
                    last_exc = RuntimeError("generate_speech returned empty bytes")
                except Exception as exc:
                    last_exc = exc
                logger.warning(
                    "[attempt %d/%d] NarratorMaterializer: TTS failed for "
                    "%s (%s): %s",
                    attempt, DEFAULT_ASSET_RETRIES, line_id, segment_id, last_exc,
                )

            if not wav_bytes:
                raise RuntimeError(
                    f"NarratorMaterializer: TTS for {line_id} ({segment_id}) "
                    f"failed after {DEFAULT_ASSET_RETRIES} attempts: {last_exc}"
                )

            concat_blobs.append(wav_bytes)
            dur = _audio_duration_sec(wav_bytes)
            if not speaker_used:
                # resolved_payload is a Mock/AudioService extra, NOT part of the TTS
                # interface contract (GeminiTTSService._Result exposes only .bytes),
                # so access it defensively — the real TTS backend has no such attr.
                rp = getattr(result, "resolved_payload", None)
                speaker_used = (rp or {}).get("voice", "") if rp else ""

            start = cursor
            end = cursor + dur
            clips.append({
                "line_id": line_id,
                "segment_id": segment_id,
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "duration_sec": round(dur, 3),
            })
            cursor = end

            if pause_ms > 0:
                silence = _silence_wav_bytes(pause_ms / 1000.0)
                concat_blobs.append(silence)
                cursor += pause_ms / 1000.0

        if not concat_blobs:
            # Reached when ``lines`` had only non-dict entries or empty text
            # — TTS retry loop above already raises on real gen failure, so
            # this remaining case is a chain-config failure (no usable line
            # text routed in). Raise rather than emit no audio silently.
            raise RuntimeError(
                "NarratorMaterializer: no TTS blobs produced — every line "
                "had empty text or non-dict shape"
            )

        # --- 2. Concatenate all TTS + silence blobs into one wav ---
        if len(concat_blobs) == 1:
            full_audio = concat_blobs[0]
        else:
            full_audio = AudioService._ffmpeg_concat(concat_blobs) or b"".join(concat_blobs)

        total_duration = round(cursor, 3)

        # --- 3. Aggregate per-segment timing from per-line clips ---
        segment_timings: list[dict[str, Any]] = []
        seg_order: list[str] = []
        seg_to_clips: dict[str, list[dict[str, Any]]] = {}
        for clip in clips:
            sid = clip.get("segment_id", "")
            if sid and sid not in seg_to_clips:
                seg_order.append(sid)
            seg_to_clips.setdefault(sid, []).append(clip)

        for sid in seg_order:
            members = seg_to_clips[sid]
            if not members:
                continue
            start = min(c["start_sec"] for c in members)
            end = max(c["end_sec"] for c in members)
            # Include the trailing pause of the last member line so the
            # illustration stays until the next segment's first line kicks in.
            last = max(members, key=lambda c: c["end_sec"])
            last_pause_ms = 0
            for raw_line in lines:
                if isinstance(raw_line, dict) and raw_line.get("line_id") == last["line_id"]:
                    last_pause_ms = int(raw_line.get("pause_after_ms", 0) or 0)
                    break
            end_with_tail = end + last_pause_ms / 1000.0
            segment_timings.append({
                "segment_id": sid,
                "start_sec": round(start, 3),
                "end_sec": round(end_with_tail, 3),
                "duration_sec": round(end_with_tail - start, 3),
                "line_ids": [c["line_id"] for c in members],
            })

        # --- 4. Build SRT from per-line clips ---
        srt_text = segments_to_srt(_clips_with_text(clips, id_to_text))

        return self._emit(
            asset_dict, content, full_audio, clips, segment_timings,
            srt_text, total_duration, speaker_used, language,
        )

    # ------------------------------------------------------------------
    # Shared stamp + emit (both TTS and supplied-audio modes end here)
    # ------------------------------------------------------------------
    def _emit(
        self,
        asset_dict: dict[str, Any],
        content: dict[str, Any],
        full_audio: bytes,
        clips: list[dict[str, Any]],
        segment_timings: list[dict[str, Any]],
        srt_text: str,
        total_duration: float,
        speaker_used: str,
        language: str,
    ) -> list[MediaAsset]:
        # --- 5. Stamp back onto asset_dict so persisted JSON carries the view ---
        content["clips"] = [
            {k: v for k, v in c.items() if k != "segment_id"}  # schema.clips doesn't carry segment_id
            for c in clips
        ]
        content["segment_timings"] = segment_timings
        content["srt_text"] = srt_text
        content["total_duration_sec"] = total_duration
        content["speaker"] = speaker_used or content.get("speaker", "")
        metrics = asset_dict.setdefault("metrics", {})
        metrics["total_duration_sec"] = total_duration

        # --- 6. Emit three registered artifacts ---
        audio_uri_holder: dict[str, Any] = {}
        srt_uri_holder: dict[str, Any] = {}
        timing_uri_holder: dict[str, Any] = {}

        # SubtitleAgent-compatible wrapper so the compositor picks up the
        # SRT via the ``subtitle_tracks`` label with no special-casing.
        srt_envelope = {
            "content": {
                "tracks": [
                    {"language": language or "und", "srt_text": srt_text},
                ],
            },
        }
        timing_envelope = {
            "content": {
                "total_duration_sec": total_duration,
                "segment_timings": segment_timings,
            },
        }

        return [
            MediaAsset(
                sys_id=NARRATOR_AUDIO_SYS_ID,
                data=full_audio,
                extension="wav",
                uri_holder=audio_uri_holder,
            ),
            MediaAsset(
                sys_id=NARRATOR_SRT_SYS_ID,
                data=json.dumps(srt_envelope, ensure_ascii=False, indent=2).encode("utf-8"),
                extension="json",
                uri_holder=srt_uri_holder,
            ),
            MediaAsset(
                sys_id=NARRATOR_SEGMENT_TIMING_SYS_ID,
                data=json.dumps(timing_envelope, ensure_ascii=False, indent=2).encode("utf-8"),
                extension="json",
                uri_holder=timing_uri_holder,
            ),
        ]

    # ------------------------------------------------------------------
    # Supplied-audio mode: timing from a user-uploaded track (no TTS)
    # ------------------------------------------------------------------
    async def _from_supplied_audio(
        self,
        lines: list[dict[str, Any]],
        language: str,
        supplied_audio_path: str,
    ) -> tuple[bytes, list, list, str, float, str, str]:
        """Drive slideshow timing from a user-SUPPLIED audio track.

        Transcribe the track for a real timeline, distribute that timeline
        across the script's segments (proportional to each segment's text
        length, snapped to real ASR-segment boundaries), pass the supplied audio
        through as the voiceover, and build the SRT from the script's own line
        text at the aligned times. No TTS is synthesized.
        """
        if self.stt_svc is None:
            raise RuntimeError(
                "NarratorMaterializer: supplied-audio mode needs an STT service"
            )
        with open(supplied_audio_path, "rb") as fh:
            full_audio = fh.read()
        if not full_audio:
            raise RuntimeError(
                f"NarratorMaterializer: supplied audio is empty: {supplied_audio_path}"
            )

        # --- 1. ASR the supplied track for a real timeline ---
        result = await self.stt_svc.transcribe(supplied_audio_path)
        asr_segs = [
            (float(s.start), float(s.end), str(s.text or ""))
            for s in (getattr(result, "segments", None) or [])
            if float(getattr(s, "end", 0.0)) > float(getattr(s, "start", 0.0))
        ]
        language = language or str(getattr(result, "language", "") or "").strip()

        audio_dur = _audio_duration_sec(full_audio)
        if audio_dur <= 0.0 and asr_segs:
            audio_dur = asr_segs[-1][1]

        # --- 2. Group the script into ordered segments + their lines ---
        seg_order: list[str] = []
        seg_lines: dict[str, list[dict[str, Any]]] = {}
        for line in lines:
            if not isinstance(line, dict):
                continue
            sid = str(line.get("segment_id", "") or "")
            if not sid:
                continue
            if sid not in seg_lines:
                seg_order.append(sid)
                seg_lines[sid] = []
            seg_lines[sid].append(line)
        if not seg_order:
            raise RuntimeError(
                "NarratorMaterializer: supplied-audio mode found no segment_id "
                "on any line — cannot align illustrations to the audio"
            )

        seg_text_len = [
            max(1, sum(len(str(l.get("text", "") or "")) for l in seg_lines[sid]))
            for sid in seg_order
        ]

        # --- 3. Assign a real time window to each script segment ---
        windows = self._align_windows(seg_text_len, asr_segs, audio_dur)

        # --- 4. Per-segment timing + per-line clips (subdivide window) + SRT ---
        segment_timings: list[dict[str, Any]] = []
        clips: list[dict[str, Any]] = []
        id_to_text: dict[str, str] = {}
        for sid, (w_start, w_end) in zip(seg_order, windows):
            members = seg_lines[sid]
            line_lens = [max(1, len(str(l.get("text", "") or ""))) for l in members]
            tot = sum(line_lens)
            span = max(0.0, w_end - w_start)
            cum = 0
            line_ids: list[str] = []
            for line, L in zip(members, line_lens):
                lid = str(line.get("line_id", "") or "")
                text = str(line.get("text", "") or "").strip()
                c_start = w_start + span * cum / tot
                cum += L
                c_end = w_start + span * cum / tot
                if lid:
                    id_to_text[lid] = text
                    line_ids.append(lid)
                    clips.append({
                        "line_id": lid,
                        "segment_id": sid,
                        "start_sec": round(c_start, 3),
                        "end_sec": round(c_end, 3),
                        "duration_sec": round(c_end - c_start, 3),
                    })
            segment_timings.append({
                "segment_id": sid,
                "start_sec": round(w_start, 3),
                "end_sec": round(w_end, 3),
                "duration_sec": round(w_end - w_start, 3),
                "line_ids": line_ids,
            })

        srt_text = segments_to_srt(_clips_with_text(clips, id_to_text))
        total_duration = round(
            audio_dur if audio_dur > 0 else (windows[-1][1] if windows else 0.0), 3
        )
        # speaker_used = "" — no TTS voice; the supplied track IS the voice.
        return full_audio, clips, segment_timings, srt_text, total_duration, "", language

    @staticmethod
    def _align_windows(
        seg_text_len: list[int],
        asr_segs: list[tuple[float, float, str]],
        audio_dur: float,
    ) -> list[tuple[float, float]]:
        """Map each script segment to a real, contiguous time window.

        Segment sizes are proportional to their text length; boundaries snap to
        real ASR-segment boundaries so the windows follow the audio's actual
        pacing. Windows are gap-free and cover [0, audio_dur]. Falls back to a
        pure proportional split when ASR returned nothing usable.
        """
        n = len(seg_text_len)
        total_chars = sum(seg_text_len) or n
        dur = audio_dur if audio_dur > 0 else (asr_segs[-1][1] if asr_segs else float(n))

        if not asr_segs:
            windows: list[tuple[float, float]] = []
            cum = 0
            for L in seg_text_len:
                start = dur * cum / total_chars
                cum += L
                end = dur * cum / total_chars
                windows.append((start, end))
            return windows

        m = len(asr_segs)
        windows = []
        cum = 0
        prev_end = 0.0
        for i, L in enumerate(seg_text_len):
            lo = int(round(m * cum / total_chars))
            cum += L
            hi = int(round(m * cum / total_chars))
            lo = min(max(lo, 0), m - 1)
            hi = min(max(hi, lo + 1), m)
            assigned = asr_segs[lo:hi] or [asr_segs[min(lo, m - 1)]]
            start = 0.0 if i == 0 else prev_end
            end = assigned[-1][1]
            if end < start:
                end = start
            windows.append((start, end))
            prev_end = end
        if windows:
            s, e = windows[-1]
            windows[-1] = (s, max(e, dur))
        return windows
