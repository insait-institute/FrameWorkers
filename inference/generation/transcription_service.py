"""Transcription service — speech-to-text.

Backends:
- ``GeminiTranscriptionService``: Gemini audio multimodal, SEGMENT-level
  timestamps (uses the SAME GEMINI_API_KEY / GEMINI_BASE_URL as TTS + image).
  The working real default — OpenAI Whisper is out of quota and fal was removed.
- ``OpenAITranscriptionService``: OpenAI Whisper, WORD-level timestamps
  (requires OPENAI_API_KEY + billing) — most precise, but needs budget (see
  ``OpenAITranscriptionService`` docstring; re-absorbed from sub_agents/subtitle).
- ``MockTranscriptionService``: placeholder segments (no API call)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

logger = logging.getLogger(__name__)

# Word-grouping → on-screen cue (ported from sub_agents/subtitle).
_CUE_MAX_DUR_S = 4.0     # a cue never spans more than this
_CUE_MAX_GAP_S = 0.7     # a pause this long starts a new cue
_CUE_MAX_CHARS = 80      # a cue never exceeds this many characters

# Peak level at or below which a track counts as silent. Digital silence
# measures -91 dBFS; real room tone / far-off ambience sits well above -60,
# so this only catches tracks with genuinely nothing on them.
_SILENCE_DBFS = -60.0

# Longest audio window handed to the model in one call. Segment timestamps
# drift with clip length, and the drift is unrecoverable once it lands in a
# subtitle track; a short window bounds it. Override with
# FW_GEMINI_STT_CHUNK_SEC (0 disables chunking).
_STT_CHUNK_SEC = 45.0


def _split_windows(duration: float, chunk: float) -> list[tuple[float, float]]:
    """[(start, length), …] tiling ``duration`` in windows of <= ``chunk``.

    The last window absorbs the remainder rather than being a sliver: a 2s tail
    on its own gives the model almost no context to transcribe from.
    """
    if duration <= 0 or chunk <= 0:
        return [(0.0, duration)]
    n = max(1, int(duration // chunk))
    if duration - n * chunk > chunk * 0.25:
        n += 1
    base = duration / n
    # Round the BOUNDARIES, then derive each length from its neighbours, so the
    # windows tile the clip exactly. Rounding each length on its own leaves a
    # sliver of speech in no window at all (or double-covers one).
    bounds = [round(i * base, 3) for i in range(n)] + [round(duration, 3)]
    return [(bounds[i], round(bounds[i + 1] - bounds[i], 3)) for i in range(n)]


async def _slice_wav(src: Path, dst: Path, start: float, length: float) -> None:
    """Cut [start, start+length) out of a wav with ffmpeg."""
    proc = await asyncio.to_thread(
        subprocess.run,
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src),
         "-t", f"{length:.3f}", "-c", "copy", str(dst)],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0 or not dst.exists():
        raise RuntimeError(
            f"ffmpeg failed to slice [{start:.1f}, {start + length:.1f}) from "
            f"{src}: {(proc.stderr or '').strip()[-200:]}"
        )


def _ffprobe_duration(path: str) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=nw=1:nk=1", str(path)]
    try:
        res = subprocess.run(cmd, check=False, capture_output=True)
        return float(res.stdout.decode("utf-8", errors="replace").strip())
    except (ValueError, AttributeError, OSError):
        return 0.0


async def _is_effectively_silent(media_path: str) -> tuple[bool, str]:
    """(silent?, why) — is there anything on this file's audio worth sending?

    Checking only for the PRESENCE of an audio stream is not enough. A reel cut
    from silent footage still carries a synthesized silent track (concat needs
    one uniform stream layout), and handed pure silence an ASR model does not
    return nothing — it CONFABULATES. Live on topic 42: 55 seconds of silent
    travel footage came back as a fluent guided-sleep-meditation script, which
    was then burned onto the picture as subtitles.

    So measure the signal. ``volumedetect`` reports max_volume in dBFS; digital
    silence reports -91 dB (or no measurement at all).
    """
    probe = await asyncio.to_thread(
        subprocess.run,
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=codec_type", "-of", "csv=p=0", media_path],
        capture_output=True, text=True, check=False,
    )
    if "audio" not in (probe.stdout or ""):
        return True, "has no audio stream"

    vol = await asyncio.to_thread(
        subprocess.run,
        ["ffmpeg", "-hide_banner", "-i", media_path,
         "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, check=False,
    )
    m = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", vol.stderr or "")
    if not m:
        # No measurement — do not claim silence we could not verify.
        return False, ""
    max_db = float(m.group(1))
    if max_db <= _SILENCE_DBFS:
        return True, f"peaks at {max_db:.1f} dBFS (silent)"
    return False, ""


def _field(obj: Any, key: str) -> Any:
    """verbose_json items come back as pydantic objects (SDK) or plain dicts."""
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _group_words_into_cues(words: list[dict]) -> list[dict]:
    """Greedily group word timings into short on-screen cues → ``[{start, end,
    text}]``. Flush at a ``_CUE_MAX_GAP_S`` pause, or before exceeding
    ``_CUE_MAX_DUR_S`` / ``_CUE_MAX_CHARS``. (Ported from sub_agents/subtitle.)"""
    cues: list[dict] = []
    cur: Optional[dict] = None
    for w in words:
        if cur is None:
            cur = {"start": w["start"], "end": w["end"], "words": [w["word"]]}
            continue
        gap = w["start"] - cur["end"]
        dur = w["end"] - cur["start"]
        chars = len(" ".join(cur["words"])) + 1 + len(w["word"])
        if gap >= _CUE_MAX_GAP_S or dur > _CUE_MAX_DUR_S or chars > _CUE_MAX_CHARS:
            cues.append(cur)
            cur = {"start": w["start"], "end": w["end"], "words": [w["word"]]}
        else:
            cur["end"] = w["end"]
            cur["words"].append(w["word"])
    if cur is not None:
        cues.append(cur)
    return [
        {"start": c["start"], "end": c["end"], "text": " ".join(c["words"])}
        for c in cues
    ]


@dataclass
class TranscriptSegment:
    start: float = 0.0
    end: float = 0.0
    text: str = ""


@dataclass
class TranscriptionResult:
    language: str = ""
    segments: list[TranscriptSegment] = field(default_factory=list)
    full_text: str = ""


class TranscriptionBackend(Protocol):
    """Structural type used by ``TranscriptionMaterializer`` to accept either
    ``OpenAITranscriptionService`` or ``MockTranscriptionService`` without
    requiring a shared base class.
    """

    async def transcribe(self, media_path: str) -> TranscriptionResult: ...


class OpenAITranscriptionService:
    """Speech-to-text via OpenAI Whisper with WORD-level timestamps.

    Re-absorbed from ``sub_agents/subtitle`` (the two hard lessons measured at
    sh_003 / sherlock_03):
      1. TIMING — ``audio.transcriptions`` with
         ``timestamp_granularities=["word","segment"]`` is the ONLY combo that
         yields audio-accurate timestamps. The ``translations`` endpoint and
         segment-only granularity both snap timing to fake round numbers.
      2. We transcribe in the SPOKEN language (no translation here — that is a
         separate downstream step) and clamp/drop Whisper's hallucinated
         past-the-end word timestamps so cues never run past the real audio.

    Word timings are greedily grouped into short on-screen cues; the cleanup /
    homophone-correction / optional translation are downstream (the
    TranscriptionAgent LLM + the story glossary, then TranslationAgent).

    NOT ported here (refinements, tracked separately): ``_recover_dropped_spans``
    (re-transcribe large dropped gaps) and the in-service LLM re-segmenter — the
    agent's LLM cleanup already re-segments + glossary-corrects.

    Env: ``OPENAI_API_KEY`` (required), ``OPENAI_WHISPER_MODEL`` (default whisper-1).
    """

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self._api_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not self._api_key:
            raise RuntimeError("OpenAITranscriptionService needs OPENAI_API_KEY in .env")
        self._model = (model or os.getenv("OPENAI_WHISPER_MODEL", "whisper-1")).strip()

    def _client(self):
        from openai import AsyncOpenAI
        return AsyncOpenAI(api_key=self._api_key)

    @staticmethod
    async def _extract_audio(media_path: str, out_wav: Path) -> None:
        cmd = ["ffmpeg", "-y", "-i", str(media_path), "-vn", "-ac", "1",
               "-ar", "16000", str(out_wav)]
        r = await asyncio.to_thread(subprocess.run, cmd, check=False, capture_output=True)
        if r.returncode != 0 or not out_wav.exists():
            raise RuntimeError(
                f"OpenAITranscriptionService: audio extract failed: "
                f"{r.stderr.decode('utf-8', errors='replace')[:300]}"
            )

    async def _transcribe_words(self, media_path: str) -> tuple[list[dict], str]:
        """Word-level ASR → ([{start, end, word}], language). Drops words that
        start past the real clip end and clamps overshooting ends (hard lesson:
        Whisper hallucinates trailing timestamps on music/silence)."""
        import tempfile
        # Silent media is a legitimate input (a travel/event footage pack, a
        # muted screen capture). The honest transcript of silence is an EMPTY
        # one — and sending silence to an ASR model produces invented speech,
        # not nothing. See ``_is_effectively_silent``.
        silent, why = await _is_effectively_silent(media_path)
        if silent:
            logger.info(
                "[openai-asr] %s %s — returning an empty transcript "
                "(nothing was spoken)", media_path, why,
            )
            return [], ""
        dur = _ffprobe_duration(media_path)
        with tempfile.TemporaryDirectory(prefix="oai_asr_") as d:
            wav = Path(d) / "audio.wav"
            await self._extract_audio(media_path, wav)
            with open(wav, "rb") as af:
                resp = await self._client().audio.transcriptions.create(
                    file=af, model=self._model, response_format="verbose_json",
                    timestamp_granularities=["word", "segment"],
                )
        language = str(_field(resp, "language") or "")
        words_raw = _field(resp, "words") or []
        out: list[dict] = []
        for w in words_raw:
            start, end = _field(w, "start"), _field(w, "end")
            word = (_field(w, "word") or "").strip()
            if start is None or end is None or not word:
                continue
            start, end = float(start), float(end)
            if dur and start >= dur - 0.05:
                continue
            if dur:
                end = min(end, dur)
            out.append({"start": start, "end": end, "word": word})
        out.sort(key=lambda x: x["start"])
        return out, language

    async def transcribe(self, media_path: str) -> TranscriptionResult:
        if not media_path or not os.path.isfile(media_path):
            raise FileNotFoundError(
                f"OpenAITranscriptionService: source media not on disk: {media_path!r}"
            )
        logger.info("[openai-asr] word-level transcribe %s (model=%s)", media_path, self._model)
        words, language = await self._transcribe_words(media_path)
        cues = _group_words_into_cues(words)
        segments = [
            TranscriptSegment(start=c["start"], end=c["end"], text=c["text"])
            for c in cues if c["text"].strip()
        ]
        full_text = " ".join(s.text for s in segments)
        logger.info("[openai-asr] %d word(s) → %d cue(s), language=%s",
                    len(words), len(segments), language)
        return TranscriptionResult(language=language, segments=segments, full_text=full_text)


async def _extract_audio_to_wav(media_path: str, out_wav: Path) -> None:
    """ffmpeg-extract a 16kHz mono wav from any audio/video input."""
    cmd = ["ffmpeg", "-y", "-i", str(media_path), "-vn", "-ac", "1",
           "-ar", "16000", str(out_wav)]
    r = await asyncio.to_thread(subprocess.run, cmd, check=False, capture_output=True)
    if r.returncode != 0 or not out_wav.exists():
        raise RuntimeError(
            f"audio extract failed: {r.stderr.decode('utf-8', errors='replace')[:300]}"
        )


class GeminiTranscriptionService:
    """Speech-to-text via Gemini audio multimodal — SEGMENT-level timestamps.

    The working real STT default: OpenAI Whisper is out of quota and fal was
    removed, while Gemini has budget and already powers TTS + image + the audio
    IntakeAudioAgent (same GEMINI_API_KEY / GEMINI_BASE_URL — no new creds).

    Gemini returns APPROXIMATE segment timestamps (not word-level like Whisper),
    which is enough to drive slideshow segment timing (SlideshowNarratorAgent's
    supplied-audio mode). Prefer Whisper (``FW_STT_BACKEND=openai``) when
    word-accurate subtitle cues matter AND OpenAI billing is available.

    Env: ``GEMINI_API_KEY`` (required), ``GEMINI_BASE_URL`` (optional),
    ``FW_GEMINI_STT_MODEL`` (default gemini-flash-latest).
    """

    def __init__(self, model: str | None = None) -> None:
        self._model = (model or os.getenv("FW_GEMINI_STT_MODEL", "gemini-flash-latest")).strip()
        self._client = None
        self._client_lock = threading.Lock()

    def _client_obj(self):
        # Windows are transcribed concurrently, each on its own thread, so the
        # lazy build must be serialized: racing threads otherwise construct
        # competing clients and the losers end up holding a closed httpx
        # session ("Cannot send a request, as the client has been closed").
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    from google import genai
                    kw: dict = {"api_key": os.getenv("GEMINI_API_KEY", "")}
                    base = (os.getenv("GEMINI_BASE_URL", "") or "").strip()
                    if base:
                        kw["http_options"] = {"base_url": base}
                    self._client = genai.Client(**kw)
        return self._client

    def _call(self, audio_bytes: bytes, dur: float) -> str:
        from google.genai import types
        prompt = (
            "You are a speech-to-text engine. Transcribe this audio VERBATIM in "
            "its spoken language. Split it into short consecutive segments (one "
            "sentence or clause each). Return STRICT JSON only:\n"
            '{"language": "<ISO 639-1 code>", "segments": '
            '[{"start": <seconds>, "end": <seconds>, "text": "<verbatim text>"}]}\n'
            "Timestamps are seconds from the start; segments MUST be in order, "
            "non-overlapping, and together cover the whole audio"
            + (f" (total duration ~{dur:.1f}s)." if dur and dur > 0 else ".")
        )
        # An explicit output budget is required, not optional: without it the
        # response silently hit the model's default cap mid-JSON and surfaced
        # as "model returned non-JSON" (topic-43 restoration, 62s of speech —
        # and flakily, since a thinking model's hidden tokens share the
        # budget). The transcript for even a long clip is small; give it room.
        resp = self._client_obj().models.generate_content(
            model=self._model,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                max_output_tokens=int(
                    os.getenv("FW_GEMINI_STT_MAX_TOKENS", "32768")
                ),
            ),
        )
        text = resp.text or ""
        # Surface truncation as truncation. A cut-off JSON body is otherwise
        # indistinguishable from a model that ignored the format instruction,
        # which sends the next debugger down the wrong path.
        finish = ""
        try:
            finish = str(resp.candidates[0].finish_reason or "")
        except Exception:
            pass
        if finish and "MAX_TOKENS" in finish.upper():
            raise RuntimeError(
                f"GeminiTranscriptionService: response truncated at the output "
                f"cap (finish_reason={finish}, {len(text)} chars returned) — "
                f"raise FW_GEMINI_STT_MAX_TOKENS or transcribe in chunks"
            )
        return text

    async def _transcribe_window(
        self, audio_bytes: bytes, window_dur: float, offset: float,
    ) -> tuple[list[TranscriptSegment], str]:
        """One model call over one window → segments in GLOBAL film time."""
        # The API intermittently returns a TRUNCATED JSON body with
        # finish_reason=STOP (verified live on the topic-43 restoration: the
        # identical 62s audio failed mid-object twice and succeeded on a
        # direct retry). Truncation is transient, so retry rather than fail
        # the pipeline step — a dropped transcript costs the whole run's
        # subtitles.
        attempts = max(1, int(os.getenv("FW_GEMINI_STT_ATTEMPTS", "3")))
        raw = None
        last_err = ""
        for attempt in range(1, attempts + 1):
            raw_text = await asyncio.to_thread(self._call, audio_bytes, window_dur)
            try:
                raw = json.loads(raw_text)
                break
            except (json.JSONDecodeError, TypeError):
                last_err = (
                    f"non-JSON ({len(raw_text)} chars) head={raw_text[:120]!r} "
                    f"tail={raw_text[-60:]!r}"
                )
                logger.warning(
                    "[gemini-asr] attempt %d/%d returned unparseable body "
                    "(likely truncated): %s", attempt, attempts, last_err,
                )
        if raw is None:
            raise RuntimeError(
                f"GeminiTranscriptionService: {attempts} attempt(s) all "
                f"returned unparseable JSON. last: {last_err}"
            )
        # Handed a short window the model sometimes answers with a bare ARRAY
        # of segments instead of the {language, segments} object it answers
        # with for a whole file. Both are valid readings of "return the
        # segments"; accept either rather than crash the step (live: topic 14
        # halted at `'list' object has no attribute 'get'` on the first window).
        if isinstance(raw, list):
            raw = {"segments": raw}
        elif not isinstance(raw, dict):
            raise RuntimeError(
                f"GeminiTranscriptionService: window returned "
                f"{type(raw).__name__}, expected an object or a list"
            )
        language = str(raw.get("language", "") or "")
        out: list[TranscriptSegment] = []
        for s in raw.get("segments", []) or []:
            if not isinstance(s, dict):
                continue
            try:
                st, en = float(s.get("start", 0.0)), float(s.get("end", 0.0))
            except (TypeError, ValueError):
                continue
            txt = str(s.get("text", "") or "").strip()
            if en <= st or not txt:
                continue
            if window_dur:
                # A segment that STARTS past the end of the window describes
                # audio that was never sent — models keep narrating past the
                # last sample. Drop it rather than clamp it: clamping the end
                # while leaving the start produces a backwards window, which
                # fails the transcript's own structural check.
                if st >= window_dur - 0.05:
                    continue
                en = min(en, window_dur)
            out.append(
                TranscriptSegment(start=st + offset, end=en + offset, text=txt)
            )
        return out, language

    async def transcribe(self, media_path: str) -> TranscriptionResult:
        if not media_path or not os.path.isfile(media_path):
            raise FileNotFoundError(
                f"GeminiTranscriptionService: source media not on disk: {media_path!r}"
            )
        import tempfile
        # Silent media is a legitimate input (a travel/event footage pack, a
        # muted screen capture). The honest transcript of silence is an EMPTY
        # one — and sending silence to an ASR model produces invented speech,
        # not nothing. See ``_is_effectively_silent``.
        silent, why = await _is_effectively_silent(media_path)
        if silent:
            logger.info(
                "[gemini-asr] %s %s — returning an empty transcript "
                "(nothing was spoken)", media_path, why,
            )
            return TranscriptionResult(language="", segments=[])
        dur = _ffprobe_duration(media_path)
        chunk = float(os.getenv("FW_GEMINI_STT_CHUNK_SEC", str(_STT_CHUNK_SEC)))

        with tempfile.TemporaryDirectory(prefix="gemini_asr_") as d:
            wav = Path(d) / "audio.wav"
            await _extract_audio_to_wav(media_path, wav)

            # Segment timestamps drift the longer the clip: asked for 123.5s of
            # narration in one call, the model returned a 158s timeline with one
            # sentence held for 49 seconds — every subtitle after it sat on the
            # wrong picture (topic 14). Drift is bounded by asking about a short
            # window at a time and placing each window's segments by ARITHMETIC,
            # so the error can never exceed one window.
            if chunk > 0 and dur > chunk * 1.5:
                windows = _split_windows(dur, chunk)
                logger.info(
                    "[gemini-asr] transcribe %s (model=%s, dur=%.1fs) in %d "
                    "window(s) of <=%.0fs", media_path, self._model, dur,
                    len(windows), chunk,
                )
                parts: list[tuple[bytes, float, float]] = []
                for i, (start, length) in enumerate(windows):
                    piece = Path(d) / f"part_{i:03d}.wav"
                    await _slice_wav(wav, piece, start, length)
                    parts.append((piece.read_bytes(), length, start))
            else:
                logger.info("[gemini-asr] transcribe %s (model=%s, dur=%.1fs)",
                            media_path, self._model, dur)
                parts = [(wav.read_bytes(), dur, 0.0)]

        results = await asyncio.gather(*[
            self._transcribe_window(b, ln, off) for b, ln, off in parts
        ])
        segments: list[TranscriptSegment] = []
        language = ""
        for segs, lang in results:
            segments.extend(segs)
            language = language or lang
        segments.sort(key=lambda x: x.start)
        full_text = " ".join(s.text for s in segments)
        logger.info("[gemini-asr] %d segment(s), language=%s", len(segments), language)
        return TranscriptionResult(language=language, segments=segments, full_text=full_text)


class MockTranscriptionService:
    """Mock transcription that returns placeholder segments."""

    async def transcribe(self, media_path: str) -> TranscriptionResult:
        logger.info("[MockTranscription] Placeholder transcription for %s", media_path)
        return TranscriptionResult(
            language="en",
            segments=[
                TranscriptSegment(start=0.0, end=3.0, text="This is a placeholder transcription."),
                TranscriptSegment(start=3.5, end=6.0, text="The real service uses OpenAI Whisper."),
            ],
            full_text="This is a placeholder transcription. The real service uses OpenAI Whisper.",
        )
