"""Gemini TTS — natural multilingual (esp. Mandarin) speech via the EXISTING
``GEMINI_API_KEY`` / ``GEMINI_BASE_URL`` (the same CF AI Gateway worker the
Gemini image-gen path uses — no new credentials).

Why this exists: OpenAI's TTS voices are English-first and sound stiff/accented in
Mandarin; many demos are Chinese. Gemini TTS is markedly more natural in Mandarin
and steers delivery from a natural-language instruction — so it drops into a
narration path with the SAME ``instructions`` text the LLM already writes (no
separate emotion API).

Drop-in for ``AudioService`` on the TTS path: same
``generate_speech(...) -> result.bytes`` (WAV) interface.

Model: ``gemini-3.1-flash-tts-preview`` default; override via
``FW_GEMINI_TTS_MODEL``. Voices: warm female / male defaults, picked by persona
gender parsed from the instructions (override via ``FW_GEMINI_TTS_FEMALE`` /
``FW_GEMINI_TTS_MALE``); a capitalized ``voice=`` is passed through verbatim.
"""
from __future__ import annotations

import asyncio
import io
import os
import wave
from typing import Optional

_DEFAULT_MODEL = os.environ.get("FW_GEMINI_TTS_MODEL", "gemini-3.1-flash-tts-preview")
_FEMALE_VOICE = os.environ.get("FW_GEMINI_TTS_FEMALE", "Vindemiatrix")  # gentle / 温柔
_MALE_VOICE = os.environ.get("FW_GEMINI_TTS_MALE", "Charon")
_OUTPUT_RATE = 24000  # Gemini TTS returns 24kHz mono 16-bit PCM


class _Result:
    __slots__ = ("bytes",)

    def __init__(self, b: bytes) -> None:
        self.bytes = b


def _pick_voice(instructions: str) -> str:
    s = (instructions or "").lower()
    if any(k in s for k in ("female", "woman", "girl", "女", "母")):
        return _FEMALE_VOICE
    if any(k in s for k in ("male", " man", "男", "老人", "weathered", "grandfather")):
        return _MALE_VOICE
    return _FEMALE_VOICE


def _pcm_to_wav(pcm: bytes, rate: int = _OUTPUT_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


# The deployment's output language. ``inference`` is a standalone library and
# must not import ``agents``, so both read the same env var — FW_OUTPUT_LANGUAGE
# is the single source of truth (agents/output_language.py holds the policy and
# the rationale). Empty restores the historical Mandarin-marker behaviour.
_OUT_LANG_TAG = (os.getenv("FW_OUTPUT_LANGUAGE", "en") or "").strip().lower()
_OUT_LANG_NAME = {
    "en": "English", "zh": "Mandarin Chinese", "ja": "Japanese",
    "es": "Spanish", "fr": "French", "de": "German",
}.get(_OUT_LANG_TAG, _OUT_LANG_TAG)


class GeminiTTSService:
    """Drop-in for ``AudioService`` (TTS path), backed by Gemini TTS."""

    def __init__(self, *args, model: Optional[str] = None, **kwargs) -> None:
        # *args/**kwargs swallow AudioService's tts_model= / default_voice= so a
        # caller can construct this exactly like AudioService(tts_model=...).
        self.model = model or _DEFAULT_MODEL
        self._client = None

    def _client_obj(self):
        if self._client is None:
            from google import genai

            kw: dict = {"api_key": os.getenv("GEMINI_API_KEY", "")}
            base = (os.getenv("GEMINI_BASE_URL", "") or "").strip()
            if base:
                kw["http_options"] = {"base_url": base}
            self._client = genai.Client(**kw)
        return self._client

    async def generate_speech(
        self,
        text: str,
        *,
        speaker_id: str = "",
        voice: Optional[str] = None,
        model: Optional[str] = None,
        response_format: str = "wav",
        instructions: str = "",
    ) -> _Result:
        from google.genai import types

        # A capitalized voice = an explicit Gemini voice; an OpenAI-roster name
        # (e.g. "nova") or None → derive from the persona instructions.
        gvoice = voice if (voice and voice[:1].isupper()) else _pick_voice(instructions)
        instr = (instructions or "").strip()
        # Gemini reads a leading natural-language directive as DELIVERY STYLE, not
        # content; keep the line itself after a clear "read this" marker.
        #
        # The marker used to be a hardcoded Mandarin imperative, and it is the
        # ONLY literal language left in the audio stack — every narrated line on
        # both TTS paths passes through here. A Chinese "read this aloud" wrapped
        # around an English line pulls the delivery toward a Mandarin reading of
        # it, so the marker follows the deployment's output language.
        _read_marker = (
            f"Read the line below aloud in that style, naturally and fluently, "
            f"in {_OUT_LANG_NAME}: "
            if _OUT_LANG_TAG else
            "请用上述风格、自然流畅地朗读下面这句话："
        )
        contents = f"{instr}\n\n{_read_marker}{text}" if instr else text

        def _call():
            return self._client_obj().models.generate_content(
                model=model or self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=gvoice)
                        )
                    ),
                ),
            )

        # Gemini TTS occasionally returns an empty/blocked response
        # (candidates/content/parts None) — retry a few times before failing, so
        # one flaky line doesn't crash a whole multi-line narration batch.
        last = None
        for attempt in range(4):
            try:
                resp = await asyncio.to_thread(_call)
            except Exception as exc:  # e.g. httpx "Cannot send a request, as the client has been closed"
                # A cached genai client can get into a closed/broken state and then
                # poison EVERY subsequent call (it keeps reusing the dead client).
                # Drop it so the next attempt rebuilds a fresh client + connection.
                last = repr(exc)
                self._client = None
                await asyncio.sleep(1.5)
                continue
            cands = getattr(resp, "candidates", None) or []
            content = cands[0].content if cands else None
            parts = getattr(content, "parts", None) if content else None
            if parts and getattr(parts[0], "inline_data", None) and parts[0].inline_data.data:
                pcm = parts[0].inline_data.data
                # Gemini TTS occasionally LOOPS/REPEATS the text → audio runs ~2-3x
                # the natural single-read length (a known failure mode). Detect it
                # by comparing duration to a generous per-character cap and re-roll;
                # a fresh sampling usually reads the line exactly once.
                dur = len(pcm) / (_OUTPUT_RATE * 2)  # 24kHz 16-bit mono
                runaway_cap = len(text) * 0.4 + 2.5
                if dur > runaway_cap and attempt < 3:
                    last = f"runaway TTS {dur:.1f}s > cap {runaway_cap:.1f}s (likely repeated text)"
                    await asyncio.sleep(1.0)
                    continue
                return _Result(_pcm_to_wav(pcm))
            last = (getattr(resp, "prompt_feedback", None)
                    or (getattr(cands[0], "finish_reason", None) if cands else "no candidates"))
            await asyncio.sleep(1.5)
        raise RuntimeError(
            f"Gemini TTS returned no audio after 4 attempts (last={last}); text={text[:50]!r}"
        )
