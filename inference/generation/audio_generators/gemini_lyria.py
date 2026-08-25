"""GeminiLyriaMusicService — background music via Google Lyria RealTime.

Lyria RealTime (``models/lyria-realtime-exp``) is Google's experimental
instrumental-music generator, exposed ONLY through the Gemini Live API
(WebSocket). It streams 48 kHz stereo 16-bit PCM chunks; this service opens a
session, prompts it with the requested mood, captures ``duration_sec`` worth of
audio, and returns it as a WAV — matching FalAudioService.generate_music's
contract so MusicAgent needs no changes.

AUTH: needs a REAL Google API key (env ``LYRIA_KEY``). The project's
``GEMINI_API_KEY`` is a Cloudflare-gateway token — the CF worker only proxies
HTTP generateContent/image and rejects WebSocket upgrades (probed 2026-07-20:
worker → error 1010; Google direct with the cfut token → "API key not valid"),
so the gateway path can NOT carry Lyria. The Live API is called DIRECT to
``generativelanguage.googleapis.com`` with the real key.

Prompt-only knobs (bpm / temperature / density) are set once at session start;
we don't steer mid-stream (MusicAgent wants a fixed bed, not a live jam).
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import wave
from typing import Any

from .service import AudioService
from .types import AudioGenerationResult

logger = logging.getLogger(__name__)

_SR = 48000          # Lyria RealTime output: 48 kHz
_CHANNELS = 2        # stereo
_SAMPLE_WIDTH = 2    # 16-bit PCM
# Realtime stream is unbounded; cap a single bed so a bad duration_sec can't
# stream forever (audio_mix aloop's shorter beds to fit anyway).
_MAX_CAPTURE_SEC = 60.0
_DEFAULT_CAPTURE_SEC = 30.0


class GeminiLyriaMusicService(AudioService):
    """Music-only backend (ambience/speech stay on their own services)."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self._api_key = (api_key or os.getenv("LYRIA_KEY", "") or "").strip()
        if not self._api_key:
            raise RuntimeError(
                "GeminiLyriaMusicService needs a REAL Google API key in LYRIA_KEY "
                "(the CF-gateway GEMINI_API_KEY token cannot authenticate the "
                "Live API — see module docstring)."
            )
        self.model = (model or os.getenv("LYRIA_MODEL", "") or "").strip() or (
            "models/lyria-realtime-exp"
        )

    async def generate_music(
        self,
        *,
        mood: str,
        duration_sec: float = 0.0,
        scene_id: str = "",
        **kwargs: Any,
    ) -> AudioGenerationResult:
        """Open a Lyria session, capture ``duration_sec`` of PCM, return WAV."""
        from google import genai
        from google.genai import types

        capture_sec = min(
            duration_sec if duration_sec > 0 else _DEFAULT_CAPTURE_SEC,
            _MAX_CAPTURE_SEC,
        )
        prompt = f"Background music: {mood}. Instrumental, no vocals."
        need_bytes = int(_SR * _CHANNELS * _SAMPLE_WIDTH * capture_sec)

        logger.info(
            "[lyria] Generating music: model=%s, mood=%s, capture=%.1fs",
            self.model, mood, capture_sec,
        )
        client = genai.Client(
            api_key=self._api_key, http_options={"api_version": "v1alpha"}
        )
        chunks: list[bytes] = []
        got = 0
        async with client.aio.live.music.connect(model=self.model) as session:
            await session.set_weighted_prompts(
                prompts=[types.WeightedPrompt(text=prompt, weight=1.0)]
            )
            await session.set_music_generation_config(
                config=types.LiveMusicGenerationConfig()
            )
            await session.play()
            async for msg in session.receive():
                sc = getattr(msg, "server_content", None)
                for ac in getattr(sc, "audio_chunks", None) or []:
                    data = (
                        ac.data
                        if isinstance(ac.data, (bytes, bytearray))
                        else base64.b64decode(ac.data)
                    )
                    chunks.append(bytes(data))
                    got += len(data)
                if got >= need_bytes:
                    break
            await session.stop()

        pcm = b"".join(chunks)[:need_bytes]
        if not pcm:
            raise RuntimeError("[lyria] session produced no audio chunks")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(_CHANNELS)
            w.setsampwidth(_SAMPLE_WIDTH)
            w.setframerate(_SR)
            w.writeframes(pcm)
        audio_bytes = buf.getvalue()
        logger.info("[lyria] Music generated (%d bytes wav)", len(audio_bytes))
        return AudioGenerationResult(
            bytes=audio_bytes,
            resolved_payload={
                "kind": "music",
                "model": self.model,
                "mood": mood,
                "scene_id": scene_id,
                "duration_sec": capture_sec,
            },
        )
