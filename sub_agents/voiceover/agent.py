"""VoiceoverAgent (sub_agents) — per-page TTS + read-along SRT + audio concat.

The audio-track renderer of the storybook chain. Named by its OUTPUT (a
voiceover track), per the Render-family convention (cf. illustration / subtitle
/ compositor) — and kept distinct from the unrelated sub_agents/narration
(ASR-gap video VO). Decoupled from the storybook PLAN (StorybookAgent) and the
ILLUSTRATION renderer: takes a planned ``StorybookOutput``, runs per-page Gemini
TTS (each page yields its own exact duration — no ASR), fills each page's
``audio_path`` + ``audio_duration_sec``, then builds the read-along SRT and the
gap-padded concatenated narrator track. Returns ``(full_audio_path, srt_path)``.

Independent of the illustration renderer (it writes ONLY the audio fields), so
the two run concurrently over the same plan. Mirrors agents/narrator
(NarratorAgent), the eventual Director-integration target.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from inference.generation.audio_generators.gemini_tts import GeminiTTSService

from .._picture_book import build_srt, concat_audio_with_pauses, ffprobe_duration
from ..storybook.schema import StorybookOutput


async def run(
    plan: StorybookOutput,
    *,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Per-page TTS + read-along SRT + concatenated audio.

    Returns ``(full_audio_path, srt_path)``. Per-page resume: an already-rendered
    ``page_NN.wav`` is reused (skip re-pay), but its duration is always re-probed
    so the SRT cues + the compositor's per-image hold times stay correct.
    """
    pages = plan.pages
    output_dir = Path(output_dir)
    audio_dir = output_dir / "pages"
    audio_dir.mkdir(parents=True, exist_ok=True)

    print(f"[voiceover] TTS {len(pages)} pages (Gemini TTS)...")
    tts = GeminiTTSService()

    async def _tts_page(i: int) -> None:
        audio_path = audio_dir / f"page_{i + 1:02d}.wav"
        if not audio_path.is_file():
            res = await tts.generate_speech(
                text=pages[i].text,
                voice=plan.voice,
                instructions=plan.voice_instructions,
                response_format="wav",
            )
            audio_path.write_bytes(res.bytes)
        pages[i].audio_path = str(audio_path)
        pages[i].audio_duration_sec = await ffprobe_duration(audio_path)

    await asyncio.gather(*[_tts_page(i) for i in range(len(pages))])

    srt_path = output_dir / "storybook.srt"
    srt_path.write_text(build_srt(pages), encoding="utf-8")
    full_audio_path = output_dir / "storybook_audio.wav"
    await concat_audio_with_pauses(pages, full_audio_path)
    print(f"[voiceover] OK · audio={full_audio_path.name}, srt={srt_path.name}")
    return full_audio_path, srt_path
