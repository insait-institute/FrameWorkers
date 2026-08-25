"""IntakeAudioAgent — runs an audio-capable LLM on EVERY raw audio upload.

BATCH (2026-08-03): one execution describes all uploads, one bounded-parallel
audio call each. Rationale + the defect this fixes: see schema.py.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess

from ...base_agent import BaseAgent
from .schema import (
    IntakeAudioAsset,
    IntakeAudioContent,
    IntakeAudioEntry,
    IntakeAudioInput,
    IntakeAudioOutput,
)

logger = logging.getLogger(__name__)

# Audio calls upload the whole file, so keep the fan-out modest.
_AUDIO_CONCURRENCY = 3


def _measure_duration(path: str) -> float:
    """Clip length in seconds, measured — never guessed by the LLM."""
    probe = shutil.which("ffprobe")
    if not probe:
        return 0.0
    proc = subprocess.run(
        [probe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True, check=False,
    )
    try:
        return round(float((proc.stdout or "").strip()), 3)
    except ValueError:
        return 0.0


class IntakeAudioAgent(BaseAgent[IntakeAudioInput, IntakeAudioOutput]):

    def system_prompt(self) -> str:
        return (
            "You are IntakeAudioAgent. A user has uploaded an audio clip. "
            "Produce two fields describing what is AUDIBLE (do NOT speculate "
            "about the user's intent):\n"
            "  * kind: exactly one of speech / music / ambient / mixed — the "
            "dominant audio type.\n"
            "  * audio_summary: one objective sentence (<= 240 chars). For "
            "speech: speaker(s), tone, language, and gist. For music: "
            "instrumentation, genre, tempo, mood. For ambient: the soundscape.\n"
            "Return JSON with fields `kind` and `audio_summary`."
        )

    def build_user_prompt(self, input_data: IntakeAudioInput) -> str:
        return (
            "Audio is provided as a multimodal attachment.\n\n"
            "Return JSON: {\"kind\": \"...\", \"audio_summary\": \"...\"}"
        )

    def build_skeleton(self, input_data: IntakeAudioInput) -> IntakeAudioOutput:
        skeleton = IntakeAudioOutput()
        skeleton.content = IntakeAudioContent(
            clips=[
                IntakeAudioEntry(
                    duration_s=_measure_duration(path),
                    audio_asset=IntakeAudioAsset(uri=path),
                )
                for path in input_data.raw_audio_paths
            ],
        )
        return skeleton

    async def _describe_one(self, audio_path: str, user_text: str) -> IntakeAudioEntry:
        """One clip → one entry. A per-clip failure raises: the outer rework
        loop must see it rather than register an entry whose only signal is
        silently empty."""
        # Validate before paying for the call — a missing file otherwise comes
        # back as plausible placeholder text.
        if not audio_path or not os.path.isfile(audio_path):
            raise RuntimeError(
                f"[IntakeAudioAgent] raw audio not found on disk: {audio_path!r}"
            )
        # Audio multimodal input needs an audio-capable model (Gemini). Allow
        # overriding the model for this step only (mirrors INTAKE_VIDEO_MODEL)
        # without changing the global INFERENCE_DEFAULT_MODEL.
        creative = await self.llm.chat_json(
            self.system_prompt(), user_text,
            media_attachments=[{"type": "audio", "path": audio_path}],
            model=os.getenv("INTAKE_AUDIO_MODEL") or None,
        )
        if not isinstance(creative, dict):
            raise RuntimeError(
                f"[IntakeAudioAgent] audio LLM returned non-dict "
                f"({type(creative).__name__}) for {os.path.basename(audio_path)}"
            )
        return IntakeAudioEntry(
            kind=str(creative.get("kind") or "").strip(),
            audio_summary=str(creative.get("audio_summary") or "").strip(),
            duration_s=_measure_duration(audio_path),
            audio_asset=IntakeAudioAsset(uri=audio_path),
        )

    async def generate(
        self,
        input_data: IntakeAudioInput,
        *,
        rework_notes: str = "",
    ) -> IntakeAudioOutput:
        paths = [p for p in input_data.raw_audio_paths if p]
        if not paths:
            raise RuntimeError(
                "[IntakeAudioAgent] no raw audio uploads resolved — nothing "
                "to intake"
            )
        user = self.build_user_prompt(input_data)
        if rework_notes:
            user += self._rework_section(rework_notes)

        sem = asyncio.Semaphore(_AUDIO_CONCURRENCY)

        async def _bounded(path: str) -> IntakeAudioEntry:
            async with sem:
                return await self._describe_one(path, user)

        entries = await asyncio.gather(*(_bounded(p) for p in paths))
        logger.info("[IntakeAudioAgent] described %d audio upload(s)", len(entries))
        out = IntakeAudioOutput()
        out.content = IntakeAudioContent(clips=list(entries))
        return out
