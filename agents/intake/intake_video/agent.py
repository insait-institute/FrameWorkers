"""IntakeVideoAgent — runs a video LLM on EVERY pending raw video upload.

BATCH (2026-07-27): one execution describes all uploads, one bounded-parallel
vision call each. Rationale + the defect this fixes: see schema.py.
"""

from __future__ import annotations

import asyncio
import logging
import os

from ...base_agent import BaseAgent
from .schema import (
    IntakeVideoAsset,
    IntakeVideoContent,
    IntakeVideoEntry,
    IntakeVideoInput,
    IntakeVideoOutput,
)

logger = logging.getLogger(__name__)

# Video vision calls are heavier than image ones (whole-file upload), so the
# bound is tighter than the image intake's.
_VISION_CONCURRENCY = 3


class IntakeVideoAgent(BaseAgent[IntakeVideoInput, IntakeVideoOutput]):

    def system_prompt(self) -> str:
        return (
            "You are IntakeVideoAgent. A user has uploaded a short video. "
            "Produce a single objective sentence (<= 240 chars) describing "
            "what is visible: subjects, action, setting, mood. Do NOT speculate "
            "about the user's intent. Return JSON with field `visual_summary`."
        )

    def build_user_prompt(self, input_data: IntakeVideoInput) -> str:
        return (
            "Video is provided as a multimodal attachment.\n\n"
            "Return JSON: {\"visual_summary\": \"...\"}"
        )

    def build_skeleton(self, input_data: IntakeVideoInput) -> IntakeVideoOutput:
        skeleton = IntakeVideoOutput()
        skeleton.content = IntakeVideoContent(
            videos=[
                IntakeVideoEntry(video_asset=IntakeVideoAsset(uri=path))
                for path in input_data.raw_video_paths
            ],
        )
        return skeleton

    async def _describe_one(self, video_path: str, user_text: str) -> IntakeVideoEntry:
        """One video → one entry. A per-video vision failure raises: the
        outer rework loop must see it rather than register an entry whose
        only signal is silently empty."""
        # Validate before paying for the call — a missing file otherwise
        # comes back as plausible placeholder text.
        if not video_path or not os.path.isfile(video_path):
            raise RuntimeError(
                f"[IntakeVideoAgent] raw video not found on disk: {video_path!r}"
            )
        # OpenAI chat completions rejects video attachments ("Only image
        # types are supported"), so this step can be pointed at a Gemini
        # variant without changing the global default model.
        creative = await self.llm.chat_json(
            self.system_prompt(), user_text,
            media_attachments=[{"type": "video", "path": video_path}],
            model=os.getenv("INTAKE_VIDEO_MODEL") or None,
        )
        if not isinstance(creative, dict):
            raise RuntimeError(
                f"[IntakeVideoAgent] vision LLM returned non-dict "
                f"({type(creative).__name__}) for {os.path.basename(video_path)}"
            )
        return IntakeVideoEntry(
            visual_summary=str(creative.get("visual_summary") or "").strip(),
            video_asset=IntakeVideoAsset(uri=video_path),
        )

    async def generate(
        self,
        input_data: IntakeVideoInput,
        *,
        rework_notes: str = "",
    ) -> IntakeVideoOutput:
        paths = [p for p in input_data.raw_video_paths if p]
        if not paths:
            raise RuntimeError(
                "[IntakeVideoAgent] no raw video uploads resolved — nothing "
                "to intake"
            )
        user = self.build_user_prompt(input_data)
        if rework_notes:
            user += self._rework_section(rework_notes)

        sem = asyncio.Semaphore(_VISION_CONCURRENCY)

        async def _bounded(path: str) -> IntakeVideoEntry:
            async with sem:
                return await self._describe_one(path, user)

        entries = await asyncio.gather(*(_bounded(p) for p in paths))
        logger.info("[IntakeVideoAgent] described %d video upload(s)", len(entries))
        out = IntakeVideoOutput()
        out.content = IntakeVideoContent(videos=list(entries))
        return out
