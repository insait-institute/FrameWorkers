"""IntakeImageAgent — runs a vision LLM on EVERY raw user image upload.

Output: one caption-rich workspace artifact whose payload lists all uploaded
images with their vision descriptions, ready for downstream agents (the
brief-enricher classifies each into character / location / prop / style
reference roles) to discover.

BATCH SEMANTICS: the plan invariant allows this agent at most once per
pipeline, so a single execution must intake ALL pending uploads — the old
one-image-per-execution shape silently dropped every upload after the first.

Implementation note
-------------------
The vision LLM call cannot go through ``LLMClient.chat_json`` (text-only
JSON helper). This agent implements ``generate`` directly, inlines the
OpenAI-style multimodal message construction (text + base64 data-URI
image), and dispatches through ``LLMClient.acall``, which forwards the
content array to the underlying provider. Images are described in
PARALLEL (one vision call each, bounded gather).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
from typing import Any, Dict

from ...base_agent import BaseAgent
from ...common_schema import ImageAsset
from .schema import (
    IntakeImageContent,
    IntakeImageEntry,
    IntakeImageInput,
    IntakeImageOutput,
)

# Vision calls per batch run concurrently; small bound keeps provider limits
# comfortable (uploads are typically 1-5 images).
_VISION_CONCURRENCY = 4


class IntakeImageAgent(BaseAgent[IntakeImageInput, IntakeImageOutput]):

    def system_prompt(self) -> str:
        return (
            "You are IntakeImageAgent. Look at a user-uploaded image and "
            "produce a single short objective description (one sentence, "
            "STRICTLY <= 150 chars) of what is visible: subject, key "
            "visible attributes, lighting/mood. Be terse — drop adverbs "
            "and filler. Do NOT speculate about meaning or intent — "
            "describe only the surface visual content.\n"
            "When the subject is a PERSON, ALWAYS state their apparent age "
            "range, ethnicity, and distinctive features (hair, glasses, "
            "facial hair) — downstream character design reads only this "
            "text, never the pixels; an omission becomes a guess.\n\n"
            "Return strict JSON of the shape "
            "{\"visual_description\": \"...\"}."
        )

    def build_user_prompt(self, input_data: IntakeImageInput) -> str:
        """Text portion of the multimodal user message (per image).

        The image is attached separately as a multimodal content item;
        only the text portion is constructed here.
        """
        return (
            "Describe the attached image in ONE short sentence "
            "(STRICTLY <= 150 characters): subject, key visible attributes, "
            "lighting/mood. Drop adverbs and filler. Do not speculate "
            "about purpose. If the subject is a person, include apparent "
            "age range, ethnicity, and distinctive features (hair, "
            "glasses, facial hair).\n\n"
            "Return strict JSON: {\"visual_description\": \"...\"}"
        )

    async def generate(
        self,
        input_data: IntakeImageInput,
        *,
        rework_notes: str = "",
    ) -> IntakeImageOutput:
        """Describe EVERY uploaded image (parallel vision calls).

        Empty path list is a chain-config failure (the intake step was
        scheduled but no upload artifact resolved) — raise so the outer
        rework loop surfaces the wiring issue instead of masking it as a
        legitimate PASS that downstream caption-based discovery cannot use.
        """
        paths = [p.strip() for p in (input_data.raw_image_paths or []) if p and p.strip()]
        if not paths:
            raise RuntimeError(
                "[IntakeImageAgent] raw_image_paths is empty — no upload "
                "artifact resolved to a path"
            )

        user_text = self.build_user_prompt(input_data)
        if rework_notes:
            user_text += (
                "\n\n--- REWORK INSTRUCTIONS (from quality review) ---\n"
                f"{rework_notes}\n"
                "--- END REWORK INSTRUCTIONS ---"
            )

        sem = asyncio.Semaphore(_VISION_CONCURRENCY)

        async def _bounded(path: str) -> IntakeImageEntry:
            async with sem:
                return await self._describe_one(path, user_text)

        entries = await asyncio.gather(*(_bounded(p) for p in paths))
        out = IntakeImageOutput()
        out.content = IntakeImageContent(images=list(entries))
        return out

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _describe_one(self, image_path: str, user_text: str) -> IntakeImageEntry:
        """One vision call for one image; raises on missing file / LLM failure.

        Vision LLM hard failure (network / 5xx / unparseable) must NOT be
        swallowed into a PASS with empty visual_description — the downstream
        caption-based discovery loses its only signal. Exceptions propagate
        so the outer rework loop retries the whole batch. A legitimate
        "model has nothing to say" path is the LLM returning parseable JSON
        with an empty ``visual_description`` — that flows through normally.
        """
        image_path_obj = Path(image_path)
        if not image_path_obj.is_file():
            raise FileNotFoundError(
                f"[IntakeImageAgent] image file not on disk: {image_path!r}"
            )

        img_bytes = image_path_obj.read_bytes()
        suffix = image_path_obj.suffix.lower().lstrip(".")
        mime_subtype = {
            "png": "png", "jpg": "jpeg", "jpeg": "jpeg",
            "gif": "gif", "webp": "webp", "bmp": "bmp", "tiff": "tiff",
        }.get(suffix, "png")
        data_uri = (
            f"data:image/{mime_subtype};base64,"
            + base64.b64encode(img_bytes).decode("utf-8")
        )
        messages = [
            {"role": "system", "content": self.system_prompt()},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            },
        ]

        intake_image_model = os.getenv("INTAKE_IMAGE_MODEL") or None
        response = await self.llm.acall(
            messages,
            model=intake_image_model,
            response_format={"type": "json_object"},
        )
        return IntakeImageEntry(
            visual_description=self._parse_visual_description(response),
            image_asset=ImageAsset(uri=image_path, asset_id=""),
        )

    @staticmethod
    def _parse_visual_description(response: Dict[str, Any]) -> str:
        """Extract ``visual_description`` from a vision LLM response.

        Tries strict JSON parsing first; if the model returned plain text
        (some providers ignore ``response_format`` for vision endpoints),
        falls back to using the trimmed raw text as the description.
        """
        text = IntakeImageAgent._extract_assistant_text(response)
        if not text:
            return ""
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return text.strip()
        if isinstance(parsed, dict):
            return str(parsed.get("visual_description") or "").strip()
        return ""

    @staticmethod
    def _extract_assistant_text(response: Dict[str, Any]) -> str:
        choices = response.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
            return "".join(parts)
        return ""
