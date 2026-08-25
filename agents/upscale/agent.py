"""UpscaleAgent — video super-resolution (480p → HD / 4K).

Input:  UpscaleAgentInput (source video PATH + creative_brief text)
Output: UpscaleAgentOutput (upscale spec — target_resolution + rationale)

The LLM is LIGHT: it reads the creative brief and picks a target resolution
(480p|720p|1080p|2k|4k; default 1080p when the brief doesn't say). It rejects
ONLY when there is no usable source video — the source video rides the PATH
channel as a binary artifact and is never fed to the LLM. The materializer
loads the source bytes + calls the upscale service.

Keeping the consumer LLM is deliberate: it is the substitutability + firewall
layer (the agent reads upstream loosely from prompt text, not by key access).
The upscale itself is mechanical, so there is no creative (L2) dimension.
"""

from __future__ import annotations

from typing import Any

from ..base_agent import BaseAgent
from .schema import UpscaleAgentInput, UpscaleAgentOutput


UPSCALE_OUTPUT_TEMPLATE = """{
  "content": {
    "language": "<ISO 639-1 code of the asset's primary language>",
    "upscale_spec": {
      "target_resolution": "1080p",
      "rationale": "<one short line on why this target was chosen from the brief>"
    }
  }
}"""


class UpscaleAgent(BaseAgent[UpscaleAgentInput, UpscaleAgentOutput]):

    async def generate(
        self,
        input_data: UpscaleAgentInput,
        *,
        rework_notes: str = "",
    ) -> UpscaleAgentOutput:
        output = await self._llm_fill_full(input_data, rework_notes)
        return output

    def system_prompt(self) -> str:
        return (
            "You are UpscaleAgent: decide the target resolution for a "
            "video super-resolution (upscale) pass on an EXISTING video.\n\n"
            "=== YOUR ONLY DECISION ===\n"
            "Pick `target_resolution` — EXACTLY one of: 480p, 720p, 1080p, "
            "2k, 4k.\n"
            "  * Read the creative brief for an explicit target: 'HD' / "
            "'full HD' / '1080' → 1080p; '4K' / 'UHD' / 'ultra HD' → 4k; "
            "'2K' / 'QHD' / '1440' → 2k; '720' / 'HD ready' → 720p; an "
            "explicit '480' → 480p.\n"
            "  * If the brief just says 'upscale' / 'higher resolution' / "
            "'sharpen' / 'enhance' with NO specific target, DEFAULT to "
            "1080p.\n"
            "  * Never invent a target the brief does not support, and "
            "never output any label outside the 5 allowed.\n"
            "Also write a one-line `rationale` quoting the cue you used "
            "(e.g. \"brief says 'make it 4K'\" or 'no target specified — "
            "defaulting to 1080p').\n\n"
            "=== WHEN TO REJECT UPSTREAM INPUT ===\n"
            "Use the shared input_rejection escape hatch (see the UPSTREAM "
            "INPUT REJECTION block above) ONLY when there is no usable "
            "source video to upscale — i.e. `source_video_path` is empty / "
            "whitespace-only. The source video is a binary artifact handed "
            "to the materializer; you do NOT see its pixels, only its path. "
            "If the path is present, NEVER reject — even a sparse brief is "
            "enough (default the resolution to 1080p).\n"
            "When you reject, populate the rejection fields like this:\n"
            "  * reason: 'no source video to upscale — the upscale stage "
            "needs an existing generated/uploaded video as input'.\n"
            "  * missing_labels: ['source_video'].\n"
            "  * offending_fields: ['source_video_path'].\n"
            "=== END WHEN TO REJECT UPSTREAM INPUT ===\n\n"
            "=== OUTPUT FORMAT ===\n"
            "JSON only; no markdown; match the user-message template "
            "exactly.\n\n"
            "Do NOT include an artifact_caption block — the system "
            "generates it automatically."
        )

    def build_user_prompt(self, input_data: UpscaleAgentInput) -> str:
        parts = [
            "Upscale this video (binary handed to the renderer): "
            f"{input_data.source_video_path or '(NONE — no source video)'}\n\n"
        ]

        if input_data.creative_brief_json_text:
            parts.append(
                "=== CREATIVE BRIEF (raw JSON — read the user's verbatim "
                "request from it; the target resolution cue may be in plain "
                "text) ===\n"
                f"{input_data.creative_brief_json_text}\n"
                "=== END CREATIVE BRIEF ===\n\n"
            )
        else:
            parts.append(
                "No creative brief was resolved. If the source video path "
                "is present, default target_resolution to 1080p; otherwise "
                "reject.\n\n"
            )

        parts.append(
            "Produce the upscale plan in EXACTLY this shape:\n\n"
            f"{UPSCALE_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )

        return "".join(parts)

    def parse_output(self, raw: dict[str, Any]) -> UpscaleAgentOutput:
        return UpscaleAgentOutput.model_validate(raw)
