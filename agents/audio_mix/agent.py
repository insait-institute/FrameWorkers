"""AudioMixAgent — plan the single film-wide final audio track.

Input:  AudioMixAgentInput (video + optional music + optional ambience JSON text + file paths)
Output: AudioMixAgentOutput (empty content envelope — all binary lives under sys_id ``aud_final``)

The LLM's only job here is the upstream-input rejection gate. The
materializer does the actual work: extract the video's audio track
(the in-clip baked dialogue + foley), amix with the optional global
music / ambience tracks (duration=first), and emit one final wav
registered under sys_id ``aud_final``.
"""

from __future__ import annotations

from typing import Any

from ..base_agent import BaseAgent
from .schema import AudioMixAgentInput, AudioMixAgentOutput


AUDIOMIX_OUTPUT_TEMPLATE = """{
  "content": {
    "language": "<ISO 639-1 code of the asset's primary language>"
  }
}"""


class AudioMixAgent(BaseAgent[AudioMixAgentInput, AudioMixAgentOutput]):

    async def generate(self, input_data: AudioMixAgentInput, *, rework_notes: str = "") -> AudioMixAgentOutput:
        output = await self._llm_fill_full(input_data, rework_notes)
        return output

    def system_prompt(self) -> str:
        return (
            "You are AudioMixAgent: gate the inputs for the final "
            "film-wide audio mix. The actual amix happens in the "
            "materializer; your JSON output is just an envelope.\n\n"
            "=== WHEN TO REJECT UPSTREAM INPUT ===\n"
            "Use the shared input_rejection escape hatch ONLY when "
            "there is literally nothing to mix. Reject only when ALL "
            "of these are true:\n"
            "  * video_file_path is empty (no rendered mp4 available, "
            "so no baked dialogue+foley track to extract).\n"
            "  * narrator_file_path is empty (no narrator voiceover "
            "wav available either).\n"
            "  * music_file_path is empty (no music wav).\n"
            "  * ambience_file_path is empty (no ambience wav).\n"
            "If ANY of these four file paths is non-empty — DO NOT "
            "reject; the materializer will mix whatever sources exist. "
            "A storytelling chain produces narrator + optional music + "
            "optional ambience but NO video — that's a perfectly valid "
            "mix. A video-only chain with no music or ambience is also "
            "valid (the mix becomes a pass-through of the video's "
            "baked audio). Don't reject just because video JSON is "
            "missing or has no scenes — the materializer reads the wav "
            "files directly via file paths, not via JSON shape.\n"
            "When you reject, populate:\n"
            "  * reason: 'no audio sources available to mix'.\n"
            "  * missing_labels: ['video_file', 'narrator_audio', "
            "'music_file', 'ambience_file'].\n"
            "  * offending_fields: ['video_file_path', "
            "'narrator_file_path', 'music_file_path', "
            "'ambience_file_path'].\n"
            "=== END WHEN TO REJECT UPSTREAM INPUT ===\n\n"
            "=== OUTPUT SHAPE ===\n"
            "Emit the envelope with only `content.language` set (the "
            "ISO 639-1 code of the mix's primary language). The final "
            "wav is registered as a separate artifact (sys_id "
            "'aud_final') in workspace memory; do NOT include any "
            "audio asset / uri / file-path field in your JSON output.\n\n"
            "JSON only; no markdown.\n"
            "Do NOT include an artifact_caption block."
        )

    def build_user_prompt(self, input_data: AudioMixAgentInput) -> str:
        parts = ["Mix these source tracks into one film-wide audio track.\n\n"]
        # File-path table is the AUTHORITATIVE source for the reject
        # rule — the materializer reads bytes from these paths. Render
        # them up front so the LLM can apply the rule correctly without
        # having to infer from JSON manifests alone.
        parts.append(
            "=== AUDIO SOURCE FILE PATHS (authoritative for reject rule) ===\n"
            f"video_file_path:    {input_data.video_file_path or '(empty)'}\n"
            f"narrator_file_path: {input_data.narrator_file_path or '(empty)'}\n"
            f"music_file_path:    {input_data.music_file_path or '(empty)'}\n"
            f"ambience_file_path: {input_data.ambience_file_path or '(empty)'}\n"
            "=== END FILE PATHS ===\n\n"
        )
        parts.append(
            f"=== VIDEO PACKAGE (structural manifest) ===\n"
            f"{input_data.video_json_text}\n=== END ===\n\n"
        )
        if input_data.music_json_text:
            parts.append(
                f"=== MUSIC (global BGM) ===\n"
                f"{input_data.music_json_text}\n=== END ===\n\n"
            )
        if input_data.ambience_json_text:
            parts.append(
                f"=== AMBIENCE (global room-tone) ===\n"
                f"{input_data.ambience_json_text}\n=== END ===\n\n"
            )
        parts.append(f"Output:\n{AUDIOMIX_OUTPUT_TEMPLATE}\n\nReturn JSON only.")
        return "".join(parts)

    def parse_output(self, raw: dict[str, Any]) -> AudioMixAgentOutput:
        return AudioMixAgentOutput.model_validate(raw)
