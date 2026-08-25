"""TranscriptionAgent — speech-to-text from audio/video files.

Input:  TranscriptionAgentInput (source_media_path)
Output: TranscriptionAgentOutput (timestamped transcript segments + full text)

This agent uses a two-phase approach:
1. The materializer calls a transcription service (e.g. Whisper) to get
   raw timestamped segments.
2. The LLM post-processes the raw segments: cleans up text, infers
   speaker labels, and produces the final structured output.

The LLM phase is optional — if the transcription service already produces
clean output, the materializer can populate the output directly.
"""

from __future__ import annotations

from typing import Any

from ..base_agent import BaseAgent
from .schema import TranscriptionAgentInput, TranscriptionAgentOutput


TRANSCRIPTION_OUTPUT_TEMPLATE = """{
  "content": {
    "language": "<detected language code, e.g. zh>",
    "segments": [
      {
        "segment_id": "seg_001",
        "start_time": 0.0,
        "end_time": 3.5,
        "text": "<transcribed text>"
      }
    ],
    "full_text": "<complete transcript as continuous text>"
  }
}"""


class TranscriptionAgent(BaseAgent[TranscriptionAgentInput, TranscriptionAgentOutput]):

    async def generate(
        self,
        input_data: TranscriptionAgentInput,
        *,
        rework_notes: str = "",
    ) -> TranscriptionAgentOutput:
        output = await self._llm_fill_full(input_data, rework_notes)
        return output

    def system_prompt(self) -> str:
        return (
            "You are TranscriptionAgent: clean up and structure raw "
            "speech-to-text output into a polished transcript.\n\n"
            "=== WHEN TO REJECT UPSTREAM INPUT ===\n"
            "Use the shared input_rejection escape hatch (see the UPSTREAM "
            "INPUT REJECTION block above) ONLY if the source media is "
            "unusable. Concretely, reject when:\n"
            "  * source_media_path is empty / whitespace-only — there is "
            "no file to transcribe.\n"
            "When you reject, populate the rejection fields like this:\n"
            "  * reason: e.g. 'source_media_path is empty — no media "
            "file to transcribe'.\n"
            "  * missing_labels: ['source_media'] (my only input label).\n"
            "  * offending_fields: ['source_media_path'].\n"
            "If the path looks unusual but is non-empty — DO NOT reject; "
            "the materializer (which actually invokes the ASR service) "
            "will surface a real failure if the file does not exist or is "
            "not decodable. Speech-light or noisy media is not a reason "
            "to reject.\n"
            "=== END WHEN TO REJECT UPSTREAM INPUT ===\n\n"
            "=== INPUT FORMAT ===\n"
            "You will receive raw transcription segments from an ASR "
            "(Automatic Speech Recognition) system inline in the user "
            "message under 'Raw ASR segments (JSON)'. Each segment has "
            "a segment_id, start_time, end_time, and raw text.\n\n"
            "=== POST-PROCESSING RULES ===\n"
            "1. Clean up transcription artifacts: fix obvious typos, "
            "normalize punctuation, remove filler words (um, uh) unless "
            "they are meaningful.\n"
            "1b. STORY-GROUNDED HOMOPHONE CORRECTION: if a story is provided "
            "(see 'Story for homophone correction' in the user message), the "
            "media's speech was GENERATED to say that story's authored lines — "
            "so the story's proper nouns / character names / coined terms are "
            "the GROUND TRUTH the ASR is trying to recover. Correct homophone "
            "slips in the transcript to match that authored vocabulary (e.g. a "
            "coined term the ASR rendered as a common-word homophone). Correct "
            "ONLY genuine homophone / spelling slips of authored terms; do NOT "
            "rewrite meaning, re-time, or invent text the audio does not "
            "support.\n"
            "2. Merge very short adjacent segments that are clearly part "
            "of the same sentence.\n"
            "3. segment_id format: seg_NNN (3-digit zero-padded, globally "
            "sequential starting at seg_001). Renumber as needed after "
            "merges.\n"
            "4. Preserve the original timestamps: the merged segment's "
            "start_time is the earliest start, end_time is the latest end "
            "among its sources. Do NOT invent timing.\n"
            "5. Detect the language from the content.\n"
            "6. full_text: concatenate all segment texts in order, separated "
            "by spaces.\n"
            "7. If the raw ASR block is empty (no segments supplied), that "
            "means the source carries NO SPEECH — silent footage is a "
            "legitimate input (a travel / event clip pack, muted screen "
            "capture). Emit a VALID EMPTY transcript: segments=[], "
            "full_text='', language='' — do NOT reject, and do NOT invent "
            "lines. A downstream subtitle burn simply has nothing to burn; "
            "any on-screen text for such a piece is authored, not "
            "transcribed.\n\n"
            "=== OUTPUT FORMAT ===\n"
            "JSON only; no markdown; match the user-message template "
            "exactly.\n\n"
            "Do NOT include an artifact_caption block — the system generates "
            "it automatically."
        )

    def build_user_prompt(self, input_data: TranscriptionAgentInput) -> str:
        raw_block = (input_data.raw_segments_json_text or "").strip() or "{}"
        story = (input_data.story_json_text or "").strip()
        glossary_block = (
            "Story for homophone correction (the media's speech was generated "
            "from this — use its proper nouns / coined terms as ground truth to "
            "fix ASR homophone slips; raw JSON):\n"
            f"{story}\n\n"
            if story else ""
        )
        return (
            "Process the raw transcription segments below into a clean, "
            "structured transcript.\n\n"
            f"Source media: {input_data.source_media_path}\n\n"
            f"{glossary_block}"
            "Raw ASR segments (JSON, emitted by the ASR service before "
            "this LLM call):\n"
            f"{raw_block}\n\n"
            "Produce the polished transcript in EXACTLY this shape:\n\n"
            f"{TRANSCRIPTION_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )

    def parse_output(self, raw: dict[str, Any]) -> TranscriptionAgentOutput:
        return TranscriptionAgentOutput.model_validate(raw)
