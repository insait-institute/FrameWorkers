"""VoiceoverAgent — plan the cine post-render narrator voice-over.

LLM step only: read the shot-rich story (loose-in JSON text), pull each shot's
authored ``VO:`` notes VERBATIM, and infer a narrator voice direction matched to
genre / tone / spoken language. The materializer ffprobes the rendered clips,
TTS-synthesizes, places + atempo-fits the lines into one ``aud_voiceover_full``
track + a ``voiceover_srt`` subtitle track.

Ports the ``sub_agents/narration`` CRAFT for the authored-VO (``run_scripted``)
path: ``_vo_lines_from_notes`` (VO: extraction) + ``_infer_voice_instructions``
(de-hardcoded narrator persona) — folded into ONE structured LLM call here (the
agents/ FORM).

NOT a rewrite step (2026-08-03). This agent used to "tighten" the authored VO to
fit its shot, which made it a second author with less context than the first:
on topic 16 it paraphrased a script the user had explicitly supplied verbatim
and dropped a verified figure (the 250x surface pressure) on the way. Fitting
the words to the window is the BRAIN's job, enforced by the shared speaking
budget in ``_shot_craft/brain_common.VO_SPEAKING_BUDGET`` and checked by
``StoryBrainEvaluator``; by the time the script reaches here it is final.
"""

from __future__ import annotations

from ..base_agent import BaseAgent
from .schema import VoiceoverAgentInput, VoiceoverAgentOutput


VOICEOVER_OUTPUT_TEMPLATE = """{
  "content": {
    "language": "<ISO 639-1 code of the spoken (narrator) language>",
    "voice": "",
    "voice_instructions": "<40-100 words English narrator direction — GENDER first, then timbre / pace / accent / emotional register; the narrator SPEAKS the video's spoken language, so name that language + a natural NATIVE accent; match genre+tone (news→measured broadcast / explainer→calm friendly teacher / ad→brand mood)>",
    "shots": [
      {
        "shot_id": "<echo the shot id verbatim>",
        "vo_lines": ["<this shot's authored VO lines, copied WORD FOR WORD from its notes, one array entry per VO: line; [] if this shot has no authored VO (narrated silently)>"]
      }
    ]
  }
}"""


class VoiceoverAgent(BaseAgent[VoiceoverAgentInput, VoiceoverAgentOutput]):

    async def generate(
        self,
        input_data: VoiceoverAgentInput,
        *,
        rework_notes: str = "",
    ) -> VoiceoverAgentOutput:
        output = await self._llm_fill_full(input_data, rework_notes)
        return output

    def system_prompt(self) -> str:
        return (
            "You are VoiceoverAgent: you author the NARRATOR voice-over track for "
            "an ALREADY-RENDERED cinematic short whose spoken content lives only "
            "in the voice-over (the video clips carry foley / ambient but no "
            "on-screen dialogue). One narrator, reading over the picture.\n\n"
            "=== WHEN TO REJECT UPSTREAM INPUT ===\n"
            "Reject (input_rejection) ONLY if NO shot in the story carries any "
            "authored narration to voice — i.e. not a single shot has a 'VO:' note "
            "AND there is no narrator/voice-only character whose lines you could "
            "read. A piece with on-screen character dialogue but no narration is a "
            "valid reject here (it needs dialogue audio, not a voice-over). When "
            "rejecting set missing_labels=['story'].\n"
            "=== END WHEN TO REJECT UPSTREAM INPUT ===\n\n"
            "=== INPUT ===\n"
            "You receive the shot-rich story as RAW JSON TEXT. Read it and find, "
            "for EACH shot (in order): its id, its planned duration (seconds), and "
            "its AUTHORED narration — the lines in that shot's notes prefixed "
            "'VO:' (a narrator/voice-only character's dialogue lines also count as "
            "narration). Do NOT assume field names — read the JSON shape.\n\n"
            "=== WHAT TO PRODUCE ===\n"
            "1) Per shot, copy its authored VO lines through VERBATIM — word "
            "for word, one array entry per 'VO:' line, in order. You are the "
            "VOICE of this script, not its editor: do NOT reword, tighten, "
            "merge, summarize, translate, or drop anything, and do NOT add a "
            "line that was not authored. The words were written against this "
            "shot's duration upstream, and they routinely carry facts a user "
            "verified — a figure, a name, a date. Rewriting them is how such a "
            "fact silently disappears from the finished film. Strip only the "
            "'VO:' marker itself and surrounding whitespace. A shot with no "
            "authored VO gets an empty vo_lines list (narrated silently); "
            "lines marked 'SUBTITLE (panel N):' are on-screen text, not "
            "speech — never voice them.\n"
            "2) voice_instructions: 40-100 words of English directing the narrator "
            "— GENDER (and age feel) FIRST (the TTS backend selects the voice from "
            "it), then timbre / pace / accent / emotional register. The narrator "
            "SPEAKS the story's spoken language — name that language and a natural "
            "NATIVE accent. Match the genre + tone (news → clear measured "
            "broadcast; explainer → calm clear friendly teacher; ad → the brand "
            "mood). Describe a persona; do NOT name an OpenAI voice.\n"
            "3) voice: leave \"\" (the backend derives it from voice_instructions) "
            "unless an explicit capitalized Gemini prebuilt voice name is wanted.\n\n"
            "Echo every shot id verbatim, in story order. JSON only; no markdown. "
            "Do NOT include an artifact_caption block — the system adds it."
        )

    def build_user_prompt(self, input_data: VoiceoverAgentInput) -> str:
        return (
            "Voice the narrator track from the shot-rich story below. For each "
            "shot, copy its authored 'VO:' notes through word for word; infer a "
            "fitting narrator voice direction.\n\n"
            "=== STORY (raw JSON — read shots, durations, VO: notes, language) ===\n"
            f"{input_data.story_json_text}\n"
            "=== END STORY ===\n\n"
            "Output JSON exactly matching this template (one entry per shot, in "
            "order):\n\n"
            f"{VOICEOVER_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )
