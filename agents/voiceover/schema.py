"""Schema for VoiceoverAgent — cine post-render NARRATOR voice-over.

This is the agents/ FORM of the verified ``sub_agents/narration.run_scripted``
CRAFT: lay the AUTHORED per-shot VO (each shot's ``VO:`` notes) across the
rendered timeline as one continuous narrator track. Used for narration-driven
cine pieces (explainer / news / ad / travelogue) whose spoken content lives
ONLY in the voice-over — the Seedance clips carry foley + ambient but no
on-screen dialogue, so without this track the film is wordless.

Distinct from:
  * NarratorAgent — the illustrated-storytelling TTS executor (per-PAGE, timed
    to page pauses). VoiceoverAgent is per-SHOT, timed to rendered clip
    durations, fed by the story's authored ``VO:`` notes.
  * sub_agents/narration.run() (ASR-gap) — places connective VO in the silent
    gaps of a DIALOGUE film. That mode (ASR the rendered speech) is NOT ported
    here yet; this is the ASR-free authored-VO path.

The agent (LLM) plans the per-shot VO lines + narrator voice; the materializer
ffprobes the rendered clips, TTS-synthesizes + atempo-fits + places each line
into ONE timeline-spanning ``aud_voiceover_full`` wav plus a ``voiceover_srt``
subtitle track — the SAME artifact roles NarratorAgent emits, so they slot into
the existing audio_mix (narrator_audio) + compositor (subtitle_tracks) chain
unchanged.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..common_schema import ImageReferenceEntry


# ---------------------------------------------------------------------------
# Content sub-models
# ---------------------------------------------------------------------------

class VoiceoverShot(BaseModel):
    """One shot's authored voice-over, condensed to its spoken window."""

    shot_id: str = ""
    vo_lines: list[str] = Field(
        default_factory=list,
        json_schema_extra={"creative": True},
        description="The narrator lines for this shot (the shot's authored 'VO:' "
                    "notes, tightened to fit a GENTLE read within the shot's "
                    "duration). Empty list = this shot is narrated silently "
                    "(foley only).",
    )


class VoiceoverContent(BaseModel):
    # ISO 639-1 code of the narrator's SPOKEN language. Lives on content (the
    # output's only block); propagates downstream. Replaces Meta.
    language: str = Field(
        default="en",
        description="ISO 639-1 code of the NARRATOR's spoken language — COPY it from "
                    "the upstream story's `dialogue_language` (Mandarin → 'zh', English "
                    "→ 'en', Japanese → 'ja'). Do NOT leave empty and do NOT blindly emit "
                    "'en' for a non-English piece: the compositor tags this VO's subtitle "
                    "track with this code and uses it to decide whether to burn or skip "
                    "the track against the requested subtitle_language — an empty / wrong "
                    "code (which degrades to 'und') breaks the no-double-subtitle filter.",
    )
    voice: str = Field(
        default="",
        description="Empty → the TTS backend derives the voice from "
                    "voice_instructions. OR an explicit capitalized Gemini "
                    "prebuilt voice name. NEVER OpenAI names.",
    )
    voice_instructions: str = Field(
        default="",
        json_schema_extra={"creative": True},
        description="40-100 words of English TTS direction for the narrator — "
                    "GENDER first (the backend selects the voice from it), then "
                    "timbre / pace / accent / register, matched to the piece's "
                    "genre + tone + SPOKEN LANGUAGE (news → measured broadcast; "
                    "explainer → calm friendly teacher; ad → brand mood).",
    )
    shots: list[VoiceoverShot] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Top-level I/O
# ---------------------------------------------------------------------------

class VoiceoverAgentInput(BaseModel):
    """Input payload for VoiceoverAgent.

    ``story_json_text`` is the upstream shot-rich story plan as raw JSON text
    (loose-in — the LLM reads each shot's ``VO:`` notes, the spoken language,
    the genre/tone, and the PLANNED per-shot durations as the condense budget;
    no Python key-access).

    ``shot_clips`` are the rendered per-shot video clips (``clip_{shot_id}``);
    the materializer ffprobes each for its ACTUAL duration to place the VO on
    the real timeline. Each entry's caption / scope carries its shot id.
    """

    story_json_text: str = ""
    shot_clips: list[ImageReferenceEntry] = Field(default_factory=list)


class VoiceoverAgentOutput(BaseModel):
    content: VoiceoverContent = Field(default_factory=VoiceoverContent)
