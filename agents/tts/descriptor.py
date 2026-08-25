"""SlideshowNarratorAgent descriptor — built from a single AgentSpec."""

from __future__ import annotations

import json

from pydantic import BaseModel

from inference.generation import select_transcription_service, select_tts_service

from ..common_schema import ResolvedArtifactEntry
from ..descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import SlideshowNarratorAgent
from .evaluator import SlideshowNarratorEvaluator
from .labels import (
    INPUT_LABEL_NARRATION_SCRIPT,
    INPUT_LABEL_NARRATOR_VOICE,
    INPUT_LABEL_SUPPLIED_AUDIO,
)
from .materializer import (
    NARRATOR_AUDIO_SYS_ID,
    NARRATOR_SEGMENT_TIMING_SYS_ID,
    NARRATOR_SRT_SYS_ID,
    NarratorMaterializer,
)
from .schema import SlideshowNarratorAgentInput


def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    narration = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_NARRATION_SCRIPT)
    )
    # Recall the upstream creative head's narrator-voice decision off its own
    # DEDICATED flat voice-spec artifact (sys_id narrator_voice_spec). Reading a
    # dedicated flat voice-spec artifact's {voice, voice_instructions} payload is
    # a TYPED channel — NOT producer-content-schema key-access (the producer's
    # own content schema is the narration script; this artifact's shape is the
    # contract between the brain's materializer and this build_input). The voice
    # is carried straight into typed_input and never enters the agent's LLM.
    # Absent (empty entry) for plain narration scripts → both fields stay "".
    voice_spec = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_NARRATOR_VOICE)
    )
    vs = voice_spec.payload or {}
    # Optional user-supplied audio track: when present, the materializer drives
    # timing from it (ASR) and muxes it instead of synthesizing TTS. Only the
    # binary file path is needed — carried on the typed channel, never the LLM.
    supplied_audio = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_SUPPLIED_AUDIO)
    )
    return SlideshowNarratorAgentInput(
        narration_script_json_text=json.dumps(
            narration.payload or {}, ensure_ascii=False, indent=2
        ),
        voice=str(vs.get("voice", "") or ""),
        voice_instructions=str(vs.get("voice_instructions", "") or ""),
        supplied_audio_path=supplied_audio.path or "",
    )


def build_captions(agent_id: str, output_dict: dict) -> dict:
    # Four separate captions so downstream consumers can resolve each
    # artifact to the right compositor input label:
    #   - SlideshowNarratorAgent JSON snapshot → dev/debug, not routed
    #   - aud_narrator_full wav       → audio_package label
    #   - narrator_srt JSON           → subtitle_tracks label (SubtitleAgent shape)
    #   - narrator_segment_timing JSON → segment_timing label (slideshow mode)
    content = output_dict.get("content", {})
    lines = content.get("lines", []) or []
    line_count = len(lines)
    seg_count = len({l.get("segment_id") for l in lines if l.get("segment_id")})
    total_dur = content.get("total_duration_sec", 0.0)
    language = content.get("language", "") or "und"

    return {
        agent_id: {
            "caption": (
                f"[JSON MANIFEST] Narrator session manifest: "
                f"{line_count} line(s), {seg_count} segment(s), total "
                f"{total_dur:.1f}s. Per-line / per-segment timing. "
                f"Dev/debug view; downstream consumption goes through "
                f"the sibling audio / srt / timing artifacts."
            ),
            "scope": "global",
        },
        NARRATOR_AUDIO_SYS_ID: {
            "caption": (
                f"[BINARY WAV FILE · mime=audio/wav · sys_id "
                f"aud_narrator_full] Narrator voiceover audio bytes "
                f"({total_dur:.1f}s, language={language}). Concatenated "
                f"TTS for an illustrated-storytelling video. Consumed "
                f"by the audio-mix or compositor materializer."
            ),
            "scope": "global",
        },
        NARRATOR_SRT_SYS_ID: {
            "caption": (
                f"[JSON MANIFEST · SRT cues] Narrator subtitle track "
                f"(language={language}): one cue per narration line, "
                f"timed against the narrator audio. Consumed by the "
                f"compositor step as a burn-in subtitle source."
            ),
            "scope": "global",
        },
        NARRATOR_SEGMENT_TIMING_SYS_ID: {
            "caption": (
                f"[JSON MANIFEST] Narrator per-segment timing: "
                f"{seg_count} segment(s) with start / end / duration "
                f"seconds. Used by a slideshow compositor to set how "
                f"long each illustration stays on screen."
            ),
            "scope": "global",
        },
    }


def materializer_factory(services: dict) -> NarratorMaterializer:
    return NarratorMaterializer(
        audio_service=services["audio_service"],
        transcription_service=services["transcription_service"],
    )


SPEC = AgentSpec(
    agent_id="NarratorAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_NARRATION_SCRIPT,
            cardinality="single",
            description=(
                "The narration script manifest (JSON) carrying segments and "
                "lines — per-line TTS text plus pause_after_ms. Produced by "
                "the narration step. I TTS each line, concat with per-line "
                "pauses, and emit a full narrator wav plus timed SRT plus "
                "per-segment timing for slideshow alignment."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_NARRATOR_VOICE,
            cardinality="single",
            optional=True,
            description=(
                "Optional. The narrator voice direction the upstream creative "
                "head chose (voice name + free-form tone / pace / warmth "
                "instructions). I pass it to the TTS engine AS-IS; I do not "
                "invent or rewrite a voice. Absent for plain narration scripts "
                "that don't specify a voice."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_SUPPLIED_AUDIO,
            cardinality="single",
            optional=True,
            description=(
                "Optional. A user-SUPPLIED audio track (an ingested podcast, a "
                "recorded recitation, a read-aloud narration the user uploaded). "
                "When present I do NOT synthesize TTS: I transcribe this track "
                "for real per-segment timestamps, time the slideshow to those, "
                "and mux THIS audio as the voiceover — so the illustrations "
                "follow the supplied audio's real pacing. Absent for the normal "
                "TTS-generated narration."
            ),
        ),
    ],
    output_description=(
        "narrator_voiceover (full wav + timed SRT + per-segment timing) for "
        "an illustrated-storytelling video."
    ),
    purpose_and_trigger=(
        """Render a narration script as a continuous narrator voiceover: per-line TTS concatenated with inter-line pauses, emitted as a full wav + a line-level SRT + a per-segment timing manifest for slideshow alignment. If the user SUPPLIED their own audio track (an uploaded podcast, a recorded recitation, a read-aloud narration), I instead transcribe THAT track for real timestamps, time the slideshow to it, and mux it as the voiceover — no TTS. Trigger: user asks for narrated voiceover where the script is line-by-line (not per-shot dialogue), OR wants a slideshow synced to a supplied audio track. Requires a narration script as upstream input."""
    ),
    input_preamble=(
        "I render the narration script as a continuous narrator voiceover. "
        "I TTS each line individually (so timing is per-line accurate), insert "
        "pauses, and emit a full wav plus a timed SRT plus a per-segment "
        "timing manifest the slideshow compositor uses."
    ),
)


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: SlideshowNarratorAgent(llm_client=llm),
    evaluator_factory=SlideshowNarratorEvaluator,
    build_input=build_input,
    build_captions=build_captions,
    # TTS-specific selector (FW_TTS_BACKEND=gemini → Gemini TTS); music / ambience
    # keep select_audio_service (fal). Default stays fal — behavior unchanged.
    service_factories={
        "audio_service": lambda ctx: select_tts_service(),
        # STT for supplied-audio mode (real per-segment timestamps). Unused in
        # the default TTS path — selected lazily by the service registry.
        "transcription_service": lambda ctx: select_transcription_service(),
    },
    materializer_factory=materializer_factory,
)
