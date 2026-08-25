"""VoiceoverAgent descriptor — cine post-render narrator voice-over.

Slots into the EXISTING audio chain: emits the same artifact roles
NarratorAgent does (a narrator wav + a SubtitleAgent-shaped SRT track), so
audio_mix's ``narrator_audio`` label and compositor's ``subtitle_tracks`` label
recall them via caption with no special-casing.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from inference.generation import select_tts_service

from ..common_schema import ImageReferenceEntry, ResolvedArtifactEntry
from ..descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import VoiceoverAgent
from .evaluator import VoiceoverEvaluator
from .labels import INPUT_LABEL_SHOT_CLIPS, INPUT_LABEL_STORY
from .materializer import (
    VOICEOVER_AUDIO_SYS_ID,
    VOICEOVER_SRT_SYS_ID,
    VoiceoverMaterializer,
)
from .schema import VoiceoverAgentInput


def build_input(_step_id: str, resolved_artifacts: dict) -> BaseModel:
    """Loose-in: story payload as raw JSON text; the rendered clips ride the
    path channel (their paths are ffprobed by the materializer for the real
    timeline — no key access into upstream content)."""
    story = ResolvedArtifactEntry.coerce(resolved_artifacts.get(INPUT_LABEL_STORY))
    return VoiceoverAgentInput(
        story_json_text=json.dumps(story.payload or {}, ensure_ascii=False, indent=2),
        shot_clips=ImageReferenceEntry.list_from_resolved(
            resolved_artifacts.get(INPUT_LABEL_SHOT_CLIPS)
        ),
    )


def build_captions(agent_id: str, output_dict: dict) -> dict:
    content = output_dict.get("content", {})
    shots = content.get("shots", []) or []
    shot_count = len(shots)
    line_count = sum(len(s.get("vo_lines", []) or []) for s in shots)
    return {
        agent_id: {
            "caption": (
                f"[JSON MANIFEST] Cine voice-over plan: {line_count} narrator "
                f"line(s) across {shot_count} shot(s) (one narrator, authored "
                f"per-shot VO). Dev/debug view; downstream consumption goes "
                f"through the sibling audio / srt artifacts."
            ),
            "scope": "global",
        },
        VOICEOVER_AUDIO_SYS_ID: {
            "caption": (
                f"[BINARY WAV FILE · mime=audio/wav · sys_id "
                f"{VOICEOVER_AUDIO_SYS_ID}] Narrator voiceover audio bytes — the "
                f"authored per-shot VO laid across the rendered timeline. "
                f"Consumed by the audio-mix or compositor materializer."
            ),
            "scope": "global",
        },
        VOICEOVER_SRT_SYS_ID: {
            "caption": (
                f"[JSON MANIFEST · SRT cues] Narrator subtitle track: one cue "
                f"per voice-over line, timed against the narrator audio. "
                f"Consumed by the compositor step as a burn-in subtitle source."
            ),
            "scope": "global",
        },
    }


SPEC = AgentSpec(
    agent_id="VoiceoverAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_STORY,
            cardinality="single",
            description=(
                "The shot-rich story plan for a narration-driven piece — its "
                "shots carry authored narration in their notes (lines prefixed "
                "'VO:') and a spoken language, and the whole piece's spoken "
                "content lives in that voice-over (no on-screen character "
                "dialogue). I read each shot's VO, the language, and the "
                "genre / tone to author one narrator track. Pick the single "
                "shot-rich story plan."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_SHOT_CLIPS,
            cardinality="collection",
            optional=True,
            description=(
                "The rendered per-shot video clips of this piece (one mp4 per "
                "shot). I measure each clip's real duration to place the "
                "voice-over on the actual assembled timeline. When absent I "
                "fall back to the story's planned shot durations."
            ),
        ),
    ],
    output_description=(
        "cine_voiceover (one narrator voice-over track + a subtitle track): the "
        "authored per-shot VO, tightened to each shot's window, synthesized and "
        "laid across the rendered timeline as one narrator wav plus an SRT "
        "subtitle track — feeding the audio-mix and compositor steps."
    ),
    purpose_and_trigger=(
        """Author + synthesize the NARRATOR voice-over for an already-rendered narration-driven cinematic short (explainer / news / advertisement / travelogue) whose spoken content lives ONLY in the voice-over — the rendered clips carry foley/ambience but no on-screen dialogue, so without this track the film is wordless. Lays each shot's authored 'VO:' notes across the real timeline as one narrator track + a subtitle track. Trigger: include after the per-shot video clips are rendered for a narration-driven piece (the shots carry 'VO:' notes and no on-screen dialogue), before the audio mix. NOT for dialogue-driven dramatic pieces (their voice is the on-screen lip-synced dialogue) and NOT for illustrated-storytelling slideshows (that is NarratorAgent over still illustrations)."""
    ),
    input_preamble=(
        "I author and synthesize the single narrator voice-over for a "
        "narration-driven cinematic short whose words live only in the VO. I "
        "read the shot-rich story (each shot's authored 'VO:' notes + the "
        "spoken language) and the rendered clips (for real timing)."
    ),
)


def materializer_factory(services: dict[str, Any]) -> VoiceoverMaterializer:
    return VoiceoverMaterializer(tts_service=services["tts_service"])


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: VoiceoverAgent(llm_client=llm),
    evaluator_factory=VoiceoverEvaluator,
    build_input=build_input,
    build_captions=build_captions,
    service_factories={"tts_service": lambda ctx: select_tts_service()},
    materializer_factory=materializer_factory,
)
