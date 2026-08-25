"""IllustratedStoryAgent descriptor — built from a single AgentSpec."""

from __future__ import annotations

import json

from pydantic import BaseModel

from ..common_schema import ResolvedArtifactEntry
from ..descriptor import AgentSpec, InputLabelSpec, SubAgentDescriptor
from .agent import IllustratedStoryAgent
from .evaluator import IllustratedStoryEvaluator
from .labels import (
    INPUT_LABEL_CREATIVE_BRIEF,
    INPUT_LABEL_REFERENCE_IMAGES,
    INPUT_LABEL_SOURCE_TRANSCRIPT,
)
from .materializer import VOICE_SPEC_SYS_ID, IllustratedStoryMaterializer
from .schema import IllustratedStoryAgentInput


def build_input(
    _step_id: str,
    resolved_artifacts: dict,
) -> BaseModel:
    """Pass-through: raw brief payload as JSON text for the LLM to read.

    When a source_transcript is resolved (the user supplied an audio recording
    whose spoken words ARE the content), pass it too — the LLM narrates those
    words verbatim instead of inventing a text.
    """
    brief = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_CREATIVE_BRIEF)
    )
    transcript = ResolvedArtifactEntry.coerce(
        resolved_artifacts.get(INPUT_LABEL_SOURCE_TRANSCRIPT)
    )
    refs = ResolvedArtifactEntry.coerce_list(
        resolved_artifacts.get(INPUT_LABEL_REFERENCE_IMAGES)
    )
    ref_payloads = [r.payload or {} for r in refs]
    return IllustratedStoryAgentInput(
        creative_brief_json_text=json.dumps(
            brief.payload or {}, ensure_ascii=False, indent=2
        ),
        reference_images_json_text=json.dumps(
            ref_payloads, ensure_ascii=False, indent=2
        ) if ref_payloads else "",
        source_transcript_json_text=(
            json.dumps(transcript.payload, ensure_ascii=False, indent=2)
            if transcript.payload else ""
        ),
    )


def build_captions(agent_id: str, output_dict: dict) -> dict:
    # Caption role: tell downstream IllustrationAgent + SlideshowNarratorAgent
    # there's an illustrated-storytelling script available. Counts are
    # neutral; art-style text is in payload, not caption.
    # See MEMORY:feedback_caption_role_not_content.
    content = output_dict.get("content", {})
    seg_count = len(content.get("segments", []))
    line_count = sum(len(s.get("lines", [])) for s in content.get("segments", []))
    return {
        agent_id: {
            "caption": (
                f"Illustrated-storytelling narration script — the "
                f"NARRATIVE PLAN of this film: {seg_count} segment(s), "
                f"{line_count} narrator line(s). Carries per-segment "
                f"image_prompt + optional on-screen key-point card + "
                f"per-line TTS text + cross-segment art-style anchor. "
                f"Consumed by an illustration image step and a narrator "
                f"TTS step."
            ),
            "scope": "global",
        },
        # The brain's narrator-voice decision rides its own flat artifact so the
        # downstream narrator TTS step feeds it to the engine VERBATIM (read off
        # the artifact by the narrator materializer), never through that step's
        # LLM. Caption = role/载体, not the voice text
        # (feedback_caption_role_not_content). Restored from the merged
        # StorybookAgent head.
        VOICE_SPEC_SYS_ID: {
            "caption": (
                "Narrator voice direction (gender / tone / pace / warmth) the "
                "illustrated-story author cast for the read-aloud narration — "
                "consumed by the narrator TTS step."
            ),
            "scope": "global",
        },
    }


def materializer_factory(services: dict) -> IllustratedStoryMaterializer:
    """Pure dict -> JSON-bytes materializer; needs no media service."""
    return IllustratedStoryMaterializer()


SPEC = AgentSpec(
    agent_id="NarrationAgent",
    inputs=[
        InputLabelSpec(
            name=INPUT_LABEL_CREATIVE_BRIEF,
            cardinality="single",
            description=(
                "A natural-language brief or prose describing the story to "
                "tell. May be a short prompt ('a story about a lonely "
                "lighthouse keeper') or a long already-written prose / "
                "outline. The caption describes it as a creative brief / "
                "project intent description. Pick the single most recent / "
                "most authoritative such brief."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_SOURCE_TRANSCRIPT,
            cardinality="single",
            optional=True,
            description=(
                "OPTIONAL: a transcription of a user-SUPPLIED audio recording "
                "whose spoken words ARE the content — a recited poem, a podcast, "
                "a read-aloud story (timestamped segments + the exact text of "
                "what was said). When present, my narration IS those exact words "
                "verbatim (I segment + illustrate them); I do NOT invent a "
                "different poem/story. Recall it only when the creative material "
                "lives in an uploaded audio track, not written in the brief; "
                "omit for plain text-only briefs."
            ),
        ),
        InputLabelSpec(
            name=INPUT_LABEL_REFERENCE_IMAGES,
            cardinality="collection",
            optional=True,
            description=(
                "OPTIONAL: the JSON descriptor artifact(s) from the "
                "image-intake step, listing every image the user uploaded as "
                "a visual REFERENCE with its description. Present whenever "
                "the brief supplies photos the finished pictures must match — "
                "a real place, a real product, a person. Include them all, in "
                "upload order: I decide which uploaded image locks which "
                "recurring subject and record it as reference_image_index, "
                "and the illustration stage then anchors to that file instead "
                "of inventing the look from my prose."
            ),
        ),
    ],
    output_description=(
        "narration_script (language + overall_style + narrator voice casting + "
        "segments with per-segment image_prompt and per-line TTS text); also "
        "emits a flat narrator_voice_spec artifact for the narrator TTS step."
    ),
    purpose_and_trigger=(
        """Produce a narrator-voice script for an illustrated-storytelling video: the visual track is a sequence of still illustrations timed to a narrator voiceover. Split the story into illustration-aligned segments, each carrying its own image_prompt and per-line TTS text. This is the single creative head for the WHOLE illustrated-storytelling family, spanning the full register spectrum — from a SIMPLE children's / bedtime read-along picture book (有声绘本: a gentle single short line per illustration, one warm narrator voice, the read-aloud text shown as a read-along caption) to a RICHER multi-voice dramatic audiobook (multi-line, often multi-character narration with dialogue rendered in prose). Infer the register from the brief — do not assume one. Trigger: user asks for an illustrated audiobook / narrated picture book / children's storybook video / bedtime read-along / story-time slideshow where stills are timed to a voiceover. The output is a script document, not a screenplay; it has no per-shot breakdown, dialogue blocking, or camera direction. Segment freely: one short line per illustration for a children's book, several lines for a dramatic telling — whatever the story warrants. A user-supplied AUDIO recording is not by itself a reason to pick me: I am chosen by the FORM the user asked for — stills timed to a voice — not by the fact that a voice was uploaded. A piece the brief describes as a documentary, a report, a commercial or a film is not mine even when its narration arrives as a recording. But ONCE I am the right form and the creative material is spoken IN that recording (a recited poem, a podcast, a read-aloud story) rather than written in the brief, the audio must FIRST be transcribed and the transcript handed to me as source_transcript; I then narrate the ACTUAL spoken words verbatim (segment + illustrate them), never an invented substitute text — otherwise the subtitles and illustrations would not match the voice."""
    ),
    input_preamble=(
        "I am the creative head for illustrated-storytelling videos. "
        "I take a creative brief or long prose and produce a narrator-voice "
        "script split into illustration-aligned segments."
    ),
)


DESCRIPTOR = SubAgentDescriptor.from_spec(
    SPEC,
    agent_factory=lambda llm: IllustratedStoryAgent(llm_client=llm),
    evaluator_factory=IllustratedStoryEvaluator,
    build_input=build_input,
    build_captions=build_captions,
    materializer_factory=materializer_factory,
)
