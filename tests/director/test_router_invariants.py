"""Structural plan invariants in ``director_agent.router`` (code-level, prompt-free).

These rules are the demo-first safety net that holds for every routing model
(Gemini today, the Qwen routing LoRA when it is up): they reject / repair
plans that could not execute as intended, and never touch the routing prompt.
"""
from __future__ import annotations

import pytest

from director_agent.router import (
    PlanStepSpec,
    _plan_invariant_violations,
    _repair_plan_invariants,
)

ALLOWED = [
    "BriefEnricherAgent", "IntakeImageAgent", "IntakeVideoAgent", "IntakeAudioAgent",
    "TranscriptionAgent", "TranslationAgent", "CompositorAgent", "VideoExtendAgent",
    "VideoAnalysisAgent", "HighlightAgent", "AudioMixAgent", "NarrationAgent",
    "IllustrationAgent", "NarratorAgent", "UpscaleAgent", "NarrativeAgent",
    "TravelogueAgent", "ExplainerAgent", "NewsBroadcastAgent", "AdvertisementAgent",
    "AdaptationAgent", "KeyframeSheetAgent", "ShotPromptAgent", "ClipAgent",
    "VoiceoverAgent",
]
CINE = ["NarrativeAgent", "KeyframeSheetAgent", "ShotPromptAgent", "ClipAgent"]
# Rule 7: a delivered film ends TranscriptionAgent -> CompositorAgent. The
# transcript is what CompositorAgent burns as subtitles; without it the booth's
# noise floor swallows the dialogue entirely.
CAPS = ["TranscriptionAgent", "CompositorAgent"]
IMG = [{"filename": "IMG_0001.jpg", "mime": "image/jpeg"}]
VID = [{"filename": "clip.mp4", "mime": "video/mp4"}]


def _plan(*ids: str) -> list[PlanStepSpec]:
    return [PlanStepSpec(agent_id=a, intent=f"do {a}") for a in ids]


def _ids(plan) -> list[str]:
    return [s.agent_id for s in plan]


def _repaired(*ids: str, uploads=None) -> list[str]:
    plan = _plan(*ids)
    v = _plan_invariant_violations(plan, uploads)
    assert v, "test expects a violation"
    return _ids(_repair_plan_invariants(plan, ALLOWED, v, uploads))


# --- sound plans pass untouched --------------------------------------------

@pytest.mark.parametrize("ids,uploads", [
    (CINE + CAPS, []),
    (["ExplainerAgent", "KeyframeSheetAgent", "ShotPromptAgent", "ClipAgent",
      "VoiceoverAgent", "AudioMixAgent", "TranscriptionAgent", "CompositorAgent"], []),
    (["IntakeVideoAgent", "UpscaleAgent"], VID),              # raw upscale IS the deliverable
    (["IntakeVideoAgent", "VideoAnalysisAgent", "HighlightAgent"], VID),
    (["IntakeImageAgent", "BriefEnricherAgent"] + CINE + CAPS, IMG),
    (["NarrationAgent", "IllustrationAgent", "NarratorAgent", "TranscriptionAgent", "CompositorAgent"], []),
    (["NarrationAgent", "IllustrationAgent", "NarratorAgent", "TranscriptionAgent", "CompositorAgent"], []),
    (["IntakeVideoAgent", "HighlightAgent"], None),            # uploads unknown -> rule 4 skipped
])
def test_sound_plans_have_no_violations(ids, uploads):
    assert _plan_invariant_violations(_plan(*ids), uploads) == []


# --- rule 1 / 2: CompositorAgent terminal ------------------------------------

def test_missing_compositor_after_clip_is_appended():
    assert _repaired(*CINE) == CINE + CAPS


def test_extend_only_gets_compositor_appended():
    # Standing demo-first decision (CLAUDE.md): VideoExtendAgent counts as a
    # video producer, so even an extend-only plan ends with the compositor —
    # the booth harvests ``compositor_final`` first. The routing eval GT
    # disagrees (raw extend is the deliverable there); this test pins the
    # production behaviour so a change to it is deliberate.
    assert _repaired("IntakeVideoAgent", "VideoExtendAgent", uploads=VID) == [
        "IntakeVideoAgent", "VideoExtendAgent", "TranscriptionAgent", "CompositorAgent",
    ]


def test_compositor_not_last_is_moved_keeping_its_intent():
    plan = _plan("IntakeVideoAgent", "HighlightAgent", "CompositorAgent", "UpscaleAgent")
    plan[2] = PlanStepSpec(agent_id="CompositorAgent", intent="the original intent")
    v = _plan_invariant_violations(plan, VID)
    out = _repair_plan_invariants(plan, ALLOWED, v, VID)
    assert _ids(out) == ["IntakeVideoAgent", "HighlightAgent", "UpscaleAgent", "TranscriptionAgent", "CompositorAgent"]
    assert out[-1].intent == "the original intent"


def test_clip_then_upscale_after_compositor():
    assert _repaired(*CINE, "CompositorAgent", "UpscaleAgent") == CINE + ["UpscaleAgent", "TranscriptionAgent", "CompositorAgent"]


# --- rule 3: VoiceoverAgent needs AudioMixAgent ------------------------------

def test_voiceover_without_mix_gets_mix_inserted_right_after():
    out = _repaired("TravelogueAgent", "KeyframeSheetAgent", "ShotPromptAgent", "ClipAgent",
                    "VoiceoverAgent", "TranslationAgent", "CompositorAgent")
    assert out == ["TravelogueAgent", "KeyframeSheetAgent", "ShotPromptAgent", "ClipAgent",
                   "VoiceoverAgent", "AudioMixAgent", "TranslationAgent", "TranscriptionAgent", "CompositorAgent"]


def test_narrator_agent_does_not_require_mix():
    # illustrated chain: NarratorAgent wav goes straight to the compositor.
    assert _plan_invariant_violations(
        _plan("NarrationAgent", "IllustrationAgent", "NarratorAgent", *CAPS), []
    ) == []


# --- rule 4: uploads <-> intake steps ----------------------------------------

def test_orphan_upload_gets_its_intake_prepended():
    out = _repaired(*CINE, "CompositorAgent", uploads=IMG)
    assert out == ["IntakeImageAgent"] + CINE + CAPS


def test_hallucinated_intake_is_dropped_when_nothing_attached():
    # live 2026-09-03 "rate probe" shape: intake planned, nothing uploaded.
    out = _repaired("IntakeVideoAgent", *CINE, "CompositorAgent", uploads=[])
    assert out == CINE + CAPS


def test_intake_of_other_kind_is_dropped_and_right_kind_added():
    out = _repaired("IntakeVideoAgent", *CINE, "CompositorAgent", uploads=IMG)
    assert out == ["IntakeImageAgent"] + CINE + CAPS


def test_non_media_uploads_are_ignored():
    pdf = [{"filename": "brief.pdf", "mime": "application/pdf"}]
    assert _plan_invariant_violations(_plan(*CINE, *CAPS), pdf) == []


def test_violation_messages_name_each_rule():
    v = _plan_invariant_violations(
        _plan("IntakeVideoAgent", *CINE, "VoiceoverAgent"), IMG
    )
    joined = " | ".join(v)
    assert "has no CompositorAgent" in joined
    assert "VoiceoverAgent without AudioMixAgent" in joined
    assert "image upload attached but IntakeImageAgent not planned" in joined
    assert "IntakeVideoAgent planned but no video upload attached" in joined


def test_all_rules_repair_together():
    out = _repaired("IntakeVideoAgent", *CINE, "VoiceoverAgent", uploads=IMG)
    assert out == ["IntakeImageAgent"] + CINE + ["VoiceoverAgent", "AudioMixAgent", "TranscriptionAgent", "CompositorAgent"]
    # the repaired plan is sound
    assert _plan_invariant_violations(_plan(*out), IMG) == []


# --- rule 5: a creative head implies its render tail -------------------------
# Grounded, not a preference: across the 1475-sample v5 SFT set and all 458 v5
# eval ground-truth chains, ZERO plans terminate at a story brain, ZERO carry a
# cine brain without ClipAgent, and ZERO carry NarrationAgent without
# Illustration+Narrator. A brain's artifact is a planning document.

def test_lone_story_brain_gets_the_whole_render_tail():
    # The live 2026-09-09 booth failure: a bare noun routed to one agent, and the
    # visitor walked away with a JSON file. 11 submissions did exactly this.
    assert _repaired("NarrativeAgent", uploads=[]) == CINE + CAPS


def test_lone_narration_head_gets_the_illustrated_tail():
    assert _repaired("NarrationAgent", uploads=[]) == [
        "NarrationAgent", "IllustrationAgent", "NarratorAgent", *CAPS,
    ]


def test_image_brief_then_brain_is_completed_not_restarted():
    # '根据这个教堂为背景生成一个故事' + one photo, live on 2026-09-09.
    assert _repaired("IntakeImageAgent", "BriefEnricherAgent", "NarrativeAgent", uploads=IMG) == [
        "IntakeImageAgent", "BriefEnricherAgent",
    ] + CINE + CAPS


def test_partial_tail_is_completed_in_canonical_order():
    assert _repaired("NarrativeAgent", "KeyframeSheetAgent", "CompositorAgent", uploads=[]) == \
        CINE + CAPS


def test_out_of_order_tail_is_moved_not_duplicated():
    out = _repaired("NarrativeAgent", "ClipAgent", "KeyframeSheetAgent", uploads=[])
    assert out == CINE + CAPS
    assert len(out) == len(set(out))


def test_rule5_does_not_fire_on_upload_edit_chains():
    # No creative head -> nothing to complete. This is the case a booth-side
    # "Make a short film:" prefix broke by dragging it into the cine chain.
    for ids in (
        ["IntakeVideoAgent", "TranscriptionAgent", "TranslationAgent", "CompositorAgent"],
        ["IntakeVideoAgent", "VideoAnalysisAgent", "HighlightAgent"],
        ["IntakeAudioAgent", "TranscriptionAgent", "NarrationAgent",
         "IllustrationAgent", "NarratorAgent", "TranscriptionAgent", "CompositorAgent"],
    ):
        assert _plan_invariant_violations(_plan(*ids), VID if "IntakeVideoAgent" in ids
                                          else [{"filename": "r.m4a", "mime": "audio/mp4"}]) == []


def test_rule5_respects_the_classic_chain_catalog():
    classic = ["StoryAgent", "ScreenplayAgent", "KeyFrameAgent", "VideoAgent", "TranscriptionAgent", "CompositorAgent"]
    plan = _plan("StoryAgent")
    v = _plan_invariant_violations(plan, [], classic)
    assert v and "ScreenplayAgent" in v[0]
    assert _ids(_repair_plan_invariants(plan, classic, v, [])) == classic


def test_rule5_message_names_the_missing_tail():
    v = _plan_invariant_violations(_plan("TravelogueAgent"), [], ALLOWED)
    assert len(v) == 1
    assert "TravelogueAgent without its render tail" in v[0]
    assert "KeyframeSheetAgent, ShotPromptAgent, ClipAgent" in v[0]


def test_repair_is_noop_when_agent_missing_from_catalog(caplog):
    allowed = [a for a in ALLOWED if a != "CompositorAgent"]
    plan = _plan(*CINE)
    v = _plan_invariant_violations(plan, [], allowed)
    out = _repair_plan_invariants(plan, allowed, v, [])
    # Each rule repairs only what the catalog actually offers: CompositorAgent
    # was removed so it is logged and skipped, while TranscriptionAgent is still
    # registered and rule 7 still inserts it.
    assert _ids(out) == CINE + ["TranscriptionAgent"]


# --- rule 6: a plan must do something with what was uploaded -----------------
# Grounded: zero chains in the 1475-sample v5 SFT set and zero in all 458 v5 eval
# ground-truth chains consist solely of ingest steps. Gemini answers this way when
# a visitor attaches a file and types something that is not a task — 17 of 246
# held-out booth samples, every one of them an upload case.

AUD = [{"filename": "voice.m4a", "mime": "audio/mp4"}]
CINE_TAIL = ["KeyframeSheetAgent", "ShotPromptAgent", "ClipAgent", "TranscriptionAgent", "CompositorAgent"]


def test_bare_photo_upload_gets_the_image_brief_shape():
    # live held-out case: a photo plus '好看吗' planned IntakeImageAgent alone.
    assert _repaired("IntakeImageAgent", uploads=IMG) == [
        "IntakeImageAgent", "BriefEnricherAgent", "NarrativeAgent",
    ] + CINE_TAIL


def test_photo_already_enriched_still_gets_a_head():
    assert _repaired("IntakeImageAgent", "BriefEnricherAgent", uploads=IMG) == [
        "IntakeImageAgent", "BriefEnricherAgent", "NarrativeAgent",
    ] + CINE_TAIL


def test_transcribed_audio_gets_the_audiobook_shape():
    assert _repaired("IntakeAudioAgent", "TranscriptionAgent", uploads=AUD) == [
        "IntakeAudioAgent", "TranscriptionAgent", "NarrationAgent",
        "IllustrationAgent", "NarratorAgent", "CompositorAgent",
    ]


def test_bare_video_upload_gets_the_highlight_shape():
    assert _repaired("IntakeVideoAgent", uploads=VID) == [
        "IntakeVideoAgent", "VideoAnalysisAgent", "HighlightAgent",
    ]


def test_audio_outranks_image_when_both_are_attached():
    # the corpus pairs a photo WITH a recording as an illustrated audiobook.
    out = _repaired("IntakeImageAgent", "IntakeAudioAgent", uploads=IMG + AUD)
    assert out == [
        "IntakeImageAgent", "IntakeAudioAgent", "TranscriptionAgent",
        "NarrationAgent", "IllustrationAgent", "NarratorAgent", "CompositorAgent",
    ]


@pytest.mark.parametrize("ids,uploads", [
    # VideoAnalysisAgent is a corpus-valid terminal — analysis IS the deliverable.
    (["IntakeVideoAgent", "VideoAnalysisAgent"], VID),
    (["IntakeVideoAgent", "TranscriptionAgent", "CompositorAgent"], VID),
    (["IntakeVideoAgent", "VideoExtendAgent", "TranscriptionAgent", "CompositorAgent"], VID),
])
def test_rule6_does_not_fire_when_something_is_produced(ids, uploads):
    assert _plan_invariant_violations(_plan(*ids), uploads, ALLOWED) == []


def test_rule6_is_skipped_on_replan_tails():
    # a replan tail is legitimately a fragment; uploads unknown -> rule 6 off.
    assert _plan_invariant_violations(_plan("TranscriptionAgent"), None, ALLOWED) == []


def test_rule6_message_names_the_ingest_only_steps():
    v = _plan_invariant_violations(_plan("IntakeImageAgent"), IMG, ALLOWED)
    assert any("every step only ingests material" in x for x in v)


def test_rule6_repaired_plan_is_sound():
    out = _repaired("IntakeImageAgent", uploads=IMG)
    assert _plan_invariant_violations(_plan(*out), IMG, ALLOWED) == []


# --- Rule 7: every delivered film carries burned-in subtitles ---------------
# The booth floor is loud enough that the spoken track is inaudible, so a film
# with no captions delivers only its picture. CompositorAgent could always burn
# them (compositor_service is "FFmpeg-based video+audio mux with subtitle
# burn-in" and declares a subtitle_tracks input label); nothing upstream ever
# produced the cues, so every film shipped without any.

def test_a_film_without_a_transcript_is_a_violation():
    v = _plan_invariant_violations(_plan(*CINE, "CompositorAgent"), [])
    assert any("TranscriptionAgent" in x for x in v)


def test_the_caption_step_lands_immediately_before_the_compositor():
    """Order is the point: the transcript must describe the finished cut, and
    CompositorAgent must still be last (rule 2)."""
    out = _repaired(*CINE, "CompositorAgent", uploads=[])
    assert out == CINE + CAPS
    assert out[-1] == "CompositorAgent"
    assert out[-2] == "TranscriptionAgent"


def test_an_existing_transcript_is_not_duplicated():
    """A plan that already transcribes (an uploaded video being subtitled) must
    not get a second pass bolted on."""
    ids = ["IntakeVideoAgent", "TranscriptionAgent", "TranslationAgent", "CompositorAgent"]
    assert _plan_invariant_violations(_plan(*ids), VID) == []


@pytest.mark.parametrize("ids", [
    ["IntakeVideoAgent", "UpscaleAgent"],                        # raw upscale IS the deliverable
    ["IntakeVideoAgent", "VideoAnalysisAgent", "HighlightAgent"], # analysis IS the deliverable
])
def test_plans_that_deliver_no_film_are_left_alone(ids):
    """Rule 7 keys off a film being delivered, not off video being touched —
    otherwise it would bolt a caption pass onto deliverables that have no
    spoken track to caption."""
    assert not any("TranscriptionAgent" in x
                   for x in _plan_invariant_violations(_plan(*ids), VID))


def test_the_illustrated_chain_is_captioned_too():
    """Its voice is TTS from NarratorAgent, which the loud room swallows just
    the same."""
    out = _repaired("NarrationAgent", uploads=[])
    assert out[-2:] == CAPS
