"""Agents — descriptor-driven pipeline agent framework for FrameWorkers.

The ``AGENT_REGISTRY`` dict holds ``SubAgentDescriptor`` instances for all
pipeline agents. ``get_agent_registry()`` exposes descriptor metadata and
lookup for runtime orchestration.
"""

import os

from .agent_registry import AgentRegistry, get_agent_registry

# -- Async / LLM layer (pipeline agents) ---------------------------------
from .base_agent import BaseAgent as LLMBaseAgent
from .base_agent import MaterializeContext
from .base_agent import ExecutionResult as LLMExecutionResult
from .base_evaluator import BaseEvaluator as LLMBaseEvaluator
from .base_evaluator import check_uri
from inference.clients import LLMClient
from .descriptor import SubAgentDescriptor, BaseMaterializer, MediaAsset
from .common_schema import ImageAsset, QualityScore

# -- Agent classes (convenience re-exports) --------------------------------
from .story.agent import StoryAgent
from .comedy_story.agent import ComedyStoryAgent
from .screenplay.agent import ScreenplayAgent
from .keyframe.agent import KeyFrameAgent
from .video.agent import VideoAgent
from .brief_enricher.agent import BriefEnricherAgent
from .intake.intake_image.agent import IntakeImageAgent
from .intake.intake_video.agent import IntakeVideoAgent
from .intake.intake_audio.agent import IntakeAudioAgent
from .transcription.agent import TranscriptionAgent
from .translation.agent import TranslationAgent
from .compositor.agent import CompositorAgent
from .video_extend.agent import VideoExtendAgent
from .video_analysis.agent import VideoAnalysisAgent
from .highlight.agent import HighlightAgent
from .music.agent import MusicAgent
from .audio_mix.agent import AudioMixAgent
from .illustrated_story.agent import IllustratedStoryAgent
from .illustration.agent import IllustrationAgent
from .tts.agent import SlideshowNarratorAgent
from .upscale.agent import UpscaleAgent
from .voiceover.agent import VoiceoverAgent

# -- Evaluator classes -----------------------------------------------------
from .story.evaluator import StoryEvaluator
from .screenplay.evaluator import ScreenplayEvaluator
from .keyframe.evaluator import KeyframeEvaluator
from .video.evaluator import VideoEvaluator
from .brief_enricher.evaluator import BriefEnricherEvaluator
from .transcription.evaluator import TranscriptionEvaluator
from .translation.evaluator import TranslationEvaluator
from .compositor.evaluator import CompositorEvaluator
from .video_extend.evaluator import VideoExtendEvaluator
from .video_analysis.evaluator import VideoAnalysisEvaluator
from .highlight.evaluator import HighlightEvaluator
from .music.evaluator import MusicEvaluator
from .audio_mix.evaluator import AudioMixEvaluator
from .illustrated_story.evaluator import IllustratedStoryEvaluator
from .illustration.evaluator import IllustrationEvaluator
from .tts.evaluator import SlideshowNarratorEvaluator
from .upscale.evaluator import UpscaleEvaluator
from .voiceover.evaluator import VoiceoverEvaluator

# -- Descriptors -----------------------------------------------------------
from .story.descriptor import DESCRIPTOR as _story_desc
from .comedy_story.descriptor import DESCRIPTOR as _comedy_story_desc
from .screenplay.descriptor import DESCRIPTOR as _screenplay_desc
from .keyframe.descriptor import DESCRIPTOR as _keyframe_desc
from .video.descriptor import DESCRIPTOR as _video_desc
from .brief_enricher.descriptor import DESCRIPTOR as _brief_enricher_desc
from .intake.intake_image.descriptor import DESCRIPTOR as _intake_image_desc
from .intake.intake_video.descriptor import DESCRIPTOR as _intake_video_desc
from .intake.intake_audio.descriptor import DESCRIPTOR as _intake_audio_desc
from .transcription.descriptor import DESCRIPTOR as _transcription_desc
from .translation.descriptor import DESCRIPTOR as _translation_desc
from .compositor.descriptor import DESCRIPTOR as _compositor_desc
# StyleTransferAgent descriptor NOT imported — un-registered (feature dropped +
# fal backend dead). See the _BASE_DESCRIPTORS note. Code removed from this
# distribution.
from .video_extend.descriptor import DESCRIPTOR as _video_extend_desc
from .video_analysis.descriptor import DESCRIPTOR as _video_analysis_desc
from .highlight.descriptor import DESCRIPTOR as _highlight_desc
# MusicAgent descriptor import removed with its un-registration (user parked
# music 2026-07-20: fal backend dead; Lyria service is built+wired but the
# only available Google key is prepay with zero credits and the CF-gateway
# worker belongs to a third party — top up / new key to revive). Code kept in
# agents/music/ + inference GeminiLyriaMusicService stays. See _BASE_DESCRIPTORS.
# AmbienceAgent descriptor import removed with its un-registration (Seedance
# native audio covers ambience on the cine chain — a separate ambience track
# would DOUBLE it; the illustrated chain's light-foley want is real but the
# only backend was fal, which is dead). See the _BASE_DESCRIPTORS note.
# Code removed from this distribution.
from .audio_mix.descriptor import DESCRIPTOR as _audio_mix_desc
from .illustrated_story.descriptor import DESCRIPTOR as _illustrated_story_desc
from .illustration.descriptor import DESCRIPTOR as _illustration_desc
from .tts.descriptor import DESCRIPTOR as _tts_desc
from .upscale.descriptor import DESCRIPTOR as _upscale_desc
from .voiceover.descriptor import DESCRIPTOR as _voiceover_desc

# -- New cinematic chain (M3): 7 story brains + sheet/shot-prompt/clip -------
# 7 mutually-exclusive genre BRAIN entry points (the Director picks exactly one
# per task) feeding ONE shared downstream KeyframeSheetAgent → ShotPromptAgent →
# ClipAgent. Catalog visibility vs the classic story chain is gated by
# FW_CINE_CHAIN in director_agent/router.py (the two chains never co-appear).
from .film_story.descriptor import DESCRIPTOR as _film_story_desc
from .travelogue.descriptor import DESCRIPTOR as _travelogue_desc
from .explainer.descriptor import DESCRIPTOR as _explainer_desc
from .news_broadcast.descriptor import DESCRIPTOR as _news_broadcast_desc
from .advertisement.descriptor import DESCRIPTOR as _advertisement_desc
from .adaptation.descriptor import DESCRIPTOR as _adaptation_desc
# ComedyAgent is intentionally NOT imported / registered — see the
# _BASE_DESCRIPTORS note below. Code removed from this distribution.
from .keyframe_sheet.descriptor import DESCRIPTOR as _keyframe_sheet_desc
from .shot_prompt.descriptor import DESCRIPTOR as _shot_prompt_desc
from .clip.descriptor import DESCRIPTOR as _clip_desc

# StorybookAgent UN-REGISTERED: it was a SECOND illustrated-storytelling head
# (page-atomic children's picture book) alongside IllustratedStoryAgent. The
# children's / bedtime register is NOT a structural difference — it is a content
# dimension the single IllustratedStoryAgent now infers from the brief (like the
# visual medium is inferred from style_anchor). Two near-identical heads only
# muddied LLM routing, so Storybook is retired and IllustratedStoryAgent absorbed
# the simple page-atomic register. Code removed from this distribution.

# ---------------------------------------------------------------------------
# AGENT_REGISTRY — SubAgentDescriptor-based registry for pipeline agents
# ---------------------------------------------------------------------------

# Classic story chain (StoryAgent → ScreenplayAgent → KeyFrameAgent → VideoAgent)
# is SUPERSEDED by the cinematic chain (genre brains → KeyframeSheetAgent →
# ShotPromptAgent → ClipAgent), whose sub_agents-migrated agents cover the same
# ground. To avoid capability overlap / accidental execution it is RETIRED from
# the default registry — but the code is kept and registration is env-reversible:
# these 4 register ONLY under FW_CINE_CHAIN=classic. Under the default
# FW_CINE_CHAIN=new they are absent from AGENT_REGISTRY entirely, so both the
# planner catalog AND /api/assistant/execute ignore them. This mirrors the same
# FW_CINE_CHAIN gate the router uses for catalog visibility (director_agent/router.py).
_CLASSIC_CHAIN_DESCRIPTORS = [
    _story_desc,
    _screenplay_desc,
    _keyframe_desc,
    _video_desc,
]

_BASE_DESCRIPTORS = [
    _brief_enricher_desc,
    _intake_image_desc,
    _intake_video_desc,
    _intake_audio_desc,
    _transcription_desc,
    _translation_desc,
    _compositor_desc,
    # StyleTransferAgent UN-REGISTERED: the video style-transfer feature is not
    # wanted (topics + agents both dropped it) AND its only backend was fal,
    # which is dead. Leaving it registered = a broken agent the planner could
    # route to that FAILs at execution. Code removed from this distribution.
    _video_extend_desc,
    _video_analysis_desc,
    _highlight_desc,
    # MusicAgent UN-REGISTERED (2026-07-20, user decision "暂不考虑音乐"): its
    # fal backend is balance-dead and the Lyria replacement lacks a funded key,
    # so registered = routable-always-FAIL (it halted the topic-47 storybook
    # run). Re-add the import + this entry once LYRIA_KEY has credits.
    # AmbienceAgent UN-REGISTERED: on the cine chain Seedance's generate_audio
    # already bakes ambient+foley into every clip (a separate ambience track
    # would double-layer it), and its only real backend (fal stable-audio) is
    # dead — leaving it registered = a routable agent that always FAILs at
    # execution (same trap as the retired StyleTransferAgent). The illustrated
    # chain's "light night-wind/crickets foley" briefs are a real want — revisit
    # when an ambience backend exists (Lyria atmospheric mode / self-hosted
    # AudioGen). Code removed from this distribution.
    _audio_mix_desc,
    _illustrated_story_desc,
    _illustration_desc,
    _tts_desc,
    _upscale_desc,
    # -- New cinematic chain (M3) --
    _film_story_desc,
    _travelogue_desc,
    _explainer_desc,
    _news_broadcast_desc,
    _advertisement_desc,
    _adaptation_desc,
    # ComedyAgent UN-REGISTERED: it is one of the cine story brains, which all
    # emit the SAME StoryBrainOutput / share the SAME KeyframeSheet→ShotPrompt→
    # Clip downstream and differ ONLY in system_prompt. "Comedy" is just a tonal
    # flavor the general FilmStoryAgent already covers, it was never executed
    # (routing-only), so it is retired from the registry. Code removed from
    # this distribution.
    _keyframe_sheet_desc,
    _shot_prompt_desc,
    _clip_desc,
    # StorybookAgent UN-REGISTERED (see note above _storybook_desc removal):
    # IllustratedStoryAgent now covers the children's page-atomic register too.
    # -- Cine post-render narrator voice-over (narration-driven genres) --
    _voiceover_desc,
]

_active_descriptors = list(_BASE_DESCRIPTORS)
if os.getenv("FW_CINE_CHAIN", "new").strip().lower() == "classic":
    _active_descriptors += _CLASSIC_CHAIN_DESCRIPTORS

AGENT_REGISTRY: dict[str, SubAgentDescriptor] = {
    d.agent_id: d for d in _active_descriptors
}

__all__ = [
    "AgentRegistry",
    "get_agent_registry",
    # Async / LLM layer
    "LLMBaseAgent",
    "LLMExecutionResult",
    "MaterializeContext",
    "LLMBaseEvaluator",
    "check_uri",
    "LLMClient",
    "SubAgentDescriptor",
    "BaseMaterializer",
    "MediaAsset",
    # Common schema
    "ImageAsset",
    "QualityScore",
    # Registry
    "AGENT_REGISTRY",
    # Agent classes
    "StoryAgent",
    "ComedyStoryAgent",
    "ScreenplayAgent",
    "KeyFrameAgent",
    "VideoAgent",
    # Evaluator classes
    "StoryEvaluator",
    "ScreenplayEvaluator",
    "KeyframeEvaluator",
    "VideoEvaluator",
    "BriefEnricherAgent",
    "BriefEnricherEvaluator",
    # Intake agents
    "IntakeImageAgent",
    "IntakeVideoAgent",
    "IntakeAudioAgent",
    # New capability agents
    "TranscriptionAgent",
    "TranscriptionEvaluator",
    "TranslationAgent",
    "TranslationEvaluator",
    "CompositorAgent",
    "CompositorEvaluator",
    "VideoExtendAgent",
    "VideoExtendEvaluator",
    "VideoAnalysisAgent",
    "VideoAnalysisEvaluator",
    "HighlightAgent",
    "HighlightEvaluator",
    "MusicAgent",
    "MusicEvaluator",
    "AudioMixAgent",
    "AudioMixEvaluator",
    "IllustratedStoryAgent",
    "IllustratedStoryEvaluator",
    "IllustrationAgent",
    "IllustrationEvaluator",
    "SlideshowNarratorAgent",
    "SlideshowNarratorEvaluator",
    "UpscaleAgent",
    "UpscaleEvaluator",
    "VoiceoverAgent",
    "VoiceoverEvaluator",
]
