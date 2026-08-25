"""Generation modules - image/video/audio service classes.

In addition to the raw service classes this module exposes three
``select_*_service`` helpers that are the single decision point for
which media backend a sub-agent should use at runtime.

Default behaviour is **mocks-on**: ``select_*_service`` returns a
``Mock*Service`` so end-to-end pipelines can run without burning media-gen
credits. Set ``FW_USE_REAL_MEDIA_GEN`` to a truthy value (``1``,
``true``, ``yes``, ``on``) to opt into real providers. For video,
``FW_VIDEO_BACKEND`` then picks between ``ark`` (default — ByteDance Seedance
via Volcano), ``wavespeed`` and ``hunyuan`` (self-hosted HunyuanVideo-I2V FastAPI
server, requires ``HUNYUAN_VIDEO_ENDPOINT_URL``). (fal was removed.)

This file is the **only** place that knows about the
``FW_USE_REAL_MEDIA_GEN`` and ``FW_VIDEO_BACKEND`` environment variables.
Sub-agent descriptors call ``select_*_service`` from their
``service_factories`` lambdas; the assistant layer never inspects the
choice and never holds an override map.
"""

import os

from .image_generators.service import (
    GeminiImageService,
    ImageService,
    MockImageService,
    OpenAIImageService,
)
from .video_generators.service import (
    ArkVideoService,
    HunyuanVideoService,
    MockVideoService,
    VeoVideoService,
    VideoService,
    WavespeedVideoService,
)
from .audio_generators.gemini_tts import GeminiTTSService
from .audio_generators.service import AudioService, FalAudioService, MockAudioService
from .upscale_generators.service import (
    MockUpscaleService,
    SeedVRSelfHostUpscaleService,
    UpscaleService,
)
from .compositor_service import CompositorService, MockCompositorService
from .transcription_service import (
    GeminiTranscriptionService,
    MockTranscriptionService,
    OpenAITranscriptionService,
)
from .video_edit_service import VideoEditService, MockVideoEditService, FalVideoEditService


def _env_truthy(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def select_image_service() -> ImageService:
    """Pick the image service backend.

    Default: ``MockImageService`` (placeholder PNG, no API spend). With
    ``FW_USE_REAL_MEDIA_GEN=1``, ``FW_IMAGE_BACKEND`` chooses ``gemini``
    (**default** — ``GeminiImageService``, ``INFERENCE_IMAGE_MODEL`` =
    gemini-3-pro-image-preview @ ``FW_GEMINI_IMAGE_RESOLUTION`` (2K), via the
    CF AI Gateway) or ``openai`` / ``gpt_image`` (``OpenAIImageService``,
    gpt-image-2 direct — **billing-dead as of 2026-07-21**, kept only as an
    escape hatch should OpenAI billing be restored).

    History: gpt-image-2 was the default on the strength of the saiweng
    ink-wash A/B (thicker 写意 style + stronger cross-panel identity-lock).
    The 2026-07-21 flip to Gemini 2K is BILLING-FORCED (user decision), not a
    quality re-evaluation — if OpenAI revives, re-run the A/B before flipping
    back. (fal / ``FalImageService`` was REMOVED — exhausted balance.)
    """
    if not _env_truthy("FW_USE_REAL_MEDIA_GEN"):
        return MockImageService()
    backend = os.getenv("FW_IMAGE_BACKEND", "gemini").strip().lower()
    if backend in ("openai", "gpt_image"):
        return OpenAIImageService()
    return GeminiImageService()


def select_illustration_image_service() -> ImageService:
    """Image backend for the NON-storyboard-sheet renderers — IllustrationAgent
    (slideshow) + the single-keyframe agents (keyframe / univa_keyframe).

    Defaults to **nano-banana-2-pro = Gemini 3 Pro Image**
    (``gemini-3-pro-image-preview``): gpt-image-2 (OpenAI) is billing-dead, and
    the Pro image model out-quality the flash one for final renders. Model
    overridable via ``FW_ILLUSTRATION_IMAGE_MODEL``. Set ``FW_IMAGE_BACKEND=openai``
    to force gpt-image-2 back once OpenAI billing is restored.

    KeyframeSheetAgent deliberately does NOT use this — it keeps
    ``select_image_service`` (its own gpt-image-2 preference for multi-panel
    sheets, per the saiweng A/B), so the two are decoupled.
    """
    if not _env_truthy("FW_USE_REAL_MEDIA_GEN"):
        return MockImageService()
    if os.getenv("FW_IMAGE_BACKEND", "").strip().lower() in ("openai", "gpt_image"):
        return OpenAIImageService()
    return GeminiImageService(
        model=os.getenv("FW_ILLUSTRATION_IMAGE_MODEL", "gemini-3-pro-image-preview")
    )


def select_repair_image_service() -> ImageService:
    """Image service for the keyframe_sheet AUDIT's single-panel i2i repair.

    Follows ``select_image_service`` — the repair panel MUST render on the
    SAME backend as the sheet it patches, or the repaired panel style-drifts
    against its neighbors (the reason this used to be pinned to gpt-image-2
    back when gpt-image-2 was the main default; pinning it to a now
    billing-dead backend would instead make every repair fail). Mock when
    real media is off, so audit tests / dry-runs never need an API key.
    """
    return select_image_service()


def select_video_service(*, default: str = "ark") -> VideoService:
    """Pick the video service backend.

    Default: ``MockVideoService``. With ``FW_USE_REAL_MEDIA_GEN=1``,
    ``FW_VIDEO_BACKEND`` chooses ``ark`` (default — ByteDance Seedance 2.0 via the
    official Volcano ARK endpoint; native foley + 480p + ``[Image N]``→``@图片N``),
    ``veo`` (Google Veo 3.1 fast single-keyframe i2v via the gemini worker — the
    paper-baseline comparison backend), ``wavespeed`` (``ws``) or ``hunyuan``
    (``hy``). Both the cinematic ClipAgent and the classic VideoAgent default to ARK.

    (fal / Kling ``FalVideoService`` was REMOVED — no longer used.)
    """
    if not _env_truthy("FW_USE_REAL_MEDIA_GEN"):
        return MockVideoService()
    backend = os.getenv("FW_VIDEO_BACKEND", default).strip().lower()
    if backend in ("veo",):
        return VeoVideoService()
    if backend in ("wavespeed", "wave_speed", "ws"):
        return WavespeedVideoService()
    if backend in ("hunyuan", "hy"):
        return HunyuanVideoService()
    return ArkVideoService()


def select_audio_service() -> AudioService:
    """Pick the music generation backend (AmbienceAgent retired 2026-07-20 —
    Seedance native audio covers ambience on the cine chain; MusicAgent and
    AudioMixAgent's unused DI are the remaining consumers).

    Preference with ``FW_USE_REAL_MEDIA_GEN=1``:
      1. ``LYRIA_KEY`` set → ``GeminiLyriaMusicService`` — Google Lyria RealTime
         over the Live API, DIRECT with a real Google key (the CF-gateway
         GEMINI_API_KEY token cannot authenticate WebSockets — probed).
      2. else → ``FalAudioService`` (stable-audio; needs FAL_API_KEY + balance —
         account exhausted as of 2026-07, kept as the legacy fallback).
    Else ``MockAudioService``. (Narrator TTS is a SEPARATE path —
    ``select_tts_service`` → Gemini — and never used fal.)
    """
    if _env_truthy("FW_USE_REAL_MEDIA_GEN"):
        if os.getenv("LYRIA_KEY", "").strip():
            from .audio_generators.gemini_lyria import GeminiLyriaMusicService
            return GeminiLyriaMusicService()
        return FalAudioService()
    return MockAudioService()


def select_tts_service():
    """Pick the TTS (narrator VOICE) backend — SEPARATE from select_audio_service.
    ``FW_USE_REAL_MEDIA_GEN=1`` → ``GeminiTTSService`` (natural Mandarin via
    ``GEMINI_API_KEY``). (fal removed.)
    """
    if not _env_truthy("FW_USE_REAL_MEDIA_GEN"):
        return MockAudioService()
    return GeminiTTSService()


def select_upscale_service() -> UpscaleService:
    """Pick the video super-resolution (upscale) backend.

    Default: ``MockUpscaleService``. ``FW_USE_REAL_MEDIA_GEN=1`` →
    ``SeedVRSelfHostUpscaleService`` (self-hosted SeedVR2 FastAPI server, requires
    ``SEEDVR_ENDPOINT_URL``). (fal seedvr/topaz upscale options were REMOVED.)
    """
    if not _env_truthy("FW_USE_REAL_MEDIA_GEN"):
        return MockUpscaleService()
    return SeedVRSelfHostUpscaleService()


def select_compositor_service() -> CompositorService:
    if _env_truthy("FW_USE_REAL_MEDIA_GEN"):
        return CompositorService()
    return MockCompositorService()


def select_transcription_service():
    """Pick the speech-to-text backend.

    Default: ``MockTranscriptionService``. ``FW_USE_REAL_MEDIA_GEN=1`` →
    ``GeminiTranscriptionService`` (SEGMENT-level timestamps via Gemini audio;
    the working real default — OpenAI Whisper is out of quota and fal was
    removed; uses the same GEMINI_API_KEY the rest of the stack uses).
    ``FW_STT_BACKEND=openai`` → ``OpenAITranscriptionService`` (WORD-level
    timestamps — most precise, needs OPENAI_API_KEY + billing).
    """
    if not _env_truthy("FW_USE_REAL_MEDIA_GEN"):
        return MockTranscriptionService()
    if (os.getenv("FW_STT_BACKEND", "gemini") or "gemini").strip().lower() == "openai":
        return OpenAITranscriptionService()
    return GeminiTranscriptionService()


def select_video_edit_service() -> VideoEditService:
    """Video style-transfer backend (StyleTransferAgent).

    fal is KEPT here for the same reason as ``select_audio_service``: there is no
    Gemini/OpenAI video style-transfer API (Veo/ARK are t2v/i2v generators, not
    v2v re-stylers), fal is the only backend, and it IS used by the registered
    StyleTransferAgent. ``FW_USE_REAL_MEDIA_GEN=1`` → ``FalVideoEditService``;
    else ``MockVideoEditService``. (VideoExtendAgent uses select_video_service,
    NOT this; the inpaint operation was removed with the retired InpaintAgent.)
    """
    if _env_truthy("FW_USE_REAL_MEDIA_GEN"):
        return FalVideoEditService()
    return MockVideoEditService()


__all__ = [
    "GeminiImageService",
    "ImageService",
    "MockImageService",
    "OpenAIImageService",
    "ArkVideoService",
    "HunyuanVideoService",
    "WavespeedVideoService",
    "VideoService",
    "MockVideoService",
    "FalAudioService",
    "GeminiTTSService",
    "AudioService",
    "MockAudioService",
    "UpscaleService",
    "MockUpscaleService",
    "SeedVRSelfHostUpscaleService",
    "select_image_service",
    "select_illustration_image_service",
    "select_repair_image_service",
    "select_video_service",
    "select_audio_service",
    "select_tts_service",
    "select_upscale_service",
    "CompositorService",
    "MockCompositorService",
    "select_compositor_service",
    "GeminiTranscriptionService",
    "MockTranscriptionService",
    "OpenAITranscriptionService",
    "select_transcription_service",
    "VideoEditService",
    "MockVideoEditService",
    "FalVideoEditService",
    "select_video_edit_service",
]
