# Supported Models

This file documents the model ids FrameWorkers actually calls at runtime.
Provider resolution consults ``inference_runtime.yaml``'s ``model_provider``
block first; the built-in table in ``inference/config/model_config.py`` is
the fallback when the runtime routing file doesn't cover a model.

Project-wide model policy lives in the root ``CLAUDE.md`` (short version:
**Gemini for LLM, images, TTS and STT; ARK/Seedance for video**; flux is
explicitly banned; fal is retired everywhere except the MusicAgent fallback,
and MusicAgent is not registered).

## LLM (Gemini default + GPT-5 opt-in)

| Model ID | Used by | Notes |
|----------|---------|-------|
| `gemini-3.8-flash` | All sub-agents + Director | Set via ``INFERENCE_DEFAULT_MODEL``; the code falls back to `gemini-flash-latest` when it is unset. Routed through Cloudflare AI Gateway's native-Gemini Worker (`google_genai` client_type using the `google.genai` SDK). |
| `gpt-5` / `gpt-5-mini` | Opt-in per caller | GPT-5 chat completion uses `max_completion_tokens` + `reasoning_effort`; handled by `_build_openai_chat_kwargs`. |
| `gpt-4o` / `gpt-4o-mini` | Reserved | Listed in the built-in provider table for drop-in use. |

The four transport paths inside `LLMClient`:

- **`openai_sdk`** (default for OpenAI) —
  talks to `AsyncOpenAI.chat.completions.create`.
- **`gpt5_sdk`** — same transport as `openai_sdk` but flips on `reasoning_effort`
  and the `max_completion_tokens` param name.
- **`google_genai`** (default for Gemini via CF AI Gateway native-Gemini
  Worker) — talks to `google.genai.Client.aio.models.generate_content` with
  a custom `http_options.base_url`.
- **`litellm`** — fallback when the resolved provider doesn't match any
  of the above.

## Media generation (via `inference/generation`)

| Kind | Default mock | Real backend (FW_USE_REAL_MEDIA_GEN=1) | Model / backend env |
|------|--------------|----------------------------------------|---------------------|
| Image | `MockImageService` | `GeminiImageService` (**default**) / `OpenAIImageService` (gpt-image-2, opt-in — thicker ink-wash, stronger identity-lock per the saiweng A/B, but its billing is dead) | `INFERENCE_IMAGE_MODEL` (e.g. `gemini-3-pro-image-preview`) + `FW_GEMINI_IMAGE_RESOLUTION` / `OPENAI_IMAGE_MODEL`; pick via `FW_IMAGE_BACKEND=gemini\|openai` |
| Video | `MockVideoService` | `ArkVideoService` (Seedance, **default**) / `VeoVideoService` (Veo 3.1 fast, <=8s, the published-baseline backend) / `WavespeedVideoService` / `HunyuanVideoService` (~5s cap) | `ARK_VIDEO_MODEL` (e.g. `doubao-seedance-2-5-260628`); pick via `FW_VIDEO_BACKEND=ark\|veo\|wavespeed\|hunyuan` |
| TTS (narrator) | `MockAudioService` | `GeminiTTSService` | Gemini via `GEMINI_API_KEY` |
| STT | `MockTranscriptionService` | `GeminiTranscriptionService` (**default**, segment-level timestamps) / `OpenAITranscriptionService` (word-level, needs OpenAI billing) | `FW_GEMINI_STT_MODEL` / `OPENAI_WHISPER_MODEL`; pick via `FW_STT_BACKEND=gemini\|openai` |
| Music | `MockAudioService` (silent WAV) | `GeminiLyriaMusicService` when `LYRIA_KEY` is set, else `FalAudioService` (fal balance exhausted). **MusicAgent is not registered**, so neither runs unless you re-register it. | `LYRIA_KEY` / `LYRIA_MODEL`, `FAL_MUSIC_MODEL` |
| Compositor | `MockCompositorService` | `CompositorService` (ffmpeg-local) | — |
| Upscale | `MockUpscaleService` | `SeedVRSelfHostUpscaleService` | `SEEDVR_ENDPOINT_URL` |

Real backends are selected per call by `select_*_service()` in
`inference/generation/__init__.py`. Default is mock; set
`FW_USE_REAL_MEDIA_GEN=1` to opt into real providers. **fal is retired**:
image went to Gemini, video to ARK, TTS and STT to Gemini, upscale to a
self-hosted SeedVR. The only surviving fal caller is the MusicAgent fallback,
which cannot run anyway because MusicAgent is not registered. There is no
ambience path at all — AmbienceAgent was retired because Seedance bakes
ambient sound into every clip — and no style-transfer path, because
StyleTransferAgent and its service were deleted.

The Kling-style I2V prompt composition that lived on the removed
`FalVideoService` is now the module-level `_compose_video_prompt` in
`video_generators/service.py`, reused by ARK, Veo and Hunyuan.

## Using an LLM

```python
from inference import LLMClient

client = LLMClient()  # picks up INFERENCE_DEFAULT_MODEL from .env

result = await client.chat_json(
    system_prompt="You are a strict JSON generator.",
    user_prompt="Return {\"ok\": true}.",
)

text = await client.chat_text(
    system_prompt="Summarize in one sentence.",
    user_prompt="The quick brown fox jumps over the lazy dog.",
)
```

Multimodal (image / audio / video) goes through the same `chat_json` /
`chat_text` API via `media_attachments`:

```python
result = await client.chat_json(
    system_prompt="Describe the attached image.",
    user_prompt="What do you see?",
    media_attachments=[{"type": "image", "path": "/abs/path/shot.png"}],
)
```

See `_build_multimodal_user_content` in
`inference/clients/implementations/default_client.py` for the supported
MIME + size caps (inline video capped at ~20 MB — Gemini's limit).

## Configuring a provider

- **Environment variables** drive API keys and base URLs by default
  (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and so on — overridable in
  `inference_runtime.yaml` under `provider_key_env`).
- **`inference_runtime.yaml`** is the canonical routing file. It declares
  `model_provider` (model → provider) and `provider_client` (provider →
  `openai_sdk` / `gpt5_sdk` / `google_genai` / `litellm`) so the built-in
  table and client-type defaults can be overridden per deployment.
