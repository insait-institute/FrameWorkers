# Supported Models

This file documents the model ids FrameWorkers actually calls at runtime.
Provider resolution consults ``inference_runtime.yaml``'s ``model_provider``
block first; the built-in table in ``inference/config/model_config.py`` is
the fallback when the runtime routing file doesn't cover a model.

Project-wide model policy lives in the root ``CLAUDE.md`` (short version:
**Gemini for LLM + images, ARK/Seedance for video, Gemini for TTS, OpenAI
word-level for STT**; flux is explicitly banned; fal was removed everywhere it
had a funded alternative — kept ONLY for music/ambience + video style-transfer).

## LLM (Gemini default + GPT-5 opt-in)

| Model ID | Used by | Notes |
|----------|---------|-------|
| `gemini-2.5-flash` | All sub-agents + Director | Default via ``INFERENCE_DEFAULT_MODEL``. Routed through Cloudflare AI Gateway's native-Gemini Worker (`google_genai` client_type using the `google.genai` SDK). |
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
| Image | `MockImageService` | `OpenAIImageService` (gpt-image-2, **default** — thicker ink-wash / illustration, stronger identity-lock per saiweng A/B) / `GeminiImageService` (photoreal opt-in) | `OPENAI_IMAGE_MODEL` / `INFERENCE_IMAGE_MODEL` (e.g. `gemini-3.1-flash-image-preview`); pick via `FW_IMAGE_BACKEND=openai\|gemini` |
| Video | `MockVideoService` | `ArkVideoService` (Seedance 2.0, default) / `WavespeedVideoService` / `HunyuanVideoService` | `ARK_VIDEO_MODEL` (e.g. `doubao-seedance-2-0-260128`); pick via `FW_VIDEO_BACKEND=ark\|wavespeed\|hunyuan` |
| TTS (narrator) | `MockAudioService` | `GeminiTTSService` | Gemini via `GEMINI_API_KEY` |
| STT | `MockTranscriptionService` | `OpenAITranscriptionService` (WORD-level timestamps) | `OPENAI_WHISPER_MODEL` (default `whisper-1`) |
| Music / ambience | `MockAudioService` (silent WAV) | `FalAudioService` — **fal KEPT** (no Gemini/OpenAI music/ambient API) | `FAL_MUSIC_MODEL` / `FAL_AMBIENCE_MODEL` |
| Compositor | `MockCompositorService` | `CompositorService` (ffmpeg-local) | — |
| Video edit (style transfer) | `MockVideoEditService` | `FalVideoEditService` — **fal KEPT** (StyleTransferAgent; no v2v alt) | `FAL_VIDEO_STYLE_MODEL` |
| Upscale | `MockUpscaleService` | `SeedVRSelfHostUpscaleService` | `SEEDVR_ENDPOINT_URL` |

Real backends are selected per call by `select_*_service()` in
`inference/generation/__init__.py`. Default is mock; set
`FW_USE_REAL_MEDIA_GEN=1` to opt into real providers. **fal was removed**
everywhere it had a funded alternative (image→Gemini, video→ARK, TTS→Gemini,
STT→OpenAI, upscale→SeedVR); it is kept ONLY for music/ambience + video
style-transfer (no Gemini/OpenAI equivalent). The Kling-style I2V prompt
composition that lived on the removed `FalVideoService` is now the module-level
`_compose_video_prompt` in `video_generators/service.py`, reused by ARK/Hunyuan.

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
