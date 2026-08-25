"""Demo-driven sub-agent set (standalone prototype).

Not integrated with Director / Assistant / Workspace / InputResolver.
Chain via ``sub_agents/pipeline.py`` for testing demo quality.

Core sub-agents (others: tour / narration / subtitle / keyframe_evaluator):
  - StoryAgent       : richer story + entity variants + per-shot panel intents
  - KeyframeAgent    : identity anchor images + per-shot storyboard sheets
  - ShotPromptAgent  : per-shot Chinese-skeleton Seedance text prompt + storyboard ref
                       → fed to the configured video backend (pipeline.py owns backend choice)
"""
from __future__ import annotations

import os

# Auto-load .env so inline scripts / pipeline invocations don't require the
# caller to have already `source`'d it in their shell. `load_dotenv` does
# NOT overwrite existing env vars (safe to call multiple times), so an
# explicit shell export still wins.
from pathlib import Path as _Path
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(_Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

# Default LLM for sub_agents — DECLARED in .env as FW_SUB_AGENTS_LLM, kept
# SEPARATE from agents/'s INFERENCE_DEFAULT_MODEL (the two pipelines deliberately
# run different models). Default gpt-5.5, NOT Gemini: Gemini's safety filter
# false-positives on dramatic fiction (returns PROHIBITED_CONTENT with an empty
# completion, not adjustable via safety_settings), which hard-fails the pipeline.
# Image gen is likewise its own OpenAI model (gpt-image-2 via OPENAI_IMAGE_MODEL —
# see inference OpenAIImageService), NOT Gemini.
DEFAULT_LLM_MODEL = os.getenv("FW_SUB_AGENTS_LLM", "gpt-5.5")
