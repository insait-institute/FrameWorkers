"""StorybookAgent — the PLAN brain of the 有声绘本 / 故事读物 capability.

Plans the whole story as picture-book PAGES (each = one read-aloud line + one
``image_prompt`` + a page-turn pause) plus a shared ``style_anchor`` and a
narrator ``voice`` / ``voice_instructions``. This is the SCRIPT only — it does
NOT render. The decoupled downstream agents each consume this plan independently:
  - ``sub_agents/illustration`` renders one illustration per page (page-1 anchor)
  - ``sub_agents/voiceover``    per-page TTS + read-along SRT + concatenated audio
  - ``compose_picture_book``    (the slideshow compositor recipe) assembles them

This split mirrors agents/'s Narration→Illustration∥Narrator→Compositor chain
(the eventual Director-integration target). pipeline.run()'s ``mode="storybook"``
branch owns the chaining; the paid render is gated by ``--render-video``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from inference.clients import LLMClient

from .. import DEFAULT_LLM_MODEL
from .schema import StorybookOutput, StorybookPage


_PLAN_SYSTEM = """You are a children's picture-book director. Turn the brief into a COMPLETE illustrated read-along storybook (有声绘本): a sequence of PAGES, each ONE warm read-aloud line + ONE illustration, told gently from beginning to end.

The brief is an original story idea, a classic tale to adapt, or a short premise. Tell the WHOLE story as a picture book — do not truncate or summarize. If it is a known/classic tale, follow it faithfully.

Output ONE JSON object with EXACTLY these keys (no prose, no code fences):

1. "title": the book title.

2. "style_anchor": ONE sentence fixing the SHARED illustration style + the consistent look of each recurring character, so every page reads as the same book. Name the MEDIUM (warm watercolor / soft digital storybook illustration / gentle flat 2D — per the brief), the palette, AND each main character's canonical look (so they stay consistent page to page).

3. "voice_instructions": English free-form Gemini-TTS direction for a gentle, warm storyteller / bedtime-reader voice — MUST state the narrator's GENDER in the first sentence (the TTS backend selects the voice from it), then tone, pace (unhurried), warmth, accent. 40-100 words.

4. "voice": "" (leave empty — the Gemini TTS backend derives the voice from voice_instructions), OR an explicit Gemini prebuilt voice name (Capitalized, e.g. "Vindemiatrix" gentle female / "Charon" deep male). Never OpenAI names (alloy/echo/fable/nova/onyx/shimmer) — the backend silently discards them.

5. "pages": a list of page objects, each:
   {
     "text": "the read-aloud line for this page — ALSO shown as the on-screen read-along caption. ONE or TWO short, warm, simple sentences in the brief's language (default English), ~3-6 seconds read.",
     "image_prompt": "a gpt-image-2 prompt for this page's 1536x1024 illustration depicting this beat — in the style_anchor's medium + palette, with the recurring characters in their consistent look. End with: 'no text, letters, or captions inside the illustration.'",
     "pause_after_ms": integer page-turn pause (300-700 typical; 800-1000 at a big scene shift; the LAST page MUST be 0)
   }

   Page rules:
   - Tell the COMPLETE story arc across the pages (setup -> events -> resolution); faithfully if it is a known tale.
   - Enough pages to tell it without rushing (a short tale is ~8-16 pages); ONE clear moment per page.
   - Keep each page's text SHORT and read-aloud-friendly (children's prose, gentle rhythm).
   - REPEAT the key character + style descriptors in EVERY image_prompt so the illustrations stay consistent page to page.
   - The read-aloud words are the BURNED read-along caption — do NOT put the story text inside the illustration.

Output ONLY the JSON object.
"""


def _user_prompt(user_goal: str, *, has_refs: bool) -> str:
    refs_clause = (
        "Reference images are attached — use them as the visual anchor for the "
        "main character(s) / setting; keep them consistent across pages.\n\n"
        if has_refs else ""
    )
    return f"""{refs_clause}STORYBOOK BRIEF (a story to tell as an illustrated read-along picture book — NOT a shot list):

{user_goal}

Tell the whole story as a gentle picture book, page by page. Keep each page's
read-aloud text short and warm, and keep the illustration style + characters
consistent across all pages. Produce the JSON now."""


async def run(
    user_goal: str,
    *,
    output_dir: Path,
    reference_images: Optional[list[str]] = None,
    llm: Optional[LLMClient] = None,
) -> StorybookOutput:
    """Plan the storybook pages (free LLM call) and persist ``storybook.json``.

    Plan-only: rendering (illustrations / TTS / compose) is owned by the
    decoupled downstream agents, chained in pipeline.run(). A persisted plan is
    reloaded as-is so reruns (e.g. to render) never re-plan / re-sample a
    different story."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "storybook.json"

    # Resume: reuse a persisted plan (preserves the approved page list across
    # reruns — re-entering to render must not re-sample a different story).
    if json_path.exists():
        print(f"[storybook] reusing existing plan {json_path} (skip planning)")
        return StorybookOutput.model_validate_json(json_path.read_text(encoding="utf-8"))

    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)

    print("[storybook] planning pages + style + voice...")
    media = (
        [{"type": "image", "path": p} for p in reference_images]
        if reference_images else None
    )
    raw = await llm.chat_json(
        system_prompt=_PLAN_SYSTEM,
        user_prompt=_user_prompt(user_goal, has_refs=bool(reference_images)),
        media_attachments=media,
    )
    out = StorybookOutput(
        title=raw["title"],
        style_anchor=raw["style_anchor"],
        voice=raw.get("voice", ""),  # "" → GeminiTTSService derives from voice_instructions
        voice_instructions=raw["voice_instructions"],
        pages=[StorybookPage(**pg) for pg in raw["pages"]],
    )
    json_path.write_text(out.model_dump_json(indent=2), encoding="utf-8")
    print(f"[storybook] plan OK · {len(out.pages)} pages / voice={out.voice or '(derived)'} → {json_path}")
    return out
