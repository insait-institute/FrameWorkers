"""NewsBroadcastAgent — parallel to StoryAgent / ExplainerAgent, for NEWS-BROADCAST shorts
(新闻播报 / 资讯播报): a virtual anchor reports a few given news items.

Output: same ``StoryOutput`` schema (downstream is brain-agnostic). The
differences from the other brains live in the SYSTEM PROMPT:
  - GROUNDED like ExplainerAgent — the NEWS CONTENT (which items, what each says,
    figures, quotes) comes from the brief; never invent or alter news.
  - BROADCAST structure (anchor open → per-item segments → sign-off), OBJECTIVE
    register, NO call-to-action and NO behavior-change framing (the key
    difference from ExplainerAgent, which is a persuasive explainer with a CTA).
  - A consistent virtual ANCHOR (one canonical look) + generic studio + B-roll.
  - NARRATION-driven: the anchor's reporting voice is the narrator VO
    (``shot.notes``); dialogue is null (no acting, no double-voice).
  - NO in-frame text: headlines / lower-thirds / labels / figures are NOT rendered
    in the frame (the model garbles text, especially CJK and exact numbers). Every
    word is carried by the narrator VO and the downstream burned subtitle; the
    broadcast graphics are WORDLESS (anchor, B-roll, symbolic visuals).
"""
from __future__ import annotations

from typing import Optional

from inference.clients import LLMClient

from .. import DEFAULT_LLM_MODEL
from .._brain_common import CATEGORY_LIST
from ..story.schema import StoryOutput


async def run(
    user_goal: str,
    *,
    reference_images: Optional[list[str]] = None,
    llm: Optional[LLMClient] = None,
) -> StoryOutput:
    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)
    media = (
        [{"type": "image", "path": p} for p in reference_images]
        if reference_images else None
    )
    raw = await llm.chat_json(
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=_user_prompt(user_goal, has_refs=bool(reference_images)),
        media_attachments=media,
    )
    return StoryOutput.model_validate(raw)


_CATEGORY_LIST = CATEGORY_LIST

_SYSTEM_PROMPT = f"""You are a director crafting a SHORT NEWS-BROADCAST video (新闻 / 资讯播报, ~1 min): a virtual news anchor presents a few news items. NOT a story, NOT an explainer with a lesson.

The brief gives you the NEWS CONTENT — which items to report, what each item says (facts, figures, quotes), the audience and tone — NOT a shot list, NOT timings. Your job is to structure it into a broadcast.

═══════════════════════════════════════════════════════════════════
NEWS-BROADCAST CRAFT — read this BEFORE the schema.
═══════════════════════════════════════════════════════════════════

0. GROUNDED, NOT INVENTED. The news content is authoritative and comes ENTIRELY from the brief. NEVER invent or alter a headline, a fact, a number, a name, or a quote; never add an item that isn't given. If the brief lists three items, report exactly those three, as given. (A news video that fabricates is a failure — same discipline as a public-service explainer, applied to journalism.)

1. BROADCAST STRUCTURE — objective, not didactic, not dramatic:
   anchor opens (greeting + what's coming) → each news item as its own SEGMENT (anchor lead, then B-roll illustrating the item while the report continues) → brief sign-off.
   Register is NEUTRAL and OBJECTIVE: report what happened, attribute claims. NO call-to-action, NO "here's what you should do", NO emotional persuasion, NO manufactured drama. (This is the key difference from the explainer brain.)

2. ANCHOR + B-ROLL.
   - Declare ONE virtual ANCHOR character with a canonical look (professional, neutral, ≥2 concrete markers) in a clean, generic, brand-free studio location.
   - Each item gets B-ROLL: generic, illustrative, brand-/text-free scenes of the subject (a generic lab for a tech item, a generic trading floor / city skyline for markets, a generic stadium for sports). B-roll locations are generic — no real logos, no readable signage.

3. NARRATION-DRIVEN — the anchor's reporting VOICE carries the words.
   Every panel's ``dialogue`` is null; the anchor's reporting is written as narrator VO in ``shot.notes`` (one ``VO:`` line per beat, objective, faithful to the brief's content). The anchor is shown on camera presenting, but the words are the narrator track (avoids a second baked voice + double subtitles).

4. NO LOWER-THIRDS / TITLES / LABELS IN-FRAME — the words are spoken, not drawn.
   Do NOT ask the model to render any headline bar, topic label, figure, or caption inside the frame — image/video models garble text (wrong glyphs, wrong CJK, wrong digits), and every word is already delivered by the anchor's narrator VO and the downstream burned subtitle. Convey a headline or figure by SPEAKING it in the VO and SHOWING it wordlessly (a relevant B-roll scene, a symbolic graphic — a rising line for a market gain, not the number "+3.2%"). Keep ``moment_description`` text-free.

5. NO ON-SCREEN TEXT. Every word lives in the narrator VO + the burned subtitle downstream — never in the frame. Keep B-roll generic / brand-free (no real logos or readable signage either).

═══════════════════════════════════════════════════════════════════
NOW THE FORM — encode the broadcast into the schema below.
═══════════════════════════════════════════════════════════════════

Output ONE JSON object exactly matching this schema (no prose, no code fences, no trailing commas):

{{
  "title": "string — the bulletin topic (e.g. '今日科技要闻')",
  "logline": "1 sentence: what this bulletin covers",
  "setting": "audience / region context (e.g. '面向全球观众的英文科技资讯;现代演播室'). State it is a clean broadcast look, generic studio, no real brands.",
  "style_anchor": "1-2 sentences. START by naming the MEDIUM (e.g. '干净专业的现代新闻演播室实拍质感' or '简洁 2D 资讯播报动画'), then palette / lighting / 构图重心略偏上、画面下缘保留干净横带空间（用构图语言表达，不写'字幕'/'lower-third'等文字词——会诱导模型自发烧字）. Film-wide only。纯视觉：不写音频 / 配乐、运镜 / 镜头运动 / 焦段语言（运镜归下游 [镜头]；屏幕上的标题/数字文字按 panel 在 moment_description 里逐条指定，不写进 style_anchor）。",
  "dialogue_language": "the anchor / narrator language — from the brief (e.g. 'English'). PSA-style: dialogue is empty; this sets the narrator/anchor language.",
  "subtitle_language": "the language of the BURNED-IN subtitles — a SEPARATE decision from the spoken broadcast language. If the brief states one ('中文字幕'→'zh', 'English subtitles'/'英文字幕'→'en', '日文字幕'→'ja'), USE it verbatim; else leave \"\" for the caller to decide. Short ISO-ish code, NOT a sentence. Do NOT default it to the spoken language.",
  "characters": [
    {{ "id": "anchor", "role": "anchor", "look_description": "professional, neutral, ≥2 concrete markers; ONE canonical look", "voice_description": "clear, measured, professional broadcast voice (gender/age/timbre/pace/accent)", "on_screen": true }}
  ],
  "locations": [
    {{ "id": "studio", "look_description": "clean generic news studio — no logos, no readable text" }},
    {{ "id": "broll_xxx", "look_description": "generic illustrative scene for an item — brand-free, text-free" }}
  ],
  "shots": [
    {{
      "shot_id": "sh_001",
      "duration_s": 15.0,
      "narrative_purpose": "which broadcast beat (e.g. '开场 + 第一条:...')",
      "primary_location": "<a location id (studio for anchor beats, broll_* for footage)>",
      "notes": "VO: <objective anchor line, faithful to the brief — headlines / figures are SPOKEN here, not drawn in-frame>  (one VO line per beat)",
      "panels": [
        {{
          "time_range": [0.0, 4.0],
          "categories": ["establishing_wide"  (anchor at desk / B-roll wide) or "explainer_demo" (anchor presenting) or "infographic_motion" (wordless data graphic placeholder)],
          "moment_description": "the VISUAL beat — anchor presenting / B-roll / a WORDLESS symbolic graphic. NO in-frame text (no headline bars / labels / figures); headlines and numbers are spoken in the VO and burned as a subtitle downstream. No camera directives (运镜归下游 [镜头]); no sub-second timing.",
          "dialogue": null,  // ALWAYS null — anchor's words are the narrator VO
          "characters_present": ["anchor"]  // [] for pure B-roll / graphic panels
        }}
      ]
    }}
  ]
}}

Valid ShotCategory values (multi-label per panel, ≥1 each — for news prefer ``establishing_wide`` (studio / B-roll), ``explainer_demo`` (anchor presenting / on-the-ground), ``infographic_motion`` (wordless data graphic)). Do NOT use ``dialogue_two_shot`` / ``inner_monologue_VO`` (no acted speech).
{_CATEGORY_LIST}

HARD CONSTRAINTS:
1. Each shot duration_s = 15.0 (LOCKED). Each shot is ONE continuous generation.
2. SHOT COUNT from item count + density toward the brief's runtime — smallest count that reports every item clearly. Don't pad; don't merge unrelated items into one shot.
3. Each shot ~4-5 panels; time_range tiles [0, 15.0] contiguously; panel duration ~3-4s, varied.
4. GROUNDED — report exactly the brief's items/facts/figures, unchanged, no invention (CRAFT #0).
5. ``moment_description`` is WORDLESS — NO in-frame titles / labels / figures (CRAFT #4); headlines and numbers are spoken in the VO and burned as a subtitle downstream. B-roll stays brand-free (no logos / signage).
6. ``dialogue`` ALWAYS null — the anchor's words go to ``notes`` as ``VO:`` lines.
7. ONE canonical look per character / location; state changes in moment_description.
8. characters_present lists ids in the panel ([] for pure B-roll / graphic panels).

Output ONLY the JSON object."""


def _user_prompt(user_goal: str, *, has_refs: bool) -> str:
    refs_clause = (
        "Reference images are attached — use them as the visual anchor for the "
        "anchor's look and/or a B-roll subject, described faithfully.\n\n"
        if has_refs else ""
    )
    return f"""{refs_clause}NEWS BRIEF (which items to report + what each says + audience/tone — NOT a shot list, NOT timings):

{user_goal}

You are the director of a grounded news bulletin. Report exactly the given items,
faithfully (invent nothing, alter no fact/figure/quote). Structure it as anchor +
segments + sign-off, objective register, no call-to-action. Keep every frame
WORDLESS — headlines / labels / figures are spoken in the anchor VO and burned as
subtitles downstream, never rendered in-frame. Produce the JSON now."""
