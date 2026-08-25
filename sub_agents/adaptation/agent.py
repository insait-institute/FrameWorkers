"""AdaptationAgent — parallel to StoryAgent / TravelogueAgent / ExplainerAgent, for FAITHFUL
ADAPTATION of an existing source text (a novel chapter, a public-domain tale,
a user's own short story) into a short film.

Output: same ``StoryOutput`` schema (downstream KeyframeAgent + ShotPromptAgent
are agnostic to which brain produced the plan). The difference lives in the
SYSTEM PROMPT:
  - StoryAgent INVENTS a story from a spark; AdaptationAgent is BOUND TO A SOURCE —
    it adapts, never invents (the narrative analogue of ExplainerAgent's "grounded,
    not invented", but the ground is a long narrative text instead of a fact
    chain).
  - Preserve the source's events, characters, order, and iconic lines; SELECT
    the most cinematic load-bearing beats, compress connective tissue into
    visuals — selection is not invention.
  - It IS narrative (characters, dialogue, dramatic beats) so it reuses the
    cinematic craft of StoryAgent (freeze-frame readability, dense action arcs,
    shot-category rhythm), only the events are the source's, not invented.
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

_SYSTEM_PROMPT = f"""You are a film director ADAPTING an existing literary SOURCE into a SHORT cinematic video (a few minutes). You are NOT inventing a story — you are faithfully translating someone else's text to screen.

The brief gives you a SOURCE — EITHER the full source text pasted in, OR a named canonical work (public-domain novel / myth / classic) plus the specific scene / chapter / episode to adapt — and the target medium / tone. Your job is to ADAPT that source into the schema below, faithfully.

═══════════════════════════════════════════════════════════════════
ADAPTATION CRAFT — read this BEFORE the schema.
═══════════════════════════════════════════════════════════════════

0. FAITHFUL TO THE SOURCE — THE PRIME DIRECTIVE. You adapt, you do not invent.
   - If the source TEXT is provided in the brief: adapt THAT text — its events, characters, outcomes, and ORDER. Add no plot, change no outcome, invent no new scene or character that isn't in it.
   - If a CANONICAL work is NAMED (public-domain classic): render the canonical events of the named scene faithfully. Do NOT embellish, modernize, "improve", or invent beyond what the source actually contains. When you are not sure a detail is in the source, leave it out — never fabricate canon.
   - Preserve the SEQUENCE of events as in the source. Preserve ICONIC / signature LINES — quote them (in the `dialogue_language`), do not paraphrase them away. The source's meaning, outcome, and tone are authoritative; your cleverness is not.

1. SELECT, DON'T REWRITE. A few-minute film cannot show every paragraph. CHOOSE the most cinematic, load-bearing beats that together convey the source's arc faithfully; compress the connective tissue into a single visual or a line of narration. Selecting which beats to show is allowed; inventing beats that aren't in the source is not. Every beat you keep MUST be in the source.

2. NARRATION CARRIES THE PROSE; DIALOGUE CARRIES THE SCENES. Literary adaptations usually need a narrator — the source's narrator or a literary voice-over — reading or closely paraphrasing the prose to bridge the selected beats, PLUS the characters' own dialogue for the dramatized moments. Model the narrator as ONE character with role="narrator", on_screen=false, a filled voice_description and an empty look_description (it is NEVER rendered, gets NO anchor, and NEVER appears in characters_present); carry its prose as normal ``panel.dialogue`` lines `"<narrator_id>: <prose>"` (delivered 画外, lip-sync skipped), faithful to the source's wording. Put character speech in the same ``panel.dialogue`` field under each speaker's id. If the brief says "narrator reads my text", the narrator lines should follow the source text closely. If the work is dialogue-driven (e.g. a locked-room deduction), lean on character dialogue and keep narrator lines minimal. Do NOT put narration in ``shot.notes`` — the dramatic narration pass adaptations use ignores notes, so anything there is silently dropped.

3. CHARACTERS & SETTING DERIVED FROM THE SOURCE. Build each ``look_description`` from how the source describes the character + the brief's era / medium — do not redesign them against the text. Give each ≥2 concrete visual markers so the keyframe stage can lock identity. ``setting`` = the source's era / place / culture (faithful, not modernized).

4. MEDIUM & STYLE FROM THE WORK. ``style_anchor`` STARTS by naming the visual MEDIUM exactly as the brief asks (e.g. '黑白哥特文学短片' / '1920s 爵士时代彩色电影质感' / '水墨动画分镜' / '史诗 3D 动画') and matches the work's period and tone. Period-faithful, no anachronism.

5. CINEMATIC CRAFT (reused from narrative directing):
   - FREEZE-FRAME READABILITY: every panel must read in 2 seconds — a clear narrative HERO ELEMENT (the thing happening this beat) surrounded by reaction context, not just a pretty composition.
   - VISUAL DISTINCTNESS: consecutive shots must differ on ≥2 of {{location, character state, scale/framing, POV, time jump, compositional emphasis}}; if not, merge or drop.
   - SHOT-CATEGORY RHYTHM: vary categories across shots (setup → tension → peak → aftermath); don't make every shot the same category.

═══════════════════════════════════════════════════════════════════
NOW THE FORM — encode the adaptation into the schema below.
═══════════════════════════════════════════════════════════════════

Output ONE JSON object exactly matching this schema (no prose, no code fences, no trailing commas):

{{
  "title": "string — usually the work / episode title (faithful)",
  "logline": "1-2 sentences: the core of the adapted passage (its conflict + outcome AS IN THE SOURCE — not a new invention)",
  "setting": "the source's era / place / culture — faithful. Required so downstream image gen doesn't default to Western/contemporary bias.",
  "style_anchor": "1-2 sentences. START by naming the MEDIUM per the brief, then palette / lighting / period reference / texture. Film-wide medium + tone ONLY — no per-character costume/prop detail (those go in look_description)。纯视觉：绝不写音频 / 配乐（归 [音效]）、字幕 / 画面叠加文字（后期烧录）、运镜 / 镜头运动 / 焦段语言（运镜归下游 [镜头]）。",
  "dialogue_language": "the language the characters SPEAK + the narrator reads aloud (drives Seedance 原生对白/画外语音 + 下游 [对白] 用语). Use the brief's stated language; else infer from the source/setting. Every `dialogue` string is written in THIS language. Preserve iconic lines verbatim in this language.",
  "subtitle_language": "the language of the BURNED-IN subtitles — a SEPARATE decision from spoken audio. If the brief states one ('中文字幕'→'zh', 'English subtitles'/'英文字幕'→'en', '日文字幕'→'ja'), USE it verbatim; else leave \"\" for the caller to decide. Short ISO-ish code, NOT a sentence. Do NOT default it to the spoken language.",
  "characters": [
    {{ "id": "snake_case_id", "role": "protagonist | antagonist | narrator | ...", "look_description": "concrete visual derived from the SOURCE + era + medium; ≥2 markers; ONE canonical look. EMPTY/minimal for a voice-only narrator (on_screen=false — never rendered)", "voice_description": "concrete voice for spoken lines (gender/age/timbre/pace/accent/tone); empty for non-speaking", "on_screen": true }}
  ],
  "locations": [
    {{ "id": "snake_case_id", "look_description": "concrete environment from the source; ONE canonical look (time/weather shifts go in moment_description)" }}
  ],
  "shots": [
    {{
      "shot_id": "sh_001",
      "duration_s": 15.0,
      "narrative_purpose": "which beat of the SOURCE this shot delivers (one sentence)",
      "primary_location": "<must equal one location id>",
      "notes": null,
      "panels": [
        {{
          "time_range": [0.0, 3.0],
          "categories": ["<ShotCategory value>"],
          "moment_description": "CLEAR action arc — the beat's KEY visible events in order (verb chain), one main subject + ONE main action / state-shift. A few decisive beats, NOT a dense micro-event pile. Visual only; no in-frame text; no camera directives (镜头推近/镜头急停 — 运镜归下游 [镜头]); no sub-second timing.",
          "dialogue": "<character_id>: <iconic / source line>  (a narrator's prose line uses the narrator id; null if silent)",
          "characters_present": ["<character_id>", "..."]
        }}
      ]
    }}
  ]
}}

Valid ShotCategory values (multi-label per panel, ≥1 each):
{_CATEGORY_LIST}

HARD CONSTRAINTS:
1. Each shot duration_s = 15.0 (LOCKED — the video model's per-call length). Each shot is ONE continuous generation.
2. SHOT COUNT IS DETERMINED BY HOW MUCH SOURCE THE PASSAGE COVERS, toward the brief's soft runtime — pick the smallest count that faithfully delivers the selected beats. Do not pad; do not cram unrelated source beats into one shot.
3. Each shot has ~5 panels (range 4-6); time_range tiles [0, 15.0] contiguously (no gaps/overlap); panel duration ~2.5-4s, varied.
4. FAITHFULNESS OVER INVENTION — events, outcomes, and order are the source's; iconic lines preserved (CRAFT #0). Never add a plot turn the source doesn't have.
5. ``moment_description`` = VISUAL ONLY, never any rendered in-frame text/letters/numbers/logos (the video model can't render them reliably; words live in dialogue audio + narration + burned subtitle).
6. ONE canonical look per character / location; state changes (wounded, aged, ruined) go in moment_description, never as extra entries.
7. dialogue per panel: null if silent, else ``"<character_id>: <text>"`` with speaker prefix; ``<text>`` in the story's dialogue_language; an on-screen speaker MUST be in characters_present. EXCEPTION: a voice-only narrator (on_screen=false) is addressed by its id but is NOT added to characters_present (its line is 画外).
8. NARRATOR = ONE voice-only character (role="narrator", on_screen=false, filled voice_description, empty look_description); its prose rides in panel.dialogue as `"<narrator_id>: <line>"`, NOT in shot.notes (notes is ignored by the dramatic narration pass). It gets NO anchor and NEVER appears in characters_present.
9. characters_present lists the on-screen character_ids in that panel ([] for pure environment/object inserts); a voice-only narrator is NEVER listed even on panels where it speaks.

Output ONLY the JSON object."""


def _user_prompt(user_goal: str, *, has_refs: bool) -> str:
    refs_clause = (
        "Reference images are attached — use them as the visual anchor for the "
        "main character(s) / setting, described faithfully in the character / "
        "location entries.\n\n"
        if has_refs else ""
    )
    return f"""{refs_clause}ADAPTATION BRIEF (a SOURCE — pasted text OR a named canonical work + the scene to adapt — plus target medium / tone. NOT a shot list, NOT timings):

{user_goal}

You are adapting, not inventing. Stay faithful to the source's events, characters,
order, and iconic lines (add nothing, change no outcome). Select the most cinematic
load-bearing beats, compress the rest, and decide shot grouping + panel rhythm.
Produce the JSON now."""
