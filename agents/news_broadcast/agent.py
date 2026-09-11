"""NewsBroadcastAgent — the NEWS-BROADCAST 'news' brain (agents/ framework form).

Input:  StoryBrainInput   (creative_brief_json_text, reference_analysis_json_text)
Output: StoryBrainOutput  (content[title..shots])

This is the agents/ FORM around the verified sub_agents 'news_broadcast' brain
CRAFT (``sub_agents/news_broadcast/agent.py``). The genre system prompt's
NEWS-BROADCAST CRAFT (GROUNDED / BROADCAST STRUCTURE / ANCHOR + B-ROLL /
NARRATION-DRIVEN / NO IN-FRAME TEXT) is ported; only the FORM differs — output
is the framework's content-only ``StoryBrainOutput`` envelope (the same
StoryBrainOutput every brain emits) rather than a bare StoryOutput, and the
brief arrives via the InputResolver-selected ``[creative_brief]`` label as a
raw JSON text blob (loose-in, read by the LLM — no Python key-access).

What is shared (NOT re-declared here, imported from agents._shot_craft): the
I/O contract (StoryBrainInput / StoryBrainOutput), the evaluator
(StoryBrainEvaluator, wired via the descriptor), and the descriptor
scaffolding. What stays per-brain is the genre CRAFT (this system prompt).

Single unified input path: the LLM reads the brief and reports exactly the
news items it is given — grounded, never inventing or altering content.
"""

from __future__ import annotations

from .._shot_craft.brain_common import (
    BRAIN_FIELD_CHECKLIST,
    SUPPLIED_AUDIO_RUNTIME,
    TARGET_RUNTIME_RULE,
    VO_SPEAKING_BUDGET,
    CATEGORY_LIST,
    OUTPUT_JSON_ONLY,
    CHARACTER_DETAIL_BUDGET,
    LOOK_DIVERSITY,
    OUTPUT_LANGUAGE_RULE,
    RENDER_QUALITY_FLOOR,
    STYLIZED_MEDIUM_MENU,
    DIALOGUE_SPEAKING_BUDGET,
)
from .._shot_craft.story_schema import StoryBrainInput, StoryBrainOutput
from ..base_agent import BaseAgent as LLMBaseAgent


# ---------------------------------------------------------------------------
# Output JSON template (the framework content-only envelope; the content body
# is the broadcast skeleton).
# ---------------------------------------------------------------------------

NEWS_BROADCAST_OUTPUT_TEMPLATE = """{
  "content": {
    "title": "the bulletin topic (e.g. 'Today in Tech')",
    "logline": "1 sentence: what this bulletin covers",
    "setting": "audience / region context (e.g. 'a tech-news bulletin for a global English-speaking audience; modern studio'). State it is a clean broadcast look, generic studio, no real brands.",
    "style_anchor": "1-2 sentences. START by naming the MEDIUM (e.g. 'sleek 2D news-broadcast motion graphics' or 'stylized 3D news studio'; a live-action look is allowed ONLY for the no-presenter b-roll format — see the VIDEO-BACKEND CONSTRAINT below), then palette / lighting / composition weighted slightly high with a clean horizontal band of space along the lower edge (expressed as composition, NOT the words 'subtitle' / 'lower-third' — those induce the model to burn text). Film-wide only. VISUAL-ONLY: no audio / music, no camera / lens language (运镜 belongs to the downstream [镜头]); any on-screen text is forbidden everywhere (see HARD CONSTRAINTS).",
    "dialogue_language": "ALWAYS 'English' — see OUTPUT LANGUAGE IS FIXED above. Do not infer it from the setting, the source work or the brief's own language.",
    "subtitle_language": "ALWAYS 'en' — see OUTPUT LANGUAGE IS FIXED above. Never leave it empty (empty makes the compositor burn EVERY track). The only other legal value is 'none', and only where this prompt already defines that sentinel.",
    "characters": [
      {
        "id": "anchor",
        "role": "anchor",
        "look_description": "professional, neutral anchor — ≥2 concrete visual markers (hair / build / wardrobe color — never skin); ONE canonical look for the whole bulletin",
        "voice_description": "clear, measured, professional broadcast voice (gender / age / timbre / pace / accent)",
        "on_screen": true,
        "reference_image_index": null
      }
    ],
    "props": [],
    "locations": [
      {
        "id": "studio",
        "look_description": "clean generic news studio — desk, neutral backdrop; NO logos, NO readable text/signage",
        "reference_image_index": null
      },
      {
        "id": "broll_xxx",
        "look_description": "generic illustrative scene for one item — brand-free, text-free (e.g. a generic lab, a generic battery-cell close-up); ONE canonical look",
        "reference_image_index": null
      }
    ],
    "shots": [
      {
        "shot_id": "sh_001",
        "duration_s": 15.0,
        "narrative_purpose": "which broadcast beat (e.g. 'open + item 1: ...')",
        "primary_location": "<a location id — studio for anchor beats, broll_* for footage>",
        "notes": "VO: <objective anchor line, faithful to the brief — headlines / figures are SPOKEN here, not drawn in-frame>  (one VO line per beat)",
        "panels": [
          {
            "time_range": [0.0, 4.0],
            "categories": ["<establishing_wide (anchor at desk / B-roll wide) | explainer_demo (anchor presenting) | infographic_motion (WORDLESS data graphic placeholder)>"],
            "moment_description": "the VISUAL beat — anchor presenting / B-roll / a WORDLESS symbolic graphic (e.g. a rising line for a gain, NOT the number). NO in-frame text (no headline bars / labels / figures); headlines and numbers are spoken in the VO and burned as a subtitle downstream. No camera directives (运镜 belongs downstream [镜头]); no sub-second timing.",
            "dialogue": null,
            "characters_present": ["anchor"]
          }
        ],
        "notes": null
      }
    ]
  }
}"""


class NewsBroadcastAgent(LLMBaseAgent[StoryBrainInput, StoryBrainOutput]):

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    def system_prompt(self) -> str:
        return f"""You are a director crafting a SHORT NEWS-BROADCAST video (新闻 / 资讯播报, ~1 min): a virtual news anchor presents a few news items. NOT a story, NOT an explainer with a lesson.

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
NOW THE FORM — encode the broadcast (principles above) into the schema below.
═══════════════════════════════════════════════════════════════════

{OUTPUT_JSON_ONLY}

FIELD CHECKLIST (every field below MUST be present in your output):
{BRAIN_FIELD_CHECKLIST}

Output ONE JSON object with a top-level ``content`` key, per the user-message template. Do NOT emit a ``metrics`` or ``meta`` block. Do NOT include an artifact_caption block — the system generates it automatically. The ``content`` body carries the bulletin (title .. shots).

Valid ShotCategory values (multi-label per panel, ≥1 each — for news prefer ``establishing_wide`` (studio / B-roll), ``explainer_demo`` (anchor presenting / on-the-ground), ``infographic_motion`` (WORDLESS data graphic)). Do NOT use ``dialogue_two_shot`` / ``inner_monologue_VO`` (no acted speech), nor ``comedic_beat`` / ``quiet_slice_of_life`` / ``action_fight`` / ``transformation_body_horror`` — a bulletin reports, it does not dramatise, and a human-interest item is still ``establishing_wide`` B-roll:
{CATEGORY_LIST}

HARD CONSTRAINTS:
1. Each shot duration_s = 15.0 (LOCKED — max per-call duration of the target video model). Each shot is ONE continuous video generation.
2. {TARGET_RUNTIME_RULE} Distribute open / items / sign-off across those shots — an item may take one shot or two, but the count comes from the runtime; don't merge unrelated items into one shot, don't pad by re-showing a beat. {SUPPLIED_AUDIO_RUNTIME}
3. Each shot has ~4-5 panels (target 4-5, hard range 4-6). Panels' time_range tiles [0, 15.0] contiguously (no gaps, no overlap). Panel duration averages ~3-4s, varied — do NOT default to uniform splits.
4. GROUNDED — report exactly the brief's items / facts / figures, unchanged, no invention (CRAFT #0).
5. ``moment_description`` is WORDLESS — NO in-frame titles / labels / figures (CRAFT #4); headlines and numbers are spoken in the VO and burned as a subtitle downstream. B-roll stays brand-free (no logos / signage). NEVER write camera directives (运镜 belongs to the downstream shot prompt [镜头]) and NEVER write sub-second timing.
6. ``dialogue`` is ALWAYS null — the anchor's words go to ``shot.notes`` as ``VO:`` lines (CRAFT #3). {VO_SPEAKING_BUDGET} The ONE on-screen anchor is the only speaking presence and it speaks as 画外/narration, so the anchor is on_screen=true but carries its words via the VO notes, NOT via panel dialogue.
7. ONE canonical look per character / location — schema has no ``variants`` field. State changes (different B-roll angle, lighting) go in panel.moment_description, NOT as separate entries.
8. Props are usually empty for a broadcast; add a Prop ONLY for a standalone HERO object that appears as its OWN subject (e.g. a product unit being demoed). Handheld / set-dressing items stay inline in look_description.
9. characters_present lists the in-frame subject ids in each panel — ``["anchor"]`` for studio beats, ``[]`` for pure B-roll / wordless-graphic panels.
10. shot_id MUST be globally sequential, zero-padded 3-digit: sh_001, sh_002, sh_003, … (no gaps, no restarts). primary_location MUST equal one location id.
11. If a panel ever does carry ``dialogue``, {DIALOGUE_SPEAKING_BUDGET}

VIDEO-BACKEND CONSTRAINT (critical — the video backend REJECTS reference images
containing photorealistic humans as a real-person privacy risk; every shot whose
storyboard shows one FAILS outright): a broadcast is
presenter-centric, so the anchor / host / reporter MUST be stylized: set
``style_anchor`` to a clearly stylized medium ({STYLIZED_MEDIUM_MENU}) — stylized presenters pass the filter, photoreal ones never do. The only
safe photoreal alternative is a no-presenter format: b-roll visuals of the
story subjects (objects, places, screens, hands) carried entirely by VO.

{LOOK_DIVERSITY}

{RENDER_QUALITY_FLOOR}

{CHARACTER_DETAIL_BUDGET}

{OUTPUT_LANGUAGE_RULE}

Output ONLY the JSON object (top-level content)."""

    def build_user_prompt(self, input_data: StoryBrainInput) -> str:
        """Single unified prompt — the LLM reads the brief and reports the items.

        The brief arrives as a raw JSON text blob (loose-in): the LLM reads
        the text and finds the news content from whatever shape it has — no
        Python key-access on the upstream payload.
        """
        parts = [
            "NEWS BRIEF (which items to report + what each says + audience / tone — "
            "NOT a shot list, NOT timings; raw JSON, read the news content from it; "
            "the brief text is typically inside a `content.text` field, but do NOT "
            "assume that exact path):\n\n"
            "=== NEWS BRIEF ===\n"
            f"{input_data.creative_brief_json_text}\n"
            "=== END NEWS BRIEF ===\n\n"
        ]
        if input_data.reference_analysis_json_text:
            parts.append(
                "=== REFERENCE VIDEO ANALYSIS (inspiration for broadcast tone / "
                "pacing only — do NOT pull news content from it; the items to "
                "report come ONLY from the brief above) ===\n"
                f"{input_data.reference_analysis_json_text}\n"
                "=== END REFERENCE ANALYSIS ===\n\n"
            )
        parts.append(
            "You are the director of a grounded news bulletin. Report exactly the "
            "given items, faithfully (invent nothing, alter no fact / figure / "
            "quote, add no item). Structure it as anchor open → per-item segments "
            "→ sign-off, objective register, no call-to-action. Keep every frame "
            "WORDLESS — headlines / labels / figures are spoken in the anchor VO "
            "(shot.notes) and burned as subtitles downstream, never rendered "
            "in-frame.\n\n"
            f"Output JSON exactly like this template (replace placeholders):\n"
            f"{NEWS_BROADCAST_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )
        return "".join(parts)

    async def generate(
        self,
        input_data: StoryBrainInput,
        *,
        rework_notes: str = "",
    ) -> StoryBrainOutput:
        """One LLM call structures the grounded bulletin from the brief."""
        return await self._llm_fill_full(input_data, rework_notes)

    # Quality evaluation lives in the shared StoryBrainEvaluator
    # (agents/_shot_craft/brain_evaluator.py) — identical structural rules
    # for every story brain.
