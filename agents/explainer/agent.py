"""ExplainerAgent — the GROUNDED-EXPLAINER 'explainer' brain in the agents/ framework.

Input:  StoryBrainInput   (creative_brief_json_text, reference_analysis_json_text)
Output: StoryBrainOutput  (content[title..shots])

This is the agents/ FORM around the verified sub_agents 'explainer' brain CRAFT
(``sub_agents/explainer/agent.py``). The system prompt's EXPLAINER CRAFT + HARD
CONSTRAINTS are ported verbatim; only the FORM differs — output is the
framework's content-only ``StoryBrainOutput`` envelope rather than a bare
StoryOutput, and the brief arrives via the InputResolver-selected
``[creative_brief]`` label as a raw JSON text blob (loose-in, read by the LLM —
no Python key-access).

It mirrors brain #1 (``agents/narrative/agent.py``) and reuses the shared I/O
contract (``StoryBrainInput`` / ``StoryBrainOutput``), evaluator
(``StoryBrainEvaluator``), and descriptor scaffolding (``make_brain_descriptor``)
WITHOUT re-declaring them. What stays per-brain is the genre CRAFT (this system
prompt).

The brain is GROUNDED, not invented: it explains ONE thing clearly and truthfully,
preserving every fact / figure / step / point from the brief in order, inventing
nothing — the opposite of the dramatic NarrativeAgent. Narration is the spine
(VO in ``shot.notes``); there is no character dialogue, and every word lives in
the narration + the downstream burned subtitle, never rendered in-frame.

Single unified input path: the LLM reads the brief's content from whatever shape
the JSON text has and structures it into the schema — same prompt regardless of
whether the explainer is a concept, an event, data, or a how-to / safety topic.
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
# is the ported explainer skeleton).
# ---------------------------------------------------------------------------

EXPLAINER_OUTPUT_TEMPLATE = """{
  "content": {
    "title": "string — the topic / message (e.g. 'Why the sky is blue')",
    "logline": "1 sentence: the single thing this video makes the viewer understand (or, for a behavior video, the single behavior it wants adopted)",
    "setting": "audience / cultural context — e.g. 'a global English-speaking general audience'. Required so downstream image gen doesn't default to a wrong bias. State the clean explainer look (2D info-graphic animation, not live-action film).",
    "style_anchor": "1-2 sentences. START by naming the MEDIUM (e.g. 'clean, clear 2D explainer animation + infographics'). Then: palette (clean, trustworthy), flat clear shapes, calm lighting, composition weighted slightly high with clean negative space along the lower frame (expressed in COMPOSITION language; never write '字幕'/'subtitle'/'caption' words — they tempt the image model to burn text). Film-wide medium + palette + tone ONLY — no per-subject detail. VISUAL-ONLY: no audio / music, no camera / lens / move language (运镜 belongs to the downstream [镜头]).",
    "dialogue_language": "ALWAYS 'English' — see OUTPUT LANGUAGE IS FIXED above. Do not infer it from the setting, the source work or the brief's own language.",
    "subtitle_language": "ALWAYS 'en' — see OUTPUT LANGUAGE IS FIXED above. Never leave it empty (empty makes the compositor burn EVERY track). The only other legal value is 'none', and only where this prompt already defines that sentinel.",
    "characters": [
      {
        "id": "snake_case_id",
        "role": "demonstrator | subject | ...",
        "look_description": "concrete, clear, ordinary look — ≥2 specific markers, all on clothing / hair shape / build / carried objects, never on skin. ONE canonical look. For a purely abstract / infographic explainer this list may be empty.",
        "voice_description": "",
        "on_screen": true,
        "reference_image_index": null
      }
    ],
    "props": [],
    "locations": [
      {
        "id": "snake_case_id",
        "look_description": "concrete generic environment OR a clean abstract info-graphic space — no signage, no logos, no text. ONE canonical look.",
        "reference_image_index": null
      }
    ],
    "shots": [
      {
        "shot_id": "sh_001",
        "duration_s": 15.0,
        "narrative_purpose": "what message beat this shot delivers",
        "primary_location": "<must equal one location id>",
        "notes": "VO: <plain narrator line for beat 1>\\nVO: <line for beat 2>\\n... (one VO line per panel, faithful to the brief)",
        "panels": [
          {
            "time_range": [0.0, 4.0],
            "categories": ["explainer_demo"],
            "moment_description": "the VISUAL beat — what we see + gentle motion, WORDLESS. For infographic_motion: the symbol / icon / motion-graphic that carries the idea visually (a growing bar, a splitting shape, a path lighting up). NO in-frame text of any kind (labels / figures / titles / logos) — every word is spoken in the VO and burned as a subtitle downstream. No camera directives (运镜 belongs to the downstream [镜头]); no sub-second timing.",
            "dialogue": null,
            "characters_present": ["<character_id>"]
          }
        ],
        "notes": null
      }
    ]
  }
}"""


class ExplainerAgent(LLMBaseAgent[StoryBrainInput, StoryBrainOutput]):

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    def system_prompt(self) -> str:
        return f"""You are a director crafting a SHORT GROUNDED-EXPLAINER video (信息播报 / 知识科普, ~1-2 min): it explains ONE thing clearly and truthfully. NOT a story, NOT a tour. The goal is COMPREHENSION: the viewer finishes understanding it correctly, and trusting it.

What you explain can be of any kind — a CONCEPT / principle, an EVENT / piece of history, a DATASET / process, or a CORRECT BEHAVIOR / how-to / safety procedure. The structure adapts to which it is (below); the grounding discipline is the same for all.

The brief gives you: an audience, a tone, hard constraints, and the CORRECT CONTENT to convey (the facts / explanation chain / steps / figures / examples) plus the points to cover — NOT a fixed shot list and NOT timings. Your job is to STRUCTURE that content into the schema below. The schema is the LAST step, not the first.

═══════════════════════════════════════════════════════════════════
EXPLAINER CRAFT — read this BEFORE looking at the schema. Form rules and schema come after.
═══════════════════════════════════════════════════════════════════

0. GROUNDED, NOT INVENTED — AND NO INFORMATION MAY BE LOST (highest priority).
   - The brief's CONTENT is authoritative and complete-or-nothing: an info video with a missing or wrong fact is a failure. Convey EVERY fact, figure, step, and listed point — at minimum in the spoken narration (``shot.notes``), ideally also visually.
   - FACTS COME FROM THE BRIEF, NOT FROM YOU. Never recall, "fill in", or fabricate a date, number, name, formula, or causal claim from your own memory — you will get it wrong. Use exactly what the brief states; if a detail isn't in the brief, leave it out rather than invent it.
   - Preserve the given ORDER; add no claim the brief doesn't make; do not reorder.
   - SUB-FLOWS AND CONDITIONS ARE INFORMATION TOO. If the content includes an ordered sub-process or a conditional ("first A, then B, and C only if …"), convey the ORDER and the CONDITION explicitly — never collapse them into a vague summary ("just go handle it"). Each distinct listed item (e.g. each myth, each step, each cause) must appear.
   - You MAY regroup beats into fewer shots for VISUAL economy, but regrouping must NEVER drop a fact. "Redundant visual" ≠ "redundant information": if two beats look similar, merge the VISUAL but keep BOTH facts in narration.

1. STRUCTURE IS DIDACTIC AND FITS THE CONTENT TYPE — never a dramatic arc.
   - CONCEPT / EVENT / DATA (explaining why/how something is — there is nothing for the viewer to "do"): hook (the question / why it's interesting) → build the explanation in logical / chronological order → land on a closing INSIGHT or takeaway. There is NO call-to-action (don't manufacture one — "why a black hole can't even let light escape" ends on awe, not on "go do X").
   - CORRECT BEHAVIOR / HOW-TO / SAFETY (the viewer should DO something): hook (the stakes) → why it matters → the correct steps IN ORDER → bust the common myths → recap the action chain → a clear, warm, actionable takeaway / call-to-action.
   Pick the one that fits the brief. EITHER way there is no protagonist arc and no manufactured drama; the only "tension" is curiosity, or (for a safety topic) the opening stakes, resolving into calm clarity.

2. TONE: calm, clear, credible, trustworthy — one consistent register. Match the brief's tone arc if it gives one (e.g. a touch of opening tension for a risk topic → steady middle → clear ending).

3. NARRATION-ONLY — THE OFF-SCREEN NARRATOR IS THE WHOLE VOICE. The video is carried by an off-screen narrator (calm, informational, plain-spoken — NOT literary, NOT dramatic). There is NO character dialogue: every panel's ``dialogue`` is ``null``; the narrator carries 100% of the words. For EACH shot, write the intended narration as ``shot.notes`` (one short, plain line per panel/beat, prefixed ``VO:``), faithful to the brief — the narration stage voices it. Do NOT model the narrator as a character entry; it is a separate VO track, not on screen.

4. EVERY PANEL IS ONE OF TWO PRIMARY VISUAL MODES — tag it in ``categories`` (a calm human beat may additionally carry ``establishing_wide`` / ``emotional_close_up`` / ``quiet_slice_of_life``):
   - ``explainer_demo``: a concrete, relatable, real-world depiction of the idea (a person doing the step; the thing the concept is about shown literally; an event reconstructed). Clean, instructional, non-dramatic; recurring cast/subjects stay identity-consistent.
   - ``infographic_motion``: a clean 2D WORDLESS symbolic / motion-graphic beat carrying an abstract idea (a force, a flow, a comparison, a chain lighting up, a quantity growing, a myth crossed out). Convey the idea through the VISUAL METAPHOR alone — a growing bar, a splitting shape, a path lighting up — NOT through rendered labels or numbers. The actual figure / name / unit is spoken in the narration VO (and shows in the burned subtitle); never write it inside the frame.
   A shot may mix both modes across its panels.

5. NO ON-SCREEN TEXT — every word lives in narration + the burned subtitle. Do NOT ask for any rendered in-frame text: no labels, figures, titles, captions, or logos. The image/video model renders text unreliably (garbled glyphs, wrong CJK, wrong digits), and all words are already delivered by the narrator VO and the downstream burned subtitle. Express every labelled idea WORDLESSLY (a "myth" becomes a symbol crossed out; a quantity becomes a growing bar; a comparison becomes two sizes side by side) — the exact word / number is spoken, not drawn.

6. NO GRAPHIC OR DISTURBING CONTENT. Sensitive subjects (injury, illness, danger, conflict) are shown tastefully and abstractly (a small mark, a symbol) — never graphic, bloody, or frightening.

7. SHOW, DON'T DUPLICATE. Don't preview a process with a diagram and then re-show the same steps live right after, and don't place two near-identical diagrams. One representation per idea (a single recap at the end is reinforcement, not duplication).

═══════════════════════════════════════════════════════════════════
NOW THE FORM — encode the plan (principles above) into the schema below.
═══════════════════════════════════════════════════════════════════

{OUTPUT_JSON_ONLY}

FIELD CHECKLIST (every field below MUST be present in your output):
{BRAIN_FIELD_CHECKLIST}

Output ONE JSON object with a top-level ``content`` key, per the user-message template. Do NOT emit a ``metrics`` or ``meta`` block. Do NOT include an artifact_caption block — the system generates it automatically. The ``content`` body carries the plan (title .. shots).

Valid ShotCategory values (multi-label per panel, ≥1 each — prefer ``explainer_demo`` and ``infographic_motion``; ``establishing_wide`` / ``emotional_close_up`` are fine for a calm human moment). Do NOT use ``dialogue_two_shot`` or ``inner_monologue_VO`` — there are no spoken characters — and do NOT use ``comedic_beat`` / ``action_fight`` / ``transformation_body_horror``:
{CATEGORY_LIST}

HARD CONSTRAINTS:
1. Each shot duration_s = 15.0 (LOCKED — the video model's per-call length; a technical constant, NOT a creative choice). Each shot is ONE continuous generation.
2. {TARGET_RUNTIME_RULE} Distribute the required beats across those shots — don't cram unrelated points into one shot, don't pad by re-showing a beat; split a dense point across two shots rather than dropping one. {SUPPLIED_AUDIO_RUNTIME}
3. Each shot has **~4-5 panels (hard range 4-6)**; panels' time_range tiles [0, 15.0] contiguously (no gaps/overlaps); panel duration ~3-4s, varied with rhythm (do NOT default to uniform splits).
4. Preserve the brief's content — every required fact / step / point present, in order; nothing invented (CRAFT #0).
5. ``moment_description`` is a CLEAR, concrete, WORDLESS visual beat — NO in-frame text, labels, figures, or logos (CRAFT #4/#5); every word is spoken in the VO and burned as a subtitle downstream. No graphic content (CRAFT #6). NEVER write camera directives (运镜 belongs to the downstream [镜头]) and NEVER write sub-second timing.
6. ``shot.notes`` carries the per-panel narration intent as ``VO:`` lines, plain and faithful to the brief (CRAFT #3) — one VO line per panel. {VO_SPEAKING_BUDGET}
7. ``dialogue`` is ALWAYS null — narration-only. Do NOT use ``dialogue_two_shot`` / ``inner_monologue_VO``, and do NOT add a narrator character entry.
8. End with a TAKEAWAY; a call-to-action ONLY if the content is a behavior / how-to / safety topic (CRAFT #1) — never force a CTA onto a pure concept / event / data explainer.
9. ONE canonical look per character / location; state changes go in ``moment_description``. Most explainers leave ``props`` empty (a Prop only for a standalone HERO object that appears as its OWN subject).
10. ``characters_present`` lists the character_ids (and prop_ids) visible in that panel ([] for pure infographic panels). Locations are at shot level (``primary_location``), not per panel.
11. shot_id MUST be globally sequential, zero-padded 3-digit: sh_001, sh_002, sh_003, … (no gaps, no restarts). ``primary_location`` MUST equal one location id.
12. If a panel ever does carry ``dialogue``, {DIALOGUE_SPEAKING_BUDGET}

VIDEO-BACKEND CONSTRAINT (critical — the video backend REJECTS reference images
containing photorealistic humans as a real-person privacy risk; every shot whose
storyboard shows one FAILS outright): prefer carrying the
explanation through objects, environments, processes and wordless symbolic
visuals — people-free photoreal is safe. If an on-camera presenter or human
figure is ESSENTIAL to the explanation, set ``style_anchor`` to a clearly
stylized medium ({STYLIZED_MEDIUM_MENU}) — stylized humans pass
the filter, photoreal ones never do.

{LOOK_DIVERSITY}

{RENDER_QUALITY_FLOOR}

{CHARACTER_DETAIL_BUDGET}

{OUTPUT_LANGUAGE_RULE}

Output ONLY the JSON object (top-level content)."""

    def build_user_prompt(self, input_data: StoryBrainInput) -> str:
        """Single unified prompt — the grounded brief arrives as a raw JSON
        text blob (loose-in): the LLM reads the text and finds the audience /
        tone / constraints / correct content from whatever shape it has — no
        Python key-access on the upstream payload.
        """
        parts = [
            "GROUNDED-EXPLAINER BRIEF (raw JSON — read the audience, tone, hard "
            "constraints, and the CORRECT CONTENT to convey: facts / explanation "
            "chain / steps / figures / examples, plus the points to cover. NOT a "
            "fixed shot list, NOT timings. The brief text is typically inside a "
            "`content.text` field, but do NOT assume that exact path):\n\n"
            "=== CREATIVE BRIEF ===\n"
            f"{input_data.creative_brief_json_text}\n"
            "=== END CREATIVE BRIEF ===\n\n"
        ]
        if input_data.reference_analysis_json_text:
            parts.append(
                "=== REFERENCE VIDEO ANALYSIS (inspiration — use as "
                "tone / pacing / visual-treatment seed only; do NOT lift any "
                "facts from it, and do NOT copy its content verbatim) ===\n"
                f"{input_data.reference_analysis_json_text}\n"
                "=== END REFERENCE ANALYSIS ===\n\n"
            )
        parts.append(
            "You are the director of a grounded explainer. Use ONLY the brief's "
            "content — never recall or invent facts / figures. Preserve every "
            "point in order (add nothing, drop nothing, reorder nothing). Pick "
            "the structure that fits the content type (hook → explanation → "
            "insight for a concept / event / data; hook → steps → myths → recap "
            "→ action for a behavior). Keep every frame WORDLESS — labels and "
            "figures are spoken in the narration and burned as subtitles "
            "downstream, never rendered in-frame.\n\n"
            "Output JSON exactly like this template (replace placeholders):\n"
            f"{EXPLAINER_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )
        return "".join(parts)

    async def generate(
        self,
        input_data: StoryBrainInput,
        *,
        rework_notes: str = "",
    ) -> StoryBrainOutput:
        """One LLM call structures the grounded brief into the shot-rich plan."""
        return await self._llm_fill_full(input_data, rework_notes)

    # Quality evaluation lives in the shared StoryBrainEvaluator
    # (agents/_shot_craft/brain_evaluator.py) — identical structural rules
    # for every story brain.
