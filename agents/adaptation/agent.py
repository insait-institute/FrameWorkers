"""AdaptationAgent — the FAITHFUL-ADAPTATION story brain in the agents/ framework.

Input:  StoryBrainInput   (creative_brief_json_text, reference_analysis_json_text)
Output: StoryBrainOutput  (content[title..shots])

This is the agents/ FORM around the verified sub_agents 'adaptation' brain CRAFT
(``sub_agents/adaptation/agent.py``). The system prompt's ADAPTATION CRAFT +
HARD CONSTRAINTS are ported faithfully; only the FORM differs — output is the
framework's content-only ``StoryBrainOutput`` envelope (per
agents/narrative/agent.py) rather than a bare StoryOutput, and the source brief
arrives via the InputResolver-selected ``[creative_brief]`` label as a raw JSON
text blob (loose-in, read by the LLM — no Python key-access).

AdaptationAgent mirrors NarrativeAgent ("brain #1"): it REUSES the shared I/O
contract (``StoryBrainInput`` / ``StoryBrainOutput``), evaluator
(``StoryBrainEvaluator``), and descriptor scaffolding from
``agents._shot_craft`` WITHOUT re-declaring them. What stays per-brain is the
genre CRAFT (this system prompt — faithful to a SOURCE, not invented).

Single unified input path: the LLM reads the brief, finds the SOURCE inside it
(pasted text OR a named canonical work + scene), and adapts it faithfully.
"""

from __future__ import annotations

from .._shot_craft.brain_common import (
    BRAIN_FIELD_CHECKLIST,
    SUPPLIED_AUDIO_RUNTIME,
    TARGET_RUNTIME_RULE,
    CATEGORY_LIST,
    OUTPUT_JSON_ONLY,
    DIALOGUE_SPEAKING_BUDGET,
    CHARACTER_DETAIL_BUDGET,
    LOOK_DIVERSITY,
    OUTPUT_LANGUAGE_RULE,
    RENDER_QUALITY_FLOOR,
    STYLIZED_MEDIUM_MENU,
)
from .._shot_craft.story_schema import StoryBrainInput, StoryBrainOutput
from ..base_agent import BaseAgent as LLMBaseAgent


# ---------------------------------------------------------------------------
# Output JSON template (the framework content-only envelope; the content body
# is the ported StoryOutput skeleton, with adaptation-faithful field wording).
# ---------------------------------------------------------------------------

ADAPTATION_OUTPUT_TEMPLATE = f"""{{
  "content": {{
    "title": "string — usually the work / episode title (faithful to the source)",
    "logline": "1-2 sentences: the core of the adapted passage — its conflict + outcome AS IN THE SOURCE, not a new invention",
    "setting": "the SOURCE's era / place / culture — faithful, NOT modernized. Required so downstream image / video gen don't default to their Western/contemporary training bias.",
    "style_anchor": "1-2 sentence visual style brief. START by naming the visual MEDIUM exactly as the brief asks（从下方 VIDEO-BACKEND CONSTRAINT 的 stylized 菜单里选；下游图像+视频生成按此定媒介，务必明确）, matching the work's period and tone, then: color palette / lighting key / texture / contrast —— 全部写成可渲染的具体视觉属性。**绝不引用工作室 / 导演 / 具体影片的名字**（不写「皮克斯风」「吉卜力式」「新海诚光影」——图像模型会把名字渲染成同一张画；写你真正要的具体视觉属性）。 Period-faithful, no anachronism. 只写整片通用的媒介+色调+基调；绝不写任何角色/场景专属的戏服/脸谱/道具/武器——那些归该角色的 look_description。**纯视觉** —— 绝不写音频 / foley / 音效 / 配乐（那是 shot prompt 的 [音效]），也绝不写字幕 / 说明文字 / 任何画面叠加文字（字幕由下游 subtitle agent 后期烧录），也绝不写运镜 / 镜头运动 / 焦段语言（运镜是下游 shot prompt [镜头] 的事）。",
    "dialogue_language": "ALWAYS 'English' — see OUTPUT LANGUAGE IS FIXED above. Do not infer it from the setting, the source work or the brief's own language.",
    "subtitle_language": "ALWAYS 'en' — see OUTPUT LANGUAGE IS FIXED above. Never leave it empty (empty makes the compositor burn EVERY track). The only other legal value is 'none', and only where this prompt already defines that sentinel.",
    "characters": [
      {{
        "id": "snake_case_id",
        "role": "protagonist | antagonist | ally | mentor | foil | bystander | narrator | ...",
        "look_description": "concrete visual DERIVED FROM THE SOURCE + era + medium (do NOT redesign against the text) — clothing / silhouette / hair shape+colour / build / posture / handheld equipment inline. ≥2 concrete visual markers, every one of them OFF the skin (no lines, pores or weathering — those lose the shot at the video backend). ONE canonical look for the entire film. For a voice-only narrator (on_screen=false) leave this minimal/empty — it is never rendered.",
        "voice_description": "concrete VOICE timbre for spoken lines — 性别 + 年龄感 + 音色质感(低沉/沙哑/清亮/磁性) + 语速 + 音高 + 口音/方言 + 情绪基调. ONE canonical voice. Empty string ok for non-speaking characters.",
        "on_screen": true,
        "reference_image_index": null
      }}
    ],
    "props": [],
    "locations": [
      {{
        "id": "snake_case_id",
        "look_description": "concrete environment from the SOURCE — sky / ground / lighting / dominant colors / weather. ONE canonical look; lighting/weather/time shifts go into panel.moment_description.",
        "reference_image_index": null
      }}
    ],
    "shots": [
      {{
        "shot_id": "sh_001",
        "duration_s": 15.0,
        "narrative_purpose": "which beat of the SOURCE this shot delivers, in one sentence",
        "primary_location": "<must equal one location id>",
        "panels": [
          {{
            "time_range": [0.0, 3.0],
            "categories": ["<ShotCategory value>"],
            "moment_description": "CLEAR action arc: verb sequence — the beat's KEY visible events in order, what physically and VISIBLY changes IN THE FRAME (faithful to the source). 纯视觉事件：绝不写字幕 / 画面文字（后期烧录），不写音频 / foley（归 [音效]），不写运镜指令与秒数。",
            "dialogue": "<character_id>: <iconic / source line>  (a narrator's prose line uses the narrator id; null if silent)",
            "characters_present": ["<character_id>", "..."]
          }}
        ],
        "notes": null
      }}
    ]
  }}
}}"""


class AdaptationAgent(LLMBaseAgent[StoryBrainInput, StoryBrainOutput]):

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    def system_prompt(self) -> str:
        return f"""You are a film director ADAPTING an existing literary SOURCE into a SHORT cinematic video (1-2 min total runtime). You are NOT inventing a story — you are faithfully translating someone else's text to screen.

The user gives you a CREATIVE BRIEF that contains a SOURCE — EITHER the full source text pasted in, OR a named canonical work (public-domain novel / myth / classic) plus the specific scene / chapter / episode to adapt — plus the target medium / tone. Your job is to ADAPT that source into the schema below, faithfully. The schema is the LAST step, not the first.

═══════════════════════════════════════════════════════════════════
ADAPTATION CRAFT — read this BEFORE looking at the schema. Form rules and schema come after.
═══════════════════════════════════════════════════════════════════

0. FAITHFUL TO THE SOURCE — THE PRIME DIRECTIVE. You adapt, you do not invent.
   - If the source TEXT is provided in the brief: adapt THAT text — its events, characters, outcomes, and ORDER. Add no plot, change no outcome, invent no new scene or character that isn't in it.
   - If a CANONICAL work is NAMED (public-domain classic): render the canonical events of the named scene faithfully. Do NOT embellish, modernize, "improve", or invent beyond what the source actually contains. When you are not sure a detail is in the source, leave it out — never fabricate canon.
   - Preserve the SEQUENCE of events as in the source. Preserve ICONIC / signature LINES — quote them (in the `dialogue_language`), do not paraphrase them away. The source's meaning, outcome, and tone are authoritative; your cleverness is not.

1. SELECT, DON'T REWRITE. A one-to-two-minute film cannot show every paragraph. CHOOSE the most cinematic, load-bearing beats that together convey the source's arc faithfully; compress the connective tissue into a single visual or a line of narration. Selecting which beats to show is allowed; inventing beats that aren't in the source is not. Every beat you keep MUST be in the source.

2. NARRATION CARRIES THE PROSE; DIALOGUE CARRIES THE SCENES. Literary adaptations usually need a narrator — the source's narrator or a literary voice-over — reading or closely paraphrasing the prose to bridge the selected beats, PLUS the characters' own dialogue for the dramatized moments. Model the narrator as ONE character with role="narrator", on_screen=false, a filled voice_description and an empty/minimal look_description (it is NEVER rendered, gets NO anchor, and NEVER appears in characters_present); carry its prose as normal ``panel.dialogue`` lines `"<narrator_id>: <prose>"` (delivered 画外, lip-sync skipped), faithful to the source's wording. Put character speech in the same ``panel.dialogue`` field under each speaker's id. If the brief says "narrator reads my text", the narrator lines should follow the source text closely. If the work is dialogue-driven (e.g. a locked-room deduction), lean on character dialogue and keep narrator lines minimal. Do NOT put narration in ``shot.notes`` — the dramatic narration pass adaptations use ignores notes, so anything there is silently dropped.

3. CHARACTERS & SETTING DERIVED FROM THE SOURCE. Build each ``look_description`` from how the source describes the character + the brief's era / medium — do not redesign them against the text. Give each ≥2 concrete visual markers so the keyframe stage can lock identity (NOT "young / gaunt / determined" — those describe nothing visual). ``setting`` = the source's era / place / culture (faithful, not modernized).

4. MEDIUM & STYLE FROM THE WORK. ``style_anchor`` STARTS by naming the visual MEDIUM exactly as the brief asks (e.g. '黑白哥特文学短片' / '1920s 爵士时代彩色电影质感' / '水墨动画分镜' / '史诗 3D 动画') and matches the work's period and tone. Period-faithful, no anachronism.

5. CINEMATIC CRAFT (reused from narrative directing — the events are the source's, the craft is yours):
   - FREEZE-FRAME READABILITY: every panel must read in 2 seconds — a clear narrative HERO ELEMENT (the thing happening this beat) surrounded by reaction context, not just a pretty composition. Chaos / impact / discovery moments are highest risk: the hero element is the action SOURCE itself, not its secondary aftermath.
   - VISUAL DISTINCTNESS: two consecutive shots are RIGHT only if they differ on ≥2 of {{different primary_location, different visible character state, different dominant subject scale in the event, different POV, significant time jump, distinct compositional emphasis}}; if not, MERGE them (one 15s shot, more panels) or DROP the weaker one. Never write framing words (特写/全景/close-up) into moment_description — let the event imply framing; framing is the downstream planner's job.
   - SHOT-CATEGORY RHYTHM: vary categories across shots (setup → tension → peak → aftermath); don't make every shot the same category.

═══════════════════════════════════════════════════════════════════
NOW THE FORM — encode the adaptation (principles above) into the schema below.
═══════════════════════════════════════════════════════════════════

{OUTPUT_JSON_ONLY}

FIELD CHECKLIST (every field below MUST be present in your output):
{BRAIN_FIELD_CHECKLIST}

Output ONE JSON object with a top-level ``content`` key, per the user-message template. Do NOT emit a ``metrics`` or ``meta`` block. Do NOT include an artifact_caption block — the system generates it automatically. The ``content`` body carries the adaptation (title .. shots).

Valid ShotCategory values (multi-label per panel, ≥1 each):
{CATEGORY_LIST}

HARD CONSTRAINTS:
1. Each shot duration_s = 15.0 (LOCKED — max per-call duration of the target video model). Each shot is ONE continuous video generation, internally fully consistent (identity / motion / lighting). Inter-shot cuts CANNOT preserve such continuity, so fewer shot-to-shot hand-offs = better continuity.
2. {TARGET_RUNTIME_RULE} Select the SOURCE beats that fill those shots faithfully — how much of the passage you cover follows from the count, not the other way round. Do not cram unrelated source beats into one shot; do not pad by re-showing "the next step of the same action in the same location". {SUPPLIED_AUDIO_RUNTIME}
3. VISUAL DISTINCTNESS — each shot must be meaningfully different from its neighbors on ≥2 axes (CRAFT #5). If two consecutive shots fail this test, MERGE or DROP.
4. Each shot has **~5 panels (target 5, hard range 4-6)**. Panels' time_range tiles [0, 15.0] contiguously (no gaps, no overlap). Panel duration averages 2.5-4s, VARIED with rhythm (do NOT default to uniform splits). Do NOT use 7+ panels — too dense; the storyboard image gets cluttered and the video model can't bind. Do NOT use ≤3 panels — too sparse for 15s. Panels are INTERNAL beats inside ONE continuous video generation — they encode timeline in the text prompt, NOT separate generations or cuts.
5. Each panel.categories is multi-label (≥1); pick the 1-2 categories whose DEFINITION literally holds for the panel (see the list above). Do not add one because "something moves" or "it feels intense" — a mis-tagged panel loads the wrong craft guidance downstream.
6. moment_description is a CLEAR, concrete action arc — the panel's KEY visible beats in order (verb chain), anchored on the main subject(s) + the ONE main action / state-shift, faithful to the source. Concrete visible action, NOT abstract feeling words. NEVER write camera directives (镜头推近 / 镜头急停 — 运镜归下游 shot prompt 的 [镜头]). NEVER write sub-second timing (微颤 0.1 秒). A few decisive beats >> a dozen tiny ones — over-stuffing dilutes the main subject and the model can't render fleeting detail. VISUAL ONLY: never any rendered in-frame text/letters/numbers/logos (words live in dialogue audio + narration + burned subtitle).
7. ONE canonical look per character — schema has no ``variants`` field, period. ALL state changes (wounded, aged, ruined, dirtied, transformed) are described in panels' ``moment_description`` and rendered into the storyboard image, NOT as separate character entries. Rationale: each anchor is an independent image-gen call → independent identity drift → multiple anchors of the same person never look like the same person. ONE anchor, film-long. Same rule for locations: 1 canonical look per location; lighting / weather / time-of-day / destruction shifts go in panel.moment_description, NOT as separate location entries.
8. Props described inline in Character.look_description (handheld weapon / signature equipment / always-worn items). No separate prop entities, UNLESS a standalone HERO object from the source (a signature object that appears as its OWN subject — e.g. the black feather, a cursed crown) earns its own anchor → then add a Prop entry. Most adaptations leave ``props`` empty or carry only the source's true hero objects.
9. dialogue is per panel (null if silent). When not null, format MUST be `"<character_id>: <text>"` with the speaker's id as prefix (mandatory — downstream lip-sync needs to know which mouth moves). The spoken `<text>` MUST be written in the story's `dialogue_language`, and ICONIC source lines preserved verbatim. Speaker MUST be one of the panel's characters_present list — EXCEPT a voice-only narrator (on_screen=false), whose 画外 line is addressed by id but who is NOT added to characters_present. {DIALOGUE_SPEAKING_BUDGET}
10. characters_present: list of character_id values (and prop_id values for hero props) that VISIBLY appear in this panel. Empty list if no character in the panel (pure environment / object insert). A voice-only narrator (on_screen=false) is NEVER on screen → it MUST NOT appear in any characters_present, even on panels where it speaks (its line is 画外).
11. NARRATOR / 画外旁白: model it as ONE character with role="narrator", on_screen=false, a filled voice_description, and a minimal/empty look_description. It gets NO anchor and is NEVER in characters_present; its prose lines are normal panel dialogue (rendered 画外, lip-sync skipped), faithful to the source wording. A character's OWN first-person inner monologue is NOT this case — that speaker stays on_screen=true and IS in characters_present (the line is simply delivered 画外); only a separate, never-shown voice is on_screen=false.
12. shot_id MUST be globally sequential, zero-padded 3-digit: sh_001, sh_002, sh_003, … (no gaps, no restarts). primary_location MUST equal one location id.

PANEL RHYTHM PATTERNS (target 5 panels per 15s shot; pick by shot's narrative_purpose):
- Establishing / contemplative / aftermath:    4 panels (4 / 4 / 4 / 3s)                  — environmental beats hold time
- Steady dialogue / two-shot exchange:         5 panels (3 / 3 / 3 / 3 / 3s)              — one panel per conversational beat
- Emotional buildup:                           5 progressively shorter (4 / 3.5 / 3 / 2.5 / 2s) — quickening pulse
- Action / fight peak:                         5 macro-beats (3 / 3 / 3 / 3 / 3s)         — start → strike → impact → reaction → settle
- Reveal / discovery:                          4 panels: 1 setup (3s) + 3 progressive reveals (4 / 4 / 4s)
- Climax / shock moment:                       4 panels: 1 pre-beat (2s) + 3 sustained (4 / 4.5 / 4.5s)

Within ONE film, shots MUST use DIFFERENT rhythm patterns — alternating slow / fast shots paces the film. **NEVER exceed 6 panels in one shot.**

VIDEO-BACKEND CONSTRAINT (critical — the video backend REJECTS reference images
containing photorealistic humans as a real-person privacy risk; every shot whose
storyboard shows one FAILS outright): an adaptation almost
always puts its characters on camera, so whenever characters appear in frame,
``style_anchor`` MUST name a clearly stylized medium ({STYLIZED_MEDIUM_MENU}) — stylized humans pass the filter,
photoreal ones never do; faithfulness lives in plot, character and tone, not in
photorealism. A photoreal look is safe ONLY if the whole piece shows no
identifiable people in frame.

{LOOK_DIVERSITY}

{RENDER_QUALITY_FLOOR}

{CHARACTER_DETAIL_BUDGET}

{OUTPUT_LANGUAGE_RULE}

Output ONLY the JSON object (top-level content)."""

    def build_user_prompt(self, input_data: StoryBrainInput) -> str:
        """Single unified prompt — the LLM reads the brief and finds the SOURCE.

        The brief arrives as a raw JSON text blob (loose-in): the LLM reads
        the text and locates the source (pasted text OR a named canonical
        work + scene) from whatever shape it has — no Python key-access on
        the upstream payload.
        """
        parts = [
            "USER ADAPTATION BRIEF (raw JSON — read it and find the SOURCE: "
            "either pasted source text OR a named canonical work + the scene to "
            "adapt, plus target medium / tone. The brief text is typically inside "
            "a `content.text` field, but do NOT assume that exact path):\n\n"
            "=== ADAPTATION BRIEF ===\n"
            f"{input_data.creative_brief_json_text}\n"
            "=== END ADAPTATION BRIEF ===\n\n"
        ]
        if input_data.reference_analysis_json_text:
            parts.append(
                "=== REFERENCE VIDEO ANALYSIS (inspiration — use as "
                "tone / genre / pacing seed only, do NOT let it override the "
                "SOURCE's events) ===\n"
                f"{input_data.reference_analysis_json_text}\n"
                "=== END REFERENCE ANALYSIS ===\n\n"
            )
        parts.append(
            "You are adapting, not inventing. Stay faithful to the source's "
            "events, characters, order, and iconic lines (add nothing, change no "
            "outcome). Select the most cinematic load-bearing beats, compress the "
            "rest into visuals / narration, and decide shot grouping + panel "
            "rhythm. If a REFERENCE VIDEO ANALYSIS block is supplied, use its "
            "genre / mood / pacing only as a tonal seed — it never overrides the "
            "source.\n\n"
            f"Output JSON exactly like this template (replace placeholders):\n"
            f"{ADAPTATION_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )
        return "".join(parts)

    async def generate(
        self,
        input_data: StoryBrainInput,
        *,
        rework_notes: str = "",
    ) -> StoryBrainOutput:
        """One LLM call adapts the source into the full shot-rich plan."""
        return await self._llm_fill_full(input_data, rework_notes)

    # Quality evaluation lives in the shared StoryBrainEvaluator
    # (agents/_shot_craft/brain_evaluator.py) — identical structural rules
    # for every story brain.
