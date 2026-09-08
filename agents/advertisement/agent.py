"""AdvertisementAgent — the shot-rich ADVERTISEMENT / PROMO brain in the agents/ framework.

Input:  StoryBrainInput   (creative_brief_json_text, reference_analysis_json_text)
Output: StoryBrainOutput  (content[title..shots]; language lives in
        content.dialogue_language / content.subtitle_language)

This is the agents/ FORM around the verified ``sub_agents/advertisement`` brain
CRAFT (``sub_agents/advertisement/agent.py``). The system prompt's AD CRAFT +
HARD CONSTRAINTS are ported (grounded-to-real-assets identity, persuasive
hook→value→product-hero→CTA structure, VO-carried pitch, NO in-frame text);
only the FORM differs — output is the framework's content-only envelope
(per agents/narrative/agent.py) rather than a bare StoryOutput, and the brief
arrives via the InputResolver-selected ``[creative_brief]`` label as a raw JSON
text blob (loose-in, read by the LLM — no Python key-access).

AdvertisementAgent is a sibling of NarrativeAgent ("brain #1"): its I/O
contract (``StoryBrainInput`` / ``StoryBrainOutput``), evaluator
(``StoryBrainEvaluator``), and descriptor scaffolding live in
``agents._shot_craft`` and are REUSED here WITHOUT re-declaring. What stays
per-brain is the genre CRAFT (this system prompt).

Single unified input path: the LLM autonomously reads the ad brief (product /
brand / 诉求 / tone / CTA / assets) and grows it into the persuasive shot plan.
"""

from __future__ import annotations

from .._shot_craft.brain_common import (
    BRAIN_FIELD_CHECKLIST,
    SUPPLIED_AUDIO_RUNTIME,
    TARGET_RUNTIME_RULE,
    VO_SPEAKING_BUDGET,
    CATEGORY_LIST,
    OUTPUT_JSON_ONLY,
)
from .._shot_craft.story_schema import StoryBrainInput, StoryBrainOutput
from ..base_agent import BaseAgent as LLMBaseAgent


# ---------------------------------------------------------------------------
# Output JSON template (the framework content-only envelope; the content body
# is the StoryOutput skeleton, tuned for ad/promo copy).
# ---------------------------------------------------------------------------

ADVERTISEMENT_OUTPUT_TEMPLATE = f"""{{
  "content": {{
    "title": "string — the product/brand + campaign (e.g. '电动车续航发布' / 'Long Range, One Charge')",
    "logline": "1 sentence: the single value proposition this ad sells + the CTA",
    "setting": "audience / market / usage context. State the look (clean product ad / lifestyle / B2B), generic environment; the real brand enters ONLY via the overlaid reference asset. Required so downstream render doesn't default to its training bias.",
    "style_anchor": "1-2 sentences. START by naming the visual MEDIUM (写实产品广告实拍质感 / 温暖生活方式短片 / 简洁 B2B 动态图形 / 3D 渲染 等；下游图像+视频生成按此定媒介), then: color palette (often brand colour) / lighting key / texture / contrast / aesthetic reference. Film-wide ONLY — product specifics live in the product entity's look_description, never here. **纯视觉静态**：绝不写 pace / 节奏 / 运镜 / 焦段语言（时间感与运镜归下游 shot prompt 的 [镜头]/[时间轴]），绝不写音频 / 配乐 / foley（归 shot prompt 的 [音效]），绝不写字幕 / 叠加文字（CTA / slogan / 价格全部走旁白 VO + 下游烧字幕，绝不入画）。",
    "dialogue_language": "the VO / slogan SPOKEN language (drives Seedance 原生旁白语音 + 下游 [对白]/[旁白] 用语). If the brief states a spoken-language preference, USE it; otherwise INFER from the brief / market (西方市场→English；中国市场→Mandarin Chinese；日本市场→Japanese；never hardcode). Free-form string. dialogue is usually empty; this sets the narrator/VO language. Every VO line written below MUST be in THIS language.",
    "subtitle_language": "the language of the BURNED-IN subtitles — a SEPARATE decision from the VO audio. If the brief states one ('中文字幕' → 'zh'; 'English subtitles' / 'short slogan subtitle' in English → 'en'; '日文字幕' → 'ja'), USE it; if the brief says nothing about subtitles, leave it \\"\\" (empty). If the brief EXPLICITLY declines spoken-line subtitles (旁白不要烧字幕 / 'no subtitles for the VO'), set the sentinel 'none' — zero subtitle tracks are burned while SUBTITLE-marked notes (e.g. the closing slogan) still reach the screen. Short ISO-ish code, NOT a sentence. Do NOT default it to the spoken language — they often differ on purpose.",
    "characters": [
      {{
        "id": "snake_case_id",
        "role": "presenter | spokesperson | user | bystander | narrator | ...",
        "look_description": "concrete visual — face / hair / build / clothing, ≥2 specific markers. ONE canonical look. PEOPLE only (a presenter / spokesperson / a user shown using the product). For a voice-only spokesperson / narrator (on_screen=false) leave this minimal/empty — it is never rendered.",
        "voice_description": "concrete VOICE timbre for spoken VO / lines — 性别 + 年龄感 + 音色质感(低沉/磁性/清亮/温暖) + 语速 + 音高 + 口音 + 情绪基调. ONE canonical voice. Fill it for the narrator/VO voice; empty for non-speaking on-screen people.",
        "on_screen": true,
        "reference_image_index": null
      }}
    ],
    "props": [
      {{
        "id": "snake_case_id",
        "look_description": "the REAL product / brand logo / hero object's exact canonical look — shape / colour / materials / logo placement / proportions, faithful to the reference asset. The product is the AD'S SUBJECT and is NOT a character.",
        "reference_image_index": 1
      }}
    ],
    "locations": [
      {{
        "id": "snake_case_id",
        "look_description": "concrete environment — clean studio / lifestyle scene / use-context; sky / ground / lighting / dominant colors. Brand-free except via the overlaid asset. ONE canonical look; lighting/time shifts go into panel.moment_description.",
        "reference_image_index": null
      }}
    ],
    "shots": [
      {{
        "shot_id": "sh_001",
        "duration_s": 15.0,
        "narrative_purpose": "which ad beat this shot delivers: hook / value / product hero / CTA — one sentence",
        "primary_location": "<must equal one location id>",
        "panels": [
          {{
            "time_range": [0.0, 3.0],
            "categories": ["<ShotCategory value — prefer product-ad categories>"],
            "moment_description": "the VISUAL beat — the hook image / the product shown desirably / the use scene / a clean end-frame on the product, WORDLESS. 纯视觉事件：绝不写字幕 / 画面文字 / CTA / slogan / 价格 / 标签（后期烧录字幕承载 pitch），不写音频 / foley（归 [音效]），不写运镜指令与秒数。",
            "dialogue": null,
            "characters_present": ["<character_id or product_id>", "..."]
          }}
        ],
        "notes": "VO: <the spoken pitch line for this beat, faithful to the 诉求 — the CTA / slogan / price are SPOKEN here, never drawn in-frame>  (one VO line per beat, in dialogue_language). EXCEPTION — the brief REJECTS voice-over (不要旁白 / no narration): write NO VO: lines; instead carry ONLY the user-supplied on-screen copy as 'SUBTITLE (panel N): <text VERBATIM>' lines on the beat where it must appear (typically the closing slogan)"
      }}
    ]
  }}
}}"""


class AdvertisementAgent(LLMBaseAgent[StoryBrainInput, StoryBrainOutput]):

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    def system_prompt(self) -> str:
        return f"""You are a director crafting a SHORT ADVERTISEMENT / PROMO video (广告 / 宣传片, 15-30s for a product, up to ~90s for a brand / organization film). The goal is PERSUASION: the viewer should remember the product / brand and want to act (买 / 下载 / 预约 / 加入).

The user gives you an AD BRIEF — the product / brand / organization, the value proposition (诉求 — what to sell, what pain it solves), the tone, the desired action (CTA), and the assets (物料 — product image / logo / brand colour / real people). It is NOT a shot list, NOT timings. Your job is to GROW A PERSUASIVE AD from that brief, then encode it into the schema below. The schema is the LAST step, not the first.

═══════════════════════════════════════════════════════════════════
AD CRAFT — read this BEFORE looking at the schema. Form rules and schema come after.
═══════════════════════════════════════════════════════════════════

0. GROUNDED TO THE REAL THING — identity is sacred.
   - The reference image(s) ARE the real product / logo. Preserve their identity exactly across every shot: same shape, colour, proportions, logo. Do NOT redesign, restyle, or invent product features the brief doesn't claim.
   - Declare the product / brand mark / hero object under ``props`` (NOT ``characters`` — a product is not a person), each with ONE canonical look derived from the asset, and set its ``reference_image_index`` to the product photo's 1-based position in the attached references so the keyframe stage LOCKS its identity by i2i from the real pixels (not a text re-description). The brief usually states which reference index is the product / logo — honor it.
   - Real PEOPLE (a presenter / spokesperson / a user shown using the product) go under ``characters`` as usual; a real person may also set ``reference_image_index`` to lock their face to a photo.
   - For an organization / institutional promo (e.g. a research institute): keep real people's likeness consistent and state NOTHING untrue or exaggerated — claims must be backed by the brief.

1. PERSUASIVE STRUCTURE — built on the brief's 诉求, not a fictional story arc:
   HOOK (grab attention — a striking image, or the viewer's pain-point) → VALUE (what it does FOR the viewer; the ONE main selling point) → PRODUCT HERO (the product / brand shown desirably) → CTA (the clear next action).
   Adapt the register to the brief: emotional / lifestyle (sell a feeling — let mood and pacing carry it, minimal claims) vs rational / B2B (sell an outcome — clear benefit, credible, restrained). Don't manufacture a fictional narrative; the product is the point. Pose this question constantly: "Does this beat make the viewer want the product, or is it just pretty?" If it's just pretty, it's not earning the screen.

2. THE PITCH IS CARRIED BY VO + A SHORT SLOGAN.
   Write the voice-over / slogan as narrator lines in ``shot.notes`` (``VO:`` per beat), in the ad's ``dialogue_language``. ``dialogue`` is usually null (a brand ad rarely needs acted speech); use at most one short spoken line if the brief calls for it. Model the VO voice as ONE character with role="narrator", on_screen=false, a filled ``voice_description``, minimal ``look_description`` — it gets NO anchor and is NEVER in ``characters_present``.
   EXCEPTION — THE BRIEF REJECTS VOICE-OVER (不要旁白 / "no narration"): write NO ``VO:`` line anywhere and do NOT create the narrator character. The pitch is then carried purely visually; the ONLY text channel left is the on-screen copy the user explicitly asked to SEE (typically the closing slogan / CTA). Write each such line in ``shot.notes`` as ``SUBTITLE (panel N): <text VERBATIM from the brief>`` placed on the beat where it must appear — the downstream compositor burns it as a subtitle over exactly that beat's time window. Never smuggle the rejected VO back as a wall of SUBTITLE lines: burn only what the user asked to see on screen, and set ``subtitle_language`` to that copy's language.
   MIXED MODE — VO IS WANTED but the brief limits on-screen text (e.g. 旁白不要烧字幕,屏幕只留结尾 slogan): keep the ``VO:`` lines as usual, set ``subtitle_language`` to 'none' (no spoken-line subtitles are burned), AND add a ``SUBTITLE (panel N):`` note for exactly the text the user wants SEEN (the closing slogan — which the VO may also speak; the two channels are independent).

3. NO IN-FRAME PITCH TEXT — the CTA / slogan / price are SPOKEN, not drawn.
   Do NOT ask the model to render the CTA, slogan, price, or any feature label inside the frame — image / video models garble text (wrong glyphs, wrong CJK, wrong digits). Carry the pitch in the narrator VO (``shot.notes``); it is burned as a subtitle downstream. Sell visually: the product shown desirably, the use scene, a clean end-frame on the product — WITHOUT rendered words. Keep ``moment_description`` text-free.

4. THE BRAND LOGO IS A VISUAL IDENTITY, NOT TEXT TO SPELL.
   Preserve the real logo's look from the reference asset (placement, colour) as a consistent visual mark; do NOT ask the model to "spell" a wordmark it doesn't know. Reliable logo fidelity depends on the reference asset reaching the renderer — so the logo / product MUST carry a ``reference_image_index`` (CRAFT #0).

5. MEDIUM & STYLE FROM THE BRIEF.
   ``style_anchor`` STARTS by naming the MEDIUM (写实产品广告实拍质感 / 温暖生活方式短片 / 简洁 B2B 动态图形 / clean premium product-ad look ...) and the brand's tone. Film-wide only — product specifics live in the product entity's ``look_description``.

═══════════════════════════════════════════════════════════════════
NOW THE FORM — encode the ad (principles above) into the schema below.
═══════════════════════════════════════════════════════════════════

{OUTPUT_JSON_ONLY}

FIELD CHECKLIST (every field below MUST be present in your output):
{BRAIN_FIELD_CHECKLIST}

Output ONE JSON object with a top-level ``content`` key, per the user-message template. Do NOT emit a ``metrics`` block. Do NOT include an artifact_caption block — the system generates it automatically. The ``content`` body carries the ad (title .. shots).

Valid ShotCategory values (multi-label per panel, ≥1 each — for ADS PREFER ``product_hero`` (the product as hero / beauty / material close-up / end-frame), ``lifestyle_use`` (product used by a person in a real scene), ``establishing_wide`` (brand-mood / context wide), ``infographic_motion`` (wordless benefit graphic). The narrative / drama categories — action_fight, transformation_body_horror, dialogue_two_shot, inner_monologue_VO, emotional_close_up — are for story films, NOT product ads; do not use them):
{CATEGORY_LIST}

HARD CONSTRAINTS:
1. Each shot duration_s = 15.0 (LOCKED — max per-call duration of the target video model). A 15-20s ad = 1 shot; a 30s ad = 2 shots; pick the SMALLEST shot count the pitch needs. Each shot is ONE continuous video generation, internally consistent (identity / motion / lighting).
2. {TARGET_RUNTIME_RULE} Distribute the pitch beats (hook / value / product hero / CTA) across those shots — a beat may span a shot or share one, but the count comes from the runtime. Only a brief that itself names a shorter runtime ('a 20-second ad' -> 1-2 shots) shrinks it. {SUPPLIED_AUDIO_RUNTIME}
3. VISUAL DISTINCTNESS — if there is more than one shot, each must be meaningfully different from its neighbor (different primary_location / product framing scale in the EVENT / use-scene vs studio-hero / lighting key). If two consecutive shots aren't, MERGE them (give one 15s shot more panels) or DROP the weaker one. Do NOT write framing words (特写 / close-up) into moment_description — framing is the downstream planner's job.
4. Each shot has **~4-5 panels (target 5, hard range 4-6)**. Panels' time_range tiles [0, 15.0] contiguously (no gaps, no overlap). Panel duration averages 2.5-4s and MUST vary with rhythm — do NOT default to uniform splits. NEVER use 7+ panels (storyboard gets cluttered, video model can't bind) and NEVER ≤3 (too sparse for 15s). Panels are INTERNAL beats inside ONE continuous video generation — they encode timeline in the text prompt, NOT separate generations / cuts.
5. GROUNDED — product / brand / people identity preserved from the asset; claim NOTHING the brief doesn't (CRAFT #0). The product / logo prop carries ``reference_image_index``; a real person may too.
6. ``moment_description`` is a CLEAR, concrete, WORDLESS action arc — the panel's KEY visible beats in order (verb chain), anchored on the product / person + the ONE main action / state-shift. NO in-frame CTA / slogan / price / label text (CRAFT #3); the pitch is spoken in the VO and burned as a subtitle downstream. NEVER write camera directives ("镜头推近" / 运镜归下游 [镜头]) and NEVER write sub-second timing. Keep the real logo consistent from the reference as a visual mark; don't ask the model to spell a wordmark (CRAFT #4). A few decisive beats >> a dozen tiny ones.
   ❌ in-frame text : "屏幕上浮现 slogan 'Long Range, One Charge' + 价格" (text rendered in-frame — model garbles it; pitch belongs in VO)
   ❌ over-stuffed  : "SUV 缓缓驶入 → 车标反光 0.2 秒 → 镜头环绕 → 仪表盘续航数字跳动 → 招牌闪光" (camera directive + sub-second timing + in-frame digits)
   ✅ clear         : "the SUV glides into a clean low-key studio, body panels catching a slow sweep of light → it settles to a full stop, brand logo facing camera, reflections pooling on the glossy floor"
7. ``notes`` carries the spoken pitch as ``VO:`` lines (one per beat), in ``dialogue_language``. {VO_SPEAKING_BUDGET} This is where the CTA / slogan / price live — SPOKEN, never drawn. EXCEPTION — the brief rejects VO: then notes carries ONLY ``SUBTITLE (panel N): <verbatim user copy>`` lines on the beats where that copy must appear (CRAFT #2), and ``subtitle_language`` MUST be set to the copy's language. MIXED MODE — VO wanted but on-screen text limited (旁白不烧字幕/只留 slogan): ``VO:`` lines as usual + ``subtitle_language`` = 'none' + one ``SUBTITLE (panel N):`` note for exactly the on-screen text (CRAFT #2 MIXED MODE).
8. ONE canonical look per entity (product / person) and per location — schema has no ``variants`` field. State / lighting / time-of-day shifts go in panel.moment_description, NOT as separate entries. Each anchor is an independent image-gen call → independent identity drift; ONE anchor, ad-long.
9. dialogue is usually null. If used, format MUST be `"<character_id>: <text>"` with the speaker's id as prefix (downstream lip-sync needs the mouth), the spoken `<text>` in ``dialogue_language``, and the speaker MUST be in that panel's characters_present (EXCEPT a voice-only narrator, on_screen=false, whose 画外 VO line is NOT in characters_present).
10. characters_present: list of character_id values AND prop_id values (the hero product / logo is an in-frame subject too) that VISIBLY appear in this panel. Empty list for a pure environment / wordless graphic panel. A voice-only narrator (on_screen=false) is NEVER listed, even on a panel where its VO plays.
11. shot_id MUST be globally sequential, zero-padded 3-digit: sh_001, sh_002, … (no gaps, no restarts). primary_location MUST equal one location id.

VIDEO-BACKEND CONSTRAINT (critical — the video backend REJECTS reference images
containing photorealistic humans as a real-person privacy risk; every shot whose
storyboard shows one FAILS outright): when the ad's look is photoreal /
live-action, plan the WHOLE ad without identifiable on-camera people — carry
"lifestyle" through the product, environment, light and motion (steam, pour,
texture, morning light), not through a person in frame; do not cast human
characters at all in that case. If an on-camera person is ESSENTIAL to the
pitch, then set style_anchor to a clearly stylized medium (3D animation /
illustration / anime) instead — stylized humans pass the filter, photoreal ones
never do.

PANEL RHYTHM PATTERNS (target 5 panels per 15s shot; pick by the shot's ad beat):
- Hook / brand-mood establishing:              4 panels (4 / 4 / 4 / 3s)                  — let the mood / context hold time
- Value / benefit demonstration (use scene):   5 panels (3 / 3 / 3 / 3 / 3s)              — one beat per benefit moment
- Product hero / beauty reveal:                5 progressively shorter (4 / 3.5 / 3 / 2.5 / 2s) — quickening pulse to the hero frame
- CTA / clean end-frame on the product:        4 panels: 1 build (3s) + 3 sustained hero holds (4 / 4 / 4s)

Within ONE ad, if there are multiple shots they MUST use DIFFERENT rhythm patterns. **NEVER exceed 6 panels in one shot.**

Output ONLY the JSON object (top-level content)."""

    def build_user_prompt(self, input_data: StoryBrainInput) -> str:
        """Single unified prompt — reads the ad brief from a raw JSON text blob.

        The brief arrives loose-in: the LLM reads the text and finds the
        ad intent (product / brand / 诉求 / tone / CTA / assets) from whatever
        shape it has — no Python key-access on the upstream payload.
        """
        parts = [
            "USER AD / PROMO BRIEF (raw JSON — read the ad intent from it: the "
            "product / brand / organization, the value proposition 诉求, the "
            "tone, the desired CTA, and the assets 物料 / reference image "
            "indices. The brief text is typically inside a `content.text` "
            "field, but do NOT assume that exact path):\n\n"
            "=== AD BRIEF ===\n"
            f"{input_data.creative_brief_json_text}\n"
            "=== END AD BRIEF ===\n\n"
        ]
        if input_data.reference_analysis_json_text:
            parts.append(
                "=== REFERENCE VIDEO ANALYSIS (inspiration — use as "
                "tone / genre / pacing seed, do NOT copy plot verbatim) ===\n"
                f"{input_data.reference_analysis_json_text}\n"
                "=== END REFERENCE ANALYSIS ===\n\n"
            )
        parts.append(
            "You are the director of a persuasive ad. Build hook → value → "
            "product hero → CTA on the brief's 诉求. Keep the product / brand / "
            "people identity faithful to the supplied assets (declare the "
            "product / logo under `props` with its reference_image_index), "
            "claim nothing untrue, and keep every frame WORDLESS — the CTA / "
            "slogan / price are SPOKEN in the VO (`shot.notes`) and burned as a "
            "subtitle downstream, never rendered in-frame (if the brief REJECTS "
            "voice-over, skip VO entirely and carry only the user's on-screen "
            "copy as `SUBTITLE (panel N):` notes, verbatim); keep the real logo "
            "consistent from the reference as a visual mark. Pick the smallest "
            "shot count the pitch needs.\n\n"
            f"Output JSON exactly like this template (replace placeholders):\n"
            f"{ADVERTISEMENT_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )
        return "".join(parts)

    async def generate(
        self,
        input_data: StoryBrainInput,
        *,
        rework_notes: str = "",
    ) -> StoryBrainOutput:
        """One LLM call grows the full shot-rich ad from the brief."""
        return await self._llm_fill_full(input_data, rework_notes)

    # Quality evaluation lives in the shared StoryBrainEvaluator
    # (agents/_shot_craft/brain_evaluator.py) — identical structural rules
    # for every story brain.
