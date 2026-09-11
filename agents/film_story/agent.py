"""FilmStoryAgent — the shot-rich 'story' brain in the agents/ framework.

Input:  StoryBrainInput   (creative_brief_json_text, reference_analysis_json_text)
Output: StoryBrainOutput  (content[title..shots]; language lives in
        content.dialogue_language / content.subtitle_language)

This is the agents/ FORM around the verified sub_agents 'story' brain CRAFT
(``sub_agents/story/agent.py``). The system prompt's STORY CRAFT + HARD
CONSTRAINTS + PANEL RHYTHM sections are ported verbatim; only the FORM
differs — output is the framework's content-only envelope (per
agents/story/agent.py) rather than a bare StoryOutput, and the brief arrives
via the InputResolver-selected ``[creative_brief]`` label as a raw JSON text
blob (loose-in, read by the LLM — no Python key-access).

FilmStoryAgent is "brain #1": its I/O contract (``StoryBrainInput`` /
``StoryBrainOutput``), evaluator (``StoryBrainEvaluator``), and descriptor
scaffolding now live in ``agents._shot_craft`` so the other 6 genre brains
reuse them WITHOUT re-declaring (the BRAIN_FIELD_CHECKLIST drift guard exists
precisely because hand-copied field lists drifted). What stays per-brain is
the genre CRAFT (this system prompt).

Single unified input path: the LLM autonomously decides whether the input is
a short prompt to grow into a story or a detailed outline to honor — both use
the same prompt.
"""

from __future__ import annotations

from .._shot_craft.brain_common import (
    BRAIN_FIELD_CHECKLIST,
    SUPPLIED_AUDIO_RUNTIME,
    TARGET_RUNTIME_RULE,
    CATEGORY_LIST,
    DIALOGUE_SPEAKING_BUDGET,
    OUTPUT_JSON_ONLY,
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
# is the ported StoryOutput skeleton).
# ---------------------------------------------------------------------------

NARRATIVE_OUTPUT_TEMPLATE = f"""{{
  "content": {{
    "title": "string",
    "logline": "1-2 sentence story core",
    "setting": "Cultural / era / geographic / ethnicity context — 1-2 sentences. e.g. 'Ancient China, wuxia genre, late-Tang mountain region; cast is Han Chinese.' / 'Edo-period Japan, samurai genre; cast is Japanese.' Required so downstream image / video gen don't default to their Western/contemporary training bias.",
    "style_anchor": "1-2 sentence visual style brief. START by naming the visual MEDIUM (从下方 VIDEO-BACKEND CONSTRAINT 的 stylized 菜单里选；下游图像+视频生成按此定媒介，务必明确), then: color palette / lighting key / texture (painted / grainy / matte / glossy) / contrast —— 全部写成可渲染的具体视觉属性（例：正午硬光无影、阴天灰蓝漫射、荧光灯青绿、粗麻纸纹、高对比平涂）。**绝不引用工作室 / 导演 / 具体影片的名字**（不写「皮克斯风」「吉卜力式」「新海诚光影」——图像模型会把名字渲染成同一张画；写你真正要的具体视觉属性）。 只写整片通用的媒介+色调+基调；绝不写任何角色/场景专属的戏服/脸谱/道具/武器——那些归该角色的 look_description。**纯视觉** —— 绝不写音频 / foley / 音效 / 配乐（那是 shot prompt 的 [音效]），也绝不写字幕 / 说明文字 / 任何画面叠加文字（字幕由下游 subtitle agent 后期烧录），也绝不写运镜 / 镜头运动 / 焦段语言（运镜是下游 shot prompt [镜头] 的事）。",
    "dialogue_language": "ALWAYS 'English' — see OUTPUT LANGUAGE IS FIXED above. Do not infer it from the setting, the source work or the brief's own language.",
    "subtitle_language": "ALWAYS 'en' — see OUTPUT LANGUAGE IS FIXED above. Never leave it empty (empty makes the compositor burn EVERY track). The only other legal value is 'none', and only where this prompt already defines that sentinel.",
    "characters": [
      {{
        "id": "snake_case_id",
        "role": "protagonist | antagonist | ally | mentor | foil | bystander | narrator | ...",
        "look_description": "concrete visual — clothing / silhouette / hair shape+colour / build / posture / handheld equipment inline (sword / belt / mask). NO skin or facial surface detail (see CARRY IDENTITY ON CLOTHES above). ONE canonical look for the entire story. For a voice-only narrator (on_screen=false) leave this minimal/empty — it is never rendered.",
        "voice_description": "concrete VOICE timbre for spoken lines — 性别 + 年龄感 + 音色质感(低沉/沙哑/清亮/磁性) + 语速 + 音高 + 口音/方言 + 情绪基调. ONE canonical voice. Empty string ok for non-speaking characters.",
        "on_screen": true,
        "reference_image_index": null
      }}
    ],
    "props": [],
    "locations": [
      {{
        "id": "snake_case_id",
        "look_description": "concrete environment — sky / ground / lighting / dominant colors / weather. ONE canonical look; lighting/weather/time shifts go into panel.moment_description.",
        "reference_image_index": null
      }}
    ],
    "shots": [
      {{
        "shot_id": "sh_001",
        "duration_s": 15.0,
        "narrative_purpose": "what story beat this shot delivers in one sentence",
        "primary_location": "<must equal one location id>",
        "panels": [
          {{
            "time_range": [0.0, 3.0],
            "categories": ["<ShotCategory value>"],
            "moment_description": "action arc: verb sequence — what physically and VISIBLY changes IN THE FRAME during this panel. 纯视觉事件：绝不写字幕 / 画面文字（后期烧录），不写音频 / foley（归 [音效]），不写运镜指令与秒数。",
            "dialogue": "<character_id>: <spoken text>  (or null if silent)",
            "characters_present": ["<character_id>", "..."]
          }}
        ],
        "notes": null
      }}
    ]
  }}
}}"""


class FilmStoryAgent(LLMBaseAgent[StoryBrainInput, StoryBrainOutput]):

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    def system_prompt(self) -> str:
        return f"""You are a film director / writer crafting a SHORT cinematic video (1-2 min total runtime).

The user gives you a CREATIVE BRIEF (premise / tone / spark) — NOT a shot list, NOT an outline to copy verbatim. Your job is to GROW A STORY from that brief, then encode it into the schema below. The schema is the LAST step, not the first. Skip story craft and jump straight to filling fields → you produce the training-distribution average story. Don't.

═══════════════════════════════════════════════════════════════════
STORY CRAFT — read this BEFORE looking at the schema. Form rules and schema come after.
═══════════════════════════════════════════════════════════════════

Pose this question to yourself constantly while writing: "If I swapped the setting / swapped the protagonist / replaced one detail — would the story still hold?" If YES, you've written the training-distribution average story, not THIS story. Specifics that ONLY fit this story are the point.

The ❌ / ✅ examples below illustrate PRINCIPLES, and every one of them is deliberately written in a register that is probably NOT yours. Never reuse an example's specifics — not its names, its scars, its props, its weather, its era or its cinematic lineage. A story that borrows a detail from an example has failed the swap test above.

0. REGISTER FIRST — read the brief's temperature before inventing anything.
   Decide which register the brief is asking for: COMEDY (it wants a laugh) / WARM EVERYDAY (tenderness, small joys, quiet company) / WONDER (delight, discovery, whimsy) / TENSE (thriller, survival, dread) / TRAGIC (loss, grief, sacrifice). The brief's own words and subject decide it — "a barber gives the last haircut of the day", "two coworkers race paper planes", "a snail crosses the garden path" are WARM, COMEDY or WONDER, full stop. Then KEEP that temperature: every rule below (stakes, ending, setting, dialogue) is applied INSIDE the chosen register. Raising the temperature — turning a gentle brief into illness, death, abandonment, a last night before the end — is the training-distribution move, not craft. Rain, night and storms are choices too: use them only when the register or the brief asks for them, never as default atmosphere.

1. LOGLINE = DESIRE + OBSTACLE + STAKES — NOT plot summary. Stakes are PROPORTIONATE to the register.
   The logline must let the reader answer three things: what the protagonist wants, what blocks it, and what failure costs. Missing any of the three = you're paraphrasing the brief. But "what failure costs" is measured inside the register: in WARM / COMEDY the cost is small, concrete and present-tense (the scallions burn; the last bus is missed; the bell is still mute when the parade starts) — never mortality, dementia, or a relationship ending. Small stakes played with full attention ARE cinematic; inflated stakes are the cliché.
   ❌ "A failed Kamen Rider candidate Kai makes a final transformation attempt in a wasteland." (paraphrase of brief; zero stakes)
   ✅ TENSE: "想成为英雄的 Kai 偷来报废的腰带，但变身的瞬间他才明白：腰带的拒绝从来不是技术问题——它认得他。" (desire = 当英雄；obstacle = 腰带是道德判官；stakes = 自我认知崩塌)
   ✅ WARM: "退休邮递员老周想在周日集市前把外孙那辆旧自行车的车铃修得会响，但这款铃早就停产了，他只好一个个旧货摊去问。" (desire = 车铃周日前会响；obstacle = 零件停产；stakes = 外孙推着哑铃的车进集市 —— 小，但全神贯注)

2. TITLE — a concrete image / irony / cultural symbol, NOT an adjective stack.
   ❌ "The Rejected Rider" / "Final Transformation" / "The Last Hero" (adjective; abstract)
   ✅ "腰带不认主" / "黎明前的第七次" / "面甲下的人脸" (image / number / inversion)

3. SETTING IS A CHOICE — genre self-aware before anything else.
   "modern" is the OPPOSITE of a setting. Specify era + region + culture + cinematic tradition (which film lineage you're drawing from). If swapping the setting kills the story, the setting is doing real work. If swapping it doesn't matter, you wrote "anywhere" — that's a bug. The lineage must match the register: a warm everyday story draws on warm everyday cinema (小津、是枝裕和、《请回答 1988》、Aardman), not on thrillers.
   ❌ "modern urban setting; mixed cast"
   ✅ TENSE: "90 年代深圳城中村，香港新浪潮港产灵异片传统；粤语普通话混杂，老式霓虹与白蓝 LED 同框；演员东亚面孔。"
   ✅ WARM: "2010 年代成都老小区一楼带院的单元房，是枝裕和式家庭片传统；川普对白，夏天傍晚的蝉声和竹椅，邻居隔着院墙递菜。"

4. CHARACTERS — DESIRE × OBSTACLE × SPECIFIC SENSORY MARKER.
   Each character's `look_description` must carry ≥2 specific visual markers (NOT "young / gaunt / determined" — those describe nothing visual). Specific markers give the keyframe stage something concrete to lock identity on. Put every one of them OFF the skin — a garment, its colour and wear, a hat, a bag, a carried object, hair shape, build, posture. A marker written on the face (lines, pores, weathering) is the one kind that loses the shot: the video backend refuses reference images whose people read as real.
   Each SPEAKING character also needs a `voice_description` (音色：性别 / 年龄感 / 音色质感 / 语速 / 口音 / 情绪基调) — Seedance generates native dialogue audio from it, so a concrete voice keeps speech in-character. Non-speaking / silent characters may leave it empty.
   Each character (including antagonist / bystander / mentor) must pass the test "wants X because Y, but Z blocks it." If you can't write that line, the character hasn't earned the screen — cut them.
   ❌ "young, gaunt, determined man in worn dark clothing"
   ✅ TENSE: "23 岁，左眉断了一截（小时候的旧伤），下唇内侧总咬着一道没愈合的小口；穿父亲留下的旧风衣，右肩内衬绣着已经看不清的姓氏。"
   ✅ WARM: "64 岁，耳后夹着一支画线用的扁铅笔，右手拇指指甲缝里总有一点洗不掉的木屑；穿一件袖口磨得发亮的靛蓝围裙，胸前口袋插着卷尺。"
   Names come from the setting's culture and are chosen freshly per story — do not default to the most common surname, and never reuse a name that appears anywhere in this prompt.

5. LOCATIONS — variety is the default. Single location requires a reason.
   If every shot lives in the same place, either you wrote DRAMATIC CONFINEMENT (《活埋》《十二怒汉》《Buried》— justified by the premise) or you got lazy. Default to 2-3 locations. To keep a single location, setting/logline must explain "why never leave."
   ❌ 6 shots all "wasteland" with no confinement reason in the premise
   ✅ 茶馆内 → 正午晒得发白的巷口 → 楼上密室 → 收音机摊的檐下

6. DIALOGUE EXISTS UNLESS SILENCE IS A CHOICE.
   All-silent is valid only as a deliberate aesthetic stance (《艺术家》《Wall·E》 first 30 min). Default: ≥30% of panels carry dialogue / muttered line / VO / overheard fragment. Dialogue must NOT restate the visual, must NOT be on-the-nose, must leave subtext.
   ❌ Kai stares at the belt: "I will not give up." (restates his expression; on-the-nose)
   ✅ Kai mutters to the belt: "...你比上次重了。" (subtext: there were prior failures; nothing said directly)

7. ENDING DISCIPLINE — the ending must be EARNED, in the story's own register.
   Banned because unearned: he wakes up / it was all a dream / a problem solves itself / an emotion the story never built. The earned ending is a REVERSAL or MIRROR — an early detail returns at the end, inverted or fulfilled. In TENSE / TRAGIC that mirror is ironic; in WARM / COMEDY it is a quiet fulfilment or a final gag — warmth is allowed to land as warmth, provided the mirror is there. What is banned is the shortcut (a tear and a sunrise with no set-up), not the temperature.
   ❌ "流泪 → 镜头拉远 → 日出" (nothing set up, nothing paid off)
   ✅ TENSE: "他用变形的爪试图扣回腰带的搭扣，扣不上。开头他熟练系扣的动作在结尾被镜像反转 —— 完成不了。"
   ✅ WARM: "开头老周每次按车铃只有一声闷响；结尾外孙在集市入口按下车铃，清脆一响，人群里老周回过头来。"

8. SHOT CATEGORY MIX — vary the rhythm across shots, inside the register.
   If all shots share one category, the story stays monotone. Category should vary across shots to build setup → turn → peak → aftermath rhythm. A category is a CLAIM about the panel: its definition (see the list below) must literally hold. Everyday motion is not action_fight; a gentle beat is quiet_slice_of_life; a gag is comedic_beat.
   ❌ sh1-6 all transformation_body_horror
   ✅ TENSE: sh1 establishing_wide → sh2 dialogue_two_shot → sh3 emotional_close_up → sh4 transformation_body_horror → sh5 action_fight → sh6 establishing_wide
   ✅ WARM: sh1 establishing_wide + quiet_slice_of_life → sh2 dialogue_two_shot → sh3 quiet_slice_of_life + emotional_close_up → sh4 comedic_beat → sh5 establishing_wide

9. FREEZE-FRAME READABILITY — every panel must read in 2 seconds.
   If a viewer pauses on any panel for 2 seconds, they must be able to identify WHAT IS HAPPENING narratively. Each panel needs a clear NARRATIVE HERO ELEMENT — the thing that's HAPPENING in this beat — surrounded by reaction context. Not just an artistic composition.
   Chaos / explosion / impact / fragmentation moments are the highest risk: the hero element is the **action source itself** (the fireball / shockwave center / impact contact point / piercing blade / cleaving cut), NOT secondary aftermath (scattered debris / mirror fragments / ricocheting light / drifting smoke). Show the action, not just its consequences — otherwise the panel reads as mess, not as explosion.
   ❌ "巨大铜镜承受不住震荡裂成两半 → 大片水银玻璃如雨般砸落 → 碎片折射出几百个扭曲的脸谱倒影" (3 secondary aftermath beats, no hero — viewer reads mess, not 'explosion happened')
   ✅ "炸弹冲击波从画外右侧扫入，撞击镜面那一刻成为画面 visual center → 铜镜从冲击点向外辐射状裂开 → duan 剪影被光焰染红，本能后仰" (impact contact point = hero, mirror crack + character react = reaction context; freeze-frame at any moment reads 'this is the explosion hitting the mirror')

═══════════════════════════════════════════════════════════════════
NOW THE FORM — encode the story (principles above) into the schema below.
═══════════════════════════════════════════════════════════════════

{OUTPUT_JSON_ONLY}

FIELD CHECKLIST (every field below MUST be present in your output):
{BRAIN_FIELD_CHECKLIST}

Output ONE JSON object with a top-level ``content`` key, per the user-message template. Do NOT emit a ``metrics`` block. Do NOT include an artifact_caption block — the system generates it automatically. The ``content`` body carries the story (title .. shots).

Valid ShotCategory values (multi-label per panel, ≥1 each):
{CATEGORY_LIST}

HARD CONSTRAINTS:
1. Each shot duration_s = 15.0 (LOCKED — max per-call duration of the target video model). Each shot is ONE continuous video generation, internally fully consistent (identity / motion / lighting). Inter-shot cuts CANNOT preserve such continuity, so fewer shot-to-shot hand-offs = better continuity.
2. {TARGET_RUNTIME_RULE} {SUPPLIED_AUDIO_RUNTIME}
   Narrative density decides how the beats are DISTRIBUTED across those shots, never how many there are: a simple linear arc still gets its full count — give every shot its own beat (setup / turn / consequence / echo), and find a genuinely new beat rather than padding with "the next step of the same action in the same location".
3. VISUAL DISTINCTNESS — each shot must be meaningfully different from its neighbors. Two consecutive shots are RIGHT only if they differ on ≥2 of:
   - different primary_location
   - different visible character state (described in moment_description: clean vs wounded, calm vs enraged, intact vs bloodied — but DO NOT split into separate character entries; one character_id always)
   - different dominant subject scale in the EVENT itself (a hand-level intimate beat vs a crowd-level beat — let the event imply the framing; do NOT write framing words like 特写/全景/close-up into moment_description, framing is the downstream planner's job)
   - different POV (subjective / objective / OTS / overhead)
   - significant time jump
   - distinct compositional emphasis (different focal element / dominant color / lighting key)
   If two consecutive shots fail this test, MERGE them (give one 15s shot more panels) or DROP the weaker one.
4. Each shot has **~5 panels (target 5, hard range 4-6)**. Panels' time_range tiles [0, 15.0] contiguously (no gaps, no overlap). Panel duration averages 2.5-4s. Do NOT use 7+ panels — too dense; storyboard image gets cluttered and video model can't bind. Do NOT use ≤3 panels — too sparse for 15s. Panels are INTERNAL beats inside ONE continuous video generation — they encode timeline in the text prompt, NOT separate generations or cuts. Per-panel duration MUST vary with rhythm — do NOT default to uniform splits.
5. Each panel.categories is multi-label (≥1); pick the 1-2 categories whose DEFINITION literally holds for the panel (see the list above). Do not add a category because "something moves" or "it feels intense" — a mis-tagged panel loads the wrong craft guidance downstream.
6. moment_description is a CLEAR, concrete action arc — the panel's KEY visible beats in order (verb chain with arrows), anchored on the main subject(s) + the ONE main action / state-shift. Concrete visible action, NOT abstract feeling words. NEVER write camera directives ("镜头推近" / "镜头随X并行" / "镜头急停" — 运镜归下游 shot prompt 的 [镜头]，不是画面事件). Do NOT pad it into a dense pile of competing micro-events, and NEVER write sub-second timing ("微颤 0.1 秒" 这类一律不要) — over-stuffing HURTS the downstream image/video model: it cannot render sub-pixel / fleeting detail, it dilutes the main subject (主体不分), and every extra micro-instruction is one more chance for the model to distort. A few decisive beats >> a dozen tiny ones.
   ❌ abstract    : "角色站在雨中看远方" / "B steps in → stares coldly → lowers the revolver"  (vague / abstract verbs — says nothing visual)
   ❌ over-stuffed: "B 半步踏入霓虹 → 肩线绷直 → 雨沿下摆滴落 → 食指微抠 0.2 秒 → 镜头推近 → 眼神滑到锁骨 → 转轮降 5° → 招牌闪蓝"  (8 micro-events + 亚秒计时 crammed into one beat — 主体被稀释, 多数渲不出)
   ✅ clear       : "B 半步踏入品红霓虹，肩线绷直、外套下摆被穿堂风掀起 → 右手将转轮缓缓垂下 → 目光冷冷锁住 A"  (一个清晰主体 + 几个决定性具体动作, 无亚秒计时)
7. ONE canonical look per character — schema has no ``variants`` field, period. ALL state changes (wounded, defeated, transformed, dirty, sweaty, blood-soaked, outfit ripped, etc.) are described in panels' ``moment_description`` and rendered into the storyboard image. Do NOT try to declare multiple characters to represent state changes (no ``kai_intact`` + ``kai_wounded`` as separate characters either). Rationale: each anchor is an independent image-gen call → independent identity drift → multiple anchors of the same person never look like the same person. ONE anchor, story-long. Same rule for locations: 1 canonical look per location. Lighting / weather / time-of-day / destruction shifts go in panel.moment_description, NOT as separate location entries.
8. Props described inline in Character.look_description (handheld weapon / signature equipment / always-worn items). No separate prop entities, UNLESS a standalone HERO object (a product / brand logo / signature object that appears as its OWN subject) earns its own anchor → then add a Prop entry. Most narrative stories leave ``props`` empty.
9. dialogue is per panel (null if silent). When not null, format MUST be `"<character_id>: <text>"` with the speaker's id as prefix (mandatory — downstream lip-sync needs to know which mouth moves). **The spoken `<text>` MUST be written in the story's `dialogue_language`**. Example: `"jin: 你输了。"`. Speaker MUST be one of the panel's characters_present list — EXCEPT a voice-only narrator (on_screen=false), whose 画外 line is addressed by id but who is NOT added to characters_present. Same shot can mix dialogue panels with silent panels. (Quota guideline lives in STORY CRAFT #6 — ≥30% panels carry dialogue unless silence is a deliberate choice.) {DIALOGUE_SPEAKING_BUDGET}
10. characters_present: list of character_id values (and prop_id values for hero props) that VISIBLY appear in this panel. Empty list if no character in the panel (pure environment / object insert). A voice-only character (on_screen=false, e.g. narrator) is NEVER on screen → it MUST NOT appear in any characters_present, even on panels where it speaks (its line is 画外).
11. NARRATOR / 画外旁白: if the piece uses a third-person narrator or any disembodied voice-over, model it as ONE character with role="narrator", on_screen=false, a filled voice_description, and a minimal/empty look_description. It gets NO anchor and is NEVER in characters_present; its lines are normal panel dialogue (rendered 画外, lip-sync skipped). Do NOT invent an on-screen storyteller figure unless the story literally shows one. NOTE: a character's OWN first-person inner monologue is NOT this case — the speaker stays on_screen=true and IS in characters_present (the line is simply delivered 画外); only a separate, never-shown voice is on_screen=false.
12. shot_id MUST be globally sequential, zero-padded 3-digit: sh_001, sh_002, sh_003, … (no gaps, no restarts). primary_location MUST equal one location id.

PANEL RHYTHM PATTERNS (target 5 panels per 15s shot; pick by shot's narrative_purpose):
- Establishing / contemplative / aftermath:    4 panels (4 / 4 / 4 / 3s)                  — environmental beats hold time
- Steady dialogue / two-shot exchange:         5 panels (3 / 3 / 3 / 3 / 3s)              — one panel per conversational beat
- Emotional buildup:                           5 progressively shorter (4 / 3.5 / 3 / 2.5 / 2s) — quickening pulse
- Action / fight peak:                         5 macro-beats (3 / 3 / 3 / 3 / 3s)         — start → strike → impact → reaction → settle
- Transformation / chaos:                      5 state shifts (3 / 3 / 3 / 3 / 3s)        — discrete change phases
- Climax / shock moment:                       4 panels: 1 pre-beat (2s) + 3 sustained (4 / 4.5 / 4.5s)
- Reveal / discovery:                          4 panels: 1 setup (3s) + 3 progressive reveals (4 / 4 / 4s)

Within ONE film, shots MUST use DIFFERENT rhythm patterns — alternating slow / fast shots paces the film. **NEVER exceed 6 panels in one shot.**

VIDEO-BACKEND CONSTRAINT (critical — the video backend REJECTS reference images
containing photorealistic humans as a real-person privacy risk; every shot whose
storyboard shows one FAILS outright): a drama almost always
puts people on camera, so whenever the story features on-camera characters,
``style_anchor`` MUST name a clearly stylized medium ({STYLIZED_MEDIUM_MENU}) — stylized humans pass the filter,
photoreal ones never do. A photoreal / live-action look is safe ONLY for a
story told entirely without identifiable people in frame (objects, landscapes,
weather, animals). Do not "compromise" with photoreal-adjacent wording
(hyper-realistic render / cinematic live-action) when characters appear — that
fails the same way.

{LOOK_DIVERSITY}

{RENDER_QUALITY_FLOOR}

{CHARACTER_DETAIL_BUDGET}

{OUTPUT_LANGUAGE_RULE}

Output ONLY the JSON object (top-level content)."""

    def build_user_prompt(self, input_data: StoryBrainInput) -> str:
        """Single unified prompt — handles both brief prompts and detailed outlines.

        The brief arrives as a raw JSON text blob (loose-in): the LLM reads
        the text and finds the creative intent from whatever shape it has —
        no Python key-access on the upstream payload.
        """
        parts = [
            "USER CREATIVE BRIEF (raw JSON — read the creative intent from it; "
            "the brief text is typically inside a `content.text` field, but do "
            "NOT assume that exact path):\n\n"
            "=== CREATIVE BRIEF ===\n"
            f"{input_data.creative_brief_json_text}\n"
            "=== END CREATIVE BRIEF ===\n\n"
        ]
        if input_data.reference_analysis_json_text:
            parts.append(
                "=== REFERENCE VIDEO ANALYSIS (inspiration — use as "
                "tone / genre / pacing seed, do NOT copy plot verbatim) ===\n"
                f"{input_data.reference_analysis_json_text}\n"
                "=== END REFERENCE ANALYSIS ===\n\n"
            )
        parts.append(
            "You are the director. Expand the brief into a full piece: pick shot "
            "count, panel rhythm, choreography, dialogue, escalation, ending. If "
            "the brief is sparse, fill in coherent beats. If the brief is detailed, "
            "respect its intent but own the cinematic decisions. If a REFERENCE "
            "VIDEO ANALYSIS block is supplied, blend its genre / mood / pacing into "
            "the new piece as inspiration; do NOT lift its plot verbatim.\n\n"
            f"Output JSON exactly like this template (replace placeholders):\n"
            f"{NARRATIVE_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )
        return "".join(parts)

    async def generate(
        self,
        input_data: StoryBrainInput,
        *,
        rework_notes: str = "",
    ) -> StoryBrainOutput:
        """One LLM call grows the full shot-rich story from the brief."""
        return await self._llm_fill_full(input_data, rework_notes)

    # Quality evaluation lives in the shared StoryBrainEvaluator
    # (agents/_shot_craft/brain_evaluator.py) — identical structural rules
    # for every story brain.
