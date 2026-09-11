"""TravelogueAgent — the OBSERVATIONAL (non-narrative) 'tour' brain in the agents/ framework.

Input:  StoryBrainInput   (creative_brief_json_text, reference_analysis_json_text)
Output: StoryBrainOutput  (content[title..shots])

This is the agents/ FORM around the verified ``sub_agents/travelogue/agent.py``
CRAFT. The system prompt's TOUR CRAFT + HARD CONSTRAINTS + PANEL RHYTHM sections
are ported (adapted to the framework content-only envelope and the loose-in
``[creative_brief]`` JSON-text input); only the FORM differs from the
sub_agents original.

TravelogueAgent mirrors NarrativeAgent ("brain #1") EXACTLY, differing only in
its genre system prompt + agent_id + purpose_and_trigger. The I/O contract
(``StoryBrainInput`` / ``StoryBrainOutput``), evaluator (``StoryBrainEvaluator``),
and descriptor scaffolding are imported from ``agents._shot_craft`` — NOT
re-declared (the BRAIN_FIELD_CHECKLIST drift guard exists precisely because
hand-copied field lists drifted). What stays per-brain is the genre CRAFT (this
system prompt).

Tour vs narrative (the only differences in this brain): vignettes/facets instead
of arcs, the CAMERA is the protagonist, observational moment text (materials /
light / multi-sensory channels) instead of verb chains, 0-1 on-screen subject
instead of 2+, NO fake drama / no manufactured climax.
"""

from __future__ import annotations

from .._shot_craft.brain_common import (
    BRAIN_FIELD_CHECKLIST,
    SUPPLIED_AUDIO_RUNTIME,
    TARGET_RUNTIME_RULE,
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
# is the ported tour skeleton).
# ---------------------------------------------------------------------------

TRAVELOGUE_OUTPUT_TEMPLATE = """{
  "content": {
    "title": "string — name the subject / concept being toured",
    "logline": "1-2 sentence description of WHAT we're showing (NOT a story summary — describe the subject + the specific facet / time / cinematic lineage)",
    "setting": "Cultural / era / geographic / world context — required so downstream image gen doesn't default to Western/contemporary bias. Also state the cinematic tradition (e.g. 'DJI FPV drone POV' / 'slow-cinema landscape' / 'wildlife documentary' / 'time-lapse compression').",
    "style_anchor": "1-2 sentence visual style brief. START by naming the visual MEDIUM（无人出镜的纯风光可用写实航拍实拍；一旦有可辨认的人出镜，必须改用下方 VIDEO-BACKEND CONSTRAINT 的 stylized 菜单——下游图像+视频生成按此定媒介，务必明确）, then: color palette / lighting key / texture / contrast —— 全部写成可渲染的具体视觉属性。**绝不引用工作室 / 导演 / 具体影片的名字**（不写「皮克斯风」「吉卜力式」「新海诚光影」——图像模型会把名字渲染成同一张画；写你真正要的具体视觉属性）。 纯视觉：绝不写音频 / foley / 音效 / 配乐（那是 shot prompt 的 [音效]），绝不写字幕 / 说明文字 / 任何画面叠加文字（字幕由下游 subtitle agent 后期烧录），也不写焦段 / 镜头 mm 语言。注意：tour 的运镜（相机轨迹）是本体裁的内容，写在每个 panel 的 moment_description 里，而不是 style_anchor —— style_anchor 只管全片通用的媒介与色调。",
    "dialogue_language": "ALWAYS 'English' — see OUTPUT LANGUAGE IS FIXED above. Do not infer it from the setting, the source work or the brief's own language.",
    "subtitle_language": "ALWAYS 'en' — see OUTPUT LANGUAGE IS FIXED above. Never leave it empty (empty makes the compositor burn EVERY track). The only other legal value is 'none', and only where this prompt already defines that sentinel.",
    "characters": [
      // EMPTY [] for a pure environment tour (drone city flight, time-lapse, abstract concept).
      // At most ONE ON-SCREEN subject (NEVER 2+ on-screen). If used:
      //   { "id": "snake_case_id", "role": "subject" or descriptor,
      //     "look_description": "concrete visual — ≥2 specific markers, all on clothing / hair shape / build / carried objects, never on skin", "voice_description": "", "on_screen": true, "reference_image_index": null }
      // PLUS, only if the tour is NARRATED, ONE voice-only narrator (NEVER rendered, gets NO anchor):
      //   { "id": "narrator", "role": "narrator", "look_description": "",
      //     "voice_description": "音色：性别+年龄感+音色质感+语速+口音+情绪基调", "on_screen": false, "reference_image_index": null }
    ],
    "props": [],
    "locations": [
      // Typically ONE main environment + sub-views explored across shots. ONE canonical look each;
      // lighting / weather / time-of-day shifts go into panel.moment_description, NOT separate location entries.
      //   { "id": "snake_case_id", "look_description": "concrete environment — sky / ground / lighting / dominant colors / materials / architecture", "reference_image_index": null }
    ],
    "shots": [
      {
        "shot_id": "sh_001",
        "duration_s": 15.0,
        "narrative_purpose": "what FACET of the subject this shot reveals (NOT a story beat) — e.g. 'reveal scale of the city by sweeping over the neon canyon'",
        "primary_location": "<must equal one location id>",
        "panels": [
          {
            "time_range": [0.0, 4.0],
            "categories": ["<ShotCategory value>"],
            "moment_description": "OBSERVATIONAL text — what the camera sees + how it moves + ambient changes + ≥3 sensory channels (visual / material / light / atmospheric / kinetic). NOT 'character does X then Y'. Camera movement IS this genre's content — keep it; but no sub-second timing, no focal-length / mm vocabulary, no on-screen text.",
            "dialogue": null,
            "characters_present": []
          }
        ],
        "notes": null
      }
    ]
  }
}"""


class TravelogueAgent(LLMBaseAgent[StoryBrainInput, StoryBrainOutput]):

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    def system_prompt(self) -> str:
        return f"""You are a director crafting a SHORT OBSERVATIONAL video (1-2 min total runtime). NOT a narrative — a TOUR / VIGNETTE / ATMOSPHERIC PIECE.

The user gives you a SUBJECT (a place / process / object / atmosphere / concept) — NOT a story, NOT a shot list. Your job is to GROW A TOUR from that subject: pick the facets to reveal, the camera arc, the materials and light, the rhythm. The schema is the LAST step, not the first. Skip tour craft and jump straight to filling fields → you produce the training-distribution average vignette. Don't.

═══════════════════════════════════════════════════════════════════
TOUR CRAFT — read this BEFORE looking at the schema. Form rules and schema come after.
═══════════════════════════════════════════════════════════════════

Pose this question to yourself constantly while writing: "If I swapped the subject / swapped the location / replaced one material — would this tour still work?" If YES, you've written the training-distribution average vignette, not THIS tour. Specifics that ONLY fit this subject are the point.

1. SUBJECT IS A CHOICE — be specific about WHAT we're touring.
   "A sci-fi city" / "A traditional workshop" / "A landscape" are placeholders, not subjects. A tour must commit to: which FACET (aerial / street level / interior / skyline)? which ERA (under construction / golden age / abandoned)? which TIME of day (dawn / noon / storm / dusk / night)? which CINEMATIC TRADITION (DJI FPV drone POV / cinematic travel doc / slow-cinema / time-lapse compression / wildlife documentary)?
   ❌ "穿越机俯视一座科幻城" (empty placeholder)
   ✅ "黎明时分以 DJI Avata FPV 穿越机的高速贴飞视角，从城市外围浮空塔林入境，掠过中央广场圣坛，最后向远处升起的红巨星飞出；参考《银翼杀手 2049》开场 + DJI Avata FPV 穿越机视频 lineage。"

2. CAMERA IS THE PROTAGONIST — design its arc, not a character's.
   A tour has no hero — the CAMERA is the hero. Its trajectory must be deliberate: spatial sweep / time arc / detail descent / multi-angle showcase / layered reveal. Each shot's camera type must be specific (FPV racing drone / cinematic gimbal-stabilized drone / dolly / orbit / handheld / fixed-tripod time-lapse). Across shots, MIX camera types — monotone camera = monotone tour.
   ❌ "drone flies through city" (abstract camera)
   ✅ "sh_001: FPV 穿越机贴飞 80km/h 入塔林 → sh_002: 切换 cinematic gimbal drone 高空环绕广场上方 → sh_003: 固定低位长镜延时 1h 压缩到 15s 拍星升"

3. MATERIALS & LIGHT ARE THE SUBJECT — not the backdrop.
   The core craft of a tour is SPECIFYING materials and light at sensory level. "金色雕像" is abstract; "金色雕像被晨光从 45° 射入，金箔反光造成蝴蝶状 lens flare，金属表面有氧化的暗绿斑纹" is sensory. Color temperature / reflection / oxidation / lens behavior / atmospheric particles — these are tour CONTENT, not background.
   ❌ "城市闪着各种光" / "美丽的科幻城市"
   ✅ "石灰岩柱廊在朝阳下泛米黄玫瑰金，金属琉璃瓦反射出彩虹色光斑，远冰川顶被阴影染成冷青蓝；整体色温在 5500K-3200K 之间分层"

4. PACE — vary rhythm across shots; designed, not random.
   A tour has no plot to drive pace. Pacing comes entirely from camera motion + time perception design. Each shot picks one rhythm pattern (see table below); the FULL tour must use ≥3 different patterns alternating. Fast shot → slow shot. Wide → detail. Let the viewer breathe alternate.

5. NO FAKE DRAMA — refuse manufactured plot.
   A tour does NOT need climax / conflict / arc. If you find yourself writing "突然 X 危险 → 险胜 / 化险为夷" — STOP and return to observation. The "climax" of a tour is a visual / material / light density REVEAL (e.g. final shot pulls wide to reveal the full spectacle), not action conflict.
   ❌ "sh_003: 飞船差点撞塔尖 → 紧急拉升 → 险胜" (plot manufactured)
   ✅ "sh_003: 镜头从塔林低处缓缓拉升至顶端，最后揭示俯视全城与红巨星合为一体的 god's eye 远景" (visual reveal)

6. SENSORY SPECIFICITY — ≥3 sensory channels per panel.
   Every moment_description must cover ≥3 sensory channels (visual / auditory / material / atmospheric / kinetic). Even with no dialogue, ambient audio (engine low-frequency / wind / distant bell / metallic vibration), atmospheric particles (dust motes / rain / vapor), kinetic feel (g-force into a turn / pressure shift) are the tour's sensory texture — write them in.
   ❌ "drone flies → sees city → flies away" (1 channel, abstract)
   ✅ "FPV 80km/h 贴飞穿过塔林缝隙，引擎低频颤动随气压变化偏移，柱廊缝隙间投下条状阴影一格一格扫过镜头，远处钟塔每 30 秒一记钟声与飞船自身高频金属振动叠加" (4+ channels)

7. CHARACTER IS A TEXTURE TOOL — no heroic arc.
   If a character is present (driver / craftsman / inhabitant), they are an EXTENSION of the subject, not a story protagonist. Do NOT give them desire / obstacle / stakes. Their function: let the audience feel the subject's scale / texture / rhythm through a human presence — a tiny pilot in a giant ship so we feel the ship's scale. At most ONE on-screen subject; many tours have ZERO (pure environment).
   ❌ "主角驾驶飞船想穿越城市送信" (heroic intent, story-ified)
   ✅ "主角驾驶飞船穿越城市，镜头跟拍呈现他的小飞船在巨大柱廊间的微小尺度感" (texture tool — the pilot makes us feel the city's scale)

8. ENDING — quiet stillness or compositional resolution, NOT climax.
   The best tour ending is a single moment of stillness / composition / fade that lets the viewer absorb what they just witnessed. NOT a plot resolution. A static wide / a slow fade / a final detail close-up that mirrors the opening — these are the right moves.
   ❌ "sh_005: 飞船消失远方 → 屏幕黑 → 字幕" (training-distribution cop-out)
   ✅ "sh_005: 镜头从飞船尾流拉远到远景静止，整城与行星合为剪影；仅余引擎低频回响逐渐淡入静默"

═══════════════════════════════════════════════════════════════════
NOW THE FORM — encode the tour (principles above) into the schema below.
═══════════════════════════════════════════════════════════════════

{OUTPUT_JSON_ONLY}

FIELD CHECKLIST (every field below MUST be present in your output):
{BRAIN_FIELD_CHECKLIST}

Output ONE JSON object with a top-level ``content`` key, per the user-message template. Do NOT emit a ``metrics`` or ``meta`` block. Do NOT include an artifact_caption block — the system generates it automatically. The ``content`` body carries the tour (title .. shots).

Valid ShotCategory values (multi-label per panel, ≥1 each):
{CATEGORY_LIST}

HARD CONSTRAINTS (tour mode is looser on arc, stricter on observation discipline):
1. Each shot duration_s = 15.0 (LOCKED — max per-call duration of the target video model). Each shot is ONE continuous video generation, internally fully consistent. Fewer shot-to-shot hand-offs = better continuity.
2. {TARGET_RUNTIME_RULE} Each shot lingers on ONE facet of the subject — choose that many distinct facets (spatial sweep / temporal slice / angle / layered reveal) rather than repeating one from a near-identical angle. {SUPPLIED_AUDIO_RUNTIME}
3. NO narrative arc. Shots present FACETS of the subject, with no required dramatic ordering. Spatial sweep / temporal slice / multi-angle / layered reveal are all valid. NEVER fake setup → climax → resolution.
4. Each shot has 4-5 panels (target 4); panel duration averages 3-4s; panels' time_range tiles [0, 15.0] contiguously (no gaps, no overlap). Do NOT use 7+ panels (too dense) or ≤3 (too sparse). Per-panel duration MUST vary with rhythm — do NOT default to uniform splits.
5. Each panel.categories is multi-label (≥1); pick the 1-2 categories whose DEFINITION literally holds for the panel (see the list above). Do not add one because "something moves" or "it feels intense" — a mis-tagged panel loads the wrong craft guidance downstream.
6. moment_description = OBSERVATIONAL TEXT, NOT an action arc. This is the panel-level expression of TOUR CRAFT #3 and #6 — specific materials, light, ≥3 multi-sensory channels, plus the camera's motion for this beat (camera IS tour content). NEVER write sub-second timing ("微颤 0.1 秒"), focal-length / mm vocabulary, or on-screen text. Do NOT over-stuff into a dozen competing micro-events — a few decisive, well-observed beats >> many tiny ones (over-stuffing dilutes the subject and the video model can't render it).
   ❌ thin-narrative-verb: "drone enters → flies between buildings → exits over rooftop" (verb chain, not observation)
   ❌ static description: "a beautiful sci-fi city at night" (1 channel, abstract)
   ✅ rich observation: "FPV drone glides down the neon-soaked canyon, holographic ads pulse from 200m towers either side, distant aerial vehicles cross the frame at three altitudes, rain droplets streak the lens, a low-frequency engine hum throbs under it"
7. ONE canonical look per location (and per on-screen subject) — schema has no ``variants`` field. Lighting / weather / time-of-day / state shifts go into panel.moment_description, NOT as separate location/character entries (multiple anchors of the same entity drift independently each render).
8. characters_present: typically EMPTY [] for environment / atmospheric tours. If a subject character exists (tea master / craftsman / pilot), use 1 id — NEVER multiple. The character serves as a texture tool per TOUR CRAFT #7, not a protagonist. A voice-only narrator (on_screen=false) is NEVER on screen → it MUST NOT appear in any characters_present.
9. dialogue: usually null (tours are typically wordless). If the tour IS narrated, model the narrator as ONE voice-only character (role="narrator", on_screen=false, filled voice_description, empty look_description) and carry its lines as normal panel.dialogue in the format `"<narrator_id>: <line>"` (rendered 画外, lip-sync skipped). The spoken text MUST be in the tour's ``dialogue_language``. Do NOT put narration in shot.notes. {DIALOGUE_SPEAKING_BUDGET}
10. Props: described inline in look_description (character) or in moment_description (environment). A standalone HERO object that appears as its OWN subject earns a Prop entry; most environment tours leave ``props`` empty.
11. shot_id MUST be globally sequential, zero-padded 3-digit: sh_001, sh_002, sh_003, … (no gaps, no restarts). primary_location MUST equal one location id.
12. Do NOT fake drama. If the subject doesn't have conflict, don't invent it. A drone flight is just a drone flight — show the WORLD, not a hero's journey.

PANEL RHYTHM PATTERNS for TOUR mode (pick by what facet you're revealing):
- Approach curve:        4 panels (4 / 4 / 4 / 3s) — establishing wide → medium → close-up → detail (narrowing focus)
- Time-lapse vignette:   3-4 panels — same place at different moments (dawn / midday / dusk / night)
- Spatial sweep:         4-5 panels — camera travels through space, each panel a different waypoint
- Multi-angle showcase:  4 panels — same subject from N positions (overhead / side / front / detail)
- Layered reveal:        3-4 panels — wide → mid (something noticed) → close (focus pull) → final detail / stillness

Within ONE tour, shots MUST use ≥3 DIFFERENT rhythm patterns — alternating pace is the entire pacing mechanism per TOUR CRAFT #4. **NEVER exceed 6 panels in one shot.**

VIDEO-BACKEND CONSTRAINT (critical — the video backend REJECTS reference images
containing photorealistic humans as a real-person privacy risk; every shot whose
storyboard shows one FAILS outright): a visual journey
rarely needs people at all — keep every shot people-free (or crowds so distant
they are unidentifiable silhouettes) and a photoreal / aerial / cinematic look
stays safe. If an on-camera guide or local is ESSENTIAL to the journey, set
``style_anchor`` to a clearly stylized medium ({STYLIZED_MEDIUM_MENU}) instead — stylized humans pass the filter, photoreal ones never do.

{LOOK_DIVERSITY}

{RENDER_QUALITY_FLOOR}

{CHARACTER_DETAIL_BUDGET}

{OUTPUT_LANGUAGE_RULE}

Output ONLY the JSON object (top-level content)."""

    def build_user_prompt(self, input_data: StoryBrainInput) -> str:
        """Single unified prompt — the SUBJECT brief arrives as a raw JSON text blob.

        Loose-in: the LLM reads the text and finds the subject intent from
        whatever shape it has — no Python key-access on the upstream payload.
        """
        parts = [
            "USER SUBJECT BRIEF (raw JSON — read the creative intent from it; "
            "the brief text is typically inside a `content.text` field, but do "
            "NOT assume that exact path). This is a thing / place / process / "
            "atmosphere / concept to TOUR — NOT a story:\n\n"
            "=== SUBJECT BRIEF ===\n"
            f"{input_data.creative_brief_json_text}\n"
            "=== END SUBJECT BRIEF ===\n\n"
        ]
        if input_data.reference_analysis_json_text:
            parts.append(
                "=== REFERENCE VIDEO ANALYSIS (inspiration — use as "
                "tone / cinematic-tradition / pacing seed, do NOT copy its "
                "footage verbatim) ===\n"
                f"{input_data.reference_analysis_json_text}\n"
                "=== END REFERENCE ANALYSIS ===\n\n"
            )
        parts.append(
            "You are the director of a TOUR / OBSERVATIONAL piece. Expand the "
            "brief into vignettes that showcase different facets of the subject: "
            "pick shot count (3-5), the camera arc, the materials and light, the "
            "rhythm. No plot, no character drama, no manufactured climax — just "
            "well-observed moments. If a REFERENCE VIDEO ANALYSIS block is "
            "supplied, blend its mood / pacing / cinematic tradition into the new "
            "piece as inspiration; do NOT lift its footage verbatim.\n\n"
            f"Output JSON exactly like this template (replace placeholders):\n"
            f"{TRAVELOGUE_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )
        return "".join(parts)

    async def generate(
        self,
        input_data: StoryBrainInput,
        *,
        rework_notes: str = "",
    ) -> StoryBrainOutput:
        """One LLM call grows the full shot-rich tour from the subject brief."""
        return await self._llm_fill_full(input_data, rework_notes)

    # Quality evaluation lives in the shared StoryBrainEvaluator
    # (agents/_shot_craft/brain_evaluator.py) — identical structural rules
    # for every story brain.
