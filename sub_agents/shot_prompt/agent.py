"""ShotPromptAgent — assembles video-gen text prompt + image set per shot.

One LLM call per shot. Inputs:
  - shot (ShotIntent) + story (for character/location lookup)
  - KeyframeAgent's anchors + this shot's visual pack
  - All unique categories from this shot's panels → load matching guidance docs

Output: ShotPromptOutput with text_prompt ([Image N] role-tagged) +
        ordered video_image_refs. Driver hands the pair to the configured
        video backend (pipeline owns backend choice, not this agent).
"""
from __future__ import annotations

import json
import re
from typing import Optional

from inference.clients import LLMClient

from .. import DEFAULT_LLM_MODEL
from .._guidance_loader import active_categories_for_shot, load_guidance
from ..keyframe.schema import KeyframeOutput
from ..story.schema import ShotIntent, StoryOutput
from .schema import ShotPromptOutput


# Deterministic negatives appended to EVERY shot prompt so the saved .txt IS the
# full prompt (single source of truth; edit here, nowhere else). Applies to all
# video backends: we burn our own controlled subtitles downstream, so the
# generator must output clean frames with no baked-in text. Official Seedance:
# 无 API 参数可关字幕 — a negative phrase only lowers the probability.
_NEG_NO_TEXT = (
    "保持无字幕，画面中不得出现任何字幕 / 台词字幕 / 说明文字 / 标题 / 水印 / "
    "Logo / 标志 / 品牌标识 / 叠加文字。"
)
# Audio negative is CONDITIONAL on whether this shot actually has dialogue:
#  - has dialogue  → on-screen speakers lip-sync; (画外)-marked narration must NOT
#                    move any on-screen mouth (the [对白] section marks VO lines).
#  - no dialogue   → SUPPRESS all human speech (Seedance otherwise invents
#                    gibberish foreign-language voices for on-screen people);
#                    keep ambient / foley / action sound. generate_audio stays on.
_NEG_AUDIO_DIALOGUE = (
    "对白只用声音表达，绝不烧录成画面可见文字；画面内开口说话的角色口型同步，"
    "标注（画外）的旁白不让任何画面角色动口。"
)
_NEG_AUDIO_NO_SPEECH = (
    "音频：画面中所有人物均不说话；不要生成任何人物说话的人声 / 对白 / 配音 / 旁白人声"
    "（尤其不要日语、韩语或任何外语人声）；只保留环境背景音、动作音效与 foley"
    "（如水流、脚步、布料与器械轻响、室内/公园环境音等）。"
)
# Presenter-dubbed variant: a narration-driven genre (news/ad) that SHOWS a person
# presenting to camera. The person's LIP MOTION should look natural (they appear to
# be speaking), but Seedance must NOT generate any audible voice — the words are the
# downstream VO track dubbed over the foley bed. (Plain _NEG_AUDIO_NO_SPEECH forces a
# frozen closed mouth, which reads as a mannequin under a disembodied voice.)
_NEG_AUDIO_PRESENTER = (
    "音频：画面中出镜的播报者 / 主持人口型可自然张合（看起来像在讲话），但**不要生成任何可听"
    "人声 / 对白 / 配音** —— 其语音由后期旁白(VO)统一覆盖；其余只保留环境背景音与 foley，"
    "不要任何其他人物说话的人声（尤其不要乱码外语人声）。"
)


async def run(
    shot: ShotIntent,
    story: StoryOutput,
    keyframes: KeyframeOutput,
    *,
    presenter_dubbed: bool = False,
    llm: Optional[LLMClient] = None,
) -> ShotPromptOutput:
    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)

    visual_pack = keyframes.shot_visuals[shot.shot_id]

    # 1. Image ref fed to video model: ONLY the storyboard sheet. Photoreal
    #    character anchors (clean head-shot) trip Seedance ARK's "real person"
    #    privacy filter (HTTP 400) on realistic content; the storyboard's comic-
    #    grid look passes, AND it carries character identity (i2i'd from the
    #    anchors) + per-panel appearance. Beat ORDER is carried by the prompt
    #    TEXT ([镜头]/[时间轴]) — video models treat multi-panel refs as identity
    #    anchors, not timelines. (See memories project_seedance_ark_realperson_filter
    #    + reference_seedance_storyboard_input.) char_ids_present feeds the
    #    [参考图] cast list so the LLM binds each name to the right figure.
    #    Voice-only characters (on_screen=False, e.g. narrator) must never be listed
    #    as on-screen cast — their lines are delivered 画外 (handled in [对白]); they
    #    have no anchor / appearance. Exclude them even if a stale story.json left
    #    them inside characters_present.
    _voice_only = {c.id for c in story.characters if not getattr(c, "on_screen", True)}
    char_ids_present = _ordered_unique(
        cid for panel in shot.panels for cid in panel.characters_present
        if cid not in _voice_only
    )
    video_refs = [visual_pack.storyboard_image_path]

    # 2. Load guidance docs for all unique categories in this shot's panels
    active_categories = active_categories_for_shot(shot)
    active_guidance = load_guidance(active_categories)

    # 3. Build LLM prompt
    role_table = _build_role_table(shot, visual_pack, char_ids_present, story)
    user_prompt = _build_user_prompt(
        shot=shot, story=story,
        role_table=role_table, active_guidance=active_guidance,
    )

    # sub_agents defaults to gpt-5.5 (see sub_agents.DEFAULT_LLM_MODEL) precisely
    # because Gemini hard-blocks the dark beats these demos run; no per-call
    # fallback needed here anymore.
    raw_text = await llm.chat_text(
        system_prompt=_SHOT_PROMPT_SYSTEM,
        user_prompt=user_prompt,
    )

    # Conditional audio negative, three cases:
    #  • has dialogue           → keep lip-synced speech (_NEG_AUDIO_DIALOGUE).
    #  • presenter_dubbed AND an on-screen person is present (news/ad anchor presenting,
    #    voice supplied downstream as VO) → let the mouth move, suppress audible voice
    #    (_NEG_AUDIO_PRESENTER) — avoids the frozen-mannequin-under-a-voice mismatch.
    #  • otherwise (no dialogue, no presenter) → suppress ALL human speech to kill
    #    Seedance's invented gibberish voices (_NEG_AUDIO_NO_SPEECH).
    has_dialogue = any(p.dialogue for p in shot.panels)
    _on_screen_people = {c.id for c in story.characters if getattr(c, "on_screen", True)}
    _present_person = any(
        cid in _on_screen_people for p in shot.panels for cid in p.characters_present
    )
    body = raw_text.strip()
    if not has_dialogue:
        # Deterministic guard backing the [对白] contract: a no-dialogue shot must
        # never feed the video model invented 旁白 to read aloud. Force the section
        # to the canonical marker regardless of what the LLM emitted.
        body = _force_empty_dialogue_section(body)
    if has_dialogue:
        neg_audio = _NEG_AUDIO_DIALOGUE
    elif presenter_dubbed and _present_person:
        neg_audio = _NEG_AUDIO_PRESENTER
    else:
        neg_audio = _NEG_AUDIO_NO_SPEECH
    neg = _NEG_NO_TEXT + " " + neg_audio

    return ShotPromptOutput(
        shot_id=shot.shot_id,
        text_prompt=body + "\n\n" + neg,
        video_image_refs=video_refs,
    )


# ─── prompt assembly helpers ─────────────────────────────────────────────

def _ordered_unique(it):
    seen = set()
    out = []
    for x in it:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# A no-dialogue shot must NEVER ship invented 旁白 to the video model — Seedance
# reads it aloud (a different random voice per shot, often garbled). The no-invent
# rule is stated in the [对白] contract (see _build_user_prompt); this regex makes
# it DETERMINISTIC so an LLM that ignores the contract still cannot leak narration
# into video_prompts. Real narration lives in narration.json (the narration agent →
# one consistent TTS voice). Matches [对白] up to the next section header [音效].
_DIALOGUE_SECTION_RE = re.compile(r"\[对白\][\s\S]*?(?=\n\[音效\]|\Z)")


def _force_empty_dialogue_section(prompt_text: str) -> str:
    """Replace the [对白] section body with the canonical '本 shot 无对白'."""
    return _DIALOGUE_SECTION_RE.sub("[对白]\n本 shot 无对白", prompt_text, count=1)


def _grid_geometry(n: int) -> tuple[int, int, str, str]:
    """(cols, rows, last_panel_pos_zh, gray_note_zh) for the storyboard sheet —
    mirrors keyframe's _grid_dims so the [参考图] text matches the actual pixels
    (the old hardcoded "第 N 格 = 右下" was false for N=5, whose bottom-right is
    a gray filler cell)."""
    cols, rows = {
        1: (1, 1), 2: (2, 1), 3: (3, 1),
        4: (2, 2), 5: (3, 2), 6: (3, 2),
    }.get(n, (3, 2))
    col, row = (n - 1) % cols, (n - 1) // cols
    if rows == 1:
        pos = "最右" if (cols > 1 and col == cols - 1) else ("左起第 %d 格" % (col + 1) if cols > 1 else "唯一一格")
    else:
        col_name = {0: "左", 1: "中" if cols == 3 else "右", 2: "右"}[col]
        pos = ("上排" if row == 0 else "下排") + col_name
    gray = "；右下角为纯灰填充格，不是分格" if (n == 5) else ""
    return cols, rows, pos, gray


def _build_role_table(
    shot: ShotIntent,
    visual_pack,
    char_ids_present: list[str],
    story: StoryOutput,
) -> str:
    """Compact [参考图] table. The video model is fed ONLY the storyboard sheet
    (a photoreal char anchor would trip ARK's real-person filter), so [Image 1] =
    the storyboard. The sheet is briefed as an APPEARANCE authority (identity +
    per-panel looks) — NOT as a timeline (video models don't parse panel grids
    temporally; beat order lives in the [镜头]/[时间轴] text). Character lines are
    a cast LIST only; the LLM adds ≤15字 visible-feature tags per the [参考图]
    contract (the old full look_description repaste was a second source of truth
    that could contradict the sheet)."""
    n_panels = len(shot.panels)
    cols, rows, last_pos, gray_note = _grid_geometry(n_panels)
    lines = [
        f"[Image 1]：本镜头的分镜网格图 —— {n_panels} 个分格按 {cols}×{rows} 网格排列，"
        f"阅读顺序先上排后下排、每排从左到右（第 1 格 = 左上，第 {n_panels} 格 = {last_pos}{gray_note}）。"
        f"这张图是全片外观的唯一权威：每格中角色的脸 / 发型 / 服装 / 体型与场景样貌即为标准，全片保持一致；"
        f"[镜头]/[时间轴] 中的 镜头N 对应第 N 格的内容。"
        f"每格左上角的白色编号与格间白线仅是分格索引，不是画面内容 —— 视频中不得再现任何编号、文字或网格线。"
    ]
    if char_ids_present:
        # Bare cast list only — the ≤15字 tag-writing instruction lives in the
        # [参考图] section contract, NOT here (the table is pasted verbatim into
        # the final Seedance prompt; meta-instructions must not ship in it).
        lines.append(
            "本 shot 出场角色：" + "、".join(f"`{cid}`" for cid in char_ids_present)
        )
    return "\n".join(lines)


def _build_user_prompt(
    *, shot, story, role_table, active_guidance,
) -> str:
    # Spoken-dialogue language is NOT hard-matched: ``story.dialogue_language`` is a
    # free-form string the story agent extracted from the user goal / setting. We only
    # interpolate it into the [对白] rule as text and let the model write the lines in
    # that language (Seedance pronounces whatever language the [对白] text is in).
    # Empty (legacy story.json without the field) → keep each line in the language it
    # was already written in, verbatim — never translate to Chinese.
    _lang = (getattr(story, "dialogue_language", "") or "").strip()
    dialogue_lang_rule = (
        f"台词必须用 **{_lang}** 书写（本片对白语言；Seedance 按台词文字的语言发音）"
        if _lang
        else "台词必须原样照抄 dialogue 字段里的文字、保留其本来的语言，逐字不翻译"
        "（下游按台词文字的语言发音）"
    )
    # [对白] is built STRICTLY from panel.dialogue. When NO panel carries dialogue,
    # the section MUST be an explicit "本 shot 无对白" — the LLM must NOT invent
    # narrator 旁白 / 科普解说. Inventing it fed the video model lines to read aloud
    # (a different random voice per shot, garbled), which is NOT what foley should be.
    # All voiceover narration is added downstream by the narration agent (one
    # consistent TTS voice), never written into the Seedance prompt.
    has_dialogue = any((getattr(p, "dialogue", None) or "").strip() for p in shot.panels)
    if has_dialogue:
        dialogue_contract = (
            "- [对白]: 先为每位说话角色写一行 `<speaker_id>（<可见外形锚>）音色：<voice_description>` "
            "—— 外形锚同 ≤15 字标签规则（voice_description 为空则整行跳过）。然后**只**列【panel.dialogue 字段里实际有台词的 panel】："
            "`镜头N: <speaker_id>：\"<台词>\"`；若该句的说话者不该在画面开口（如第一人称内心独白），写成 `镜头N(画外): <speaker_id>：\"<台词>\"`。"
            f"{dialogue_lang_rule}。**只搬运 panel.dialogue 里真实存在的台词，严禁自行编造或补写任何旁白 / 解说 / 画外科普词** —— "
            "任何旁白都由下游独立配音环节统一生成，写在这里只会被视频模型当成台词朗读。"
        )
    else:
        dialogue_contract = (
            "- [对白]: 本 shot 所有 panel 均无 dialogue。本段**必须原样只输出一行**「本 shot 无对白」，"
            "**严禁生成任何台词 / 旁白 / 解说 / 画外音 / 科普解说词**。视频模型只做环境音与 foley、画面人物一律不开口；"
            "所有科普旁白由下游独立配音环节(TTS)统一生成，绝不在此处编写（写在这里会被视频模型朗读、且每镜音色随机不统一）。"
        )
    return f"""Write a video-generation prompt for the shot below.

**分工铁律（最高优先级）**：随提示词附带的 [Image 1] 分镜网格图是**画面外观的唯一权威**——人物长相 / 服装 / 场景 / 构图 / 光照全部以图为准。你没有看过这张图，文本中任何静态外观描写都是盲猜，可能与图冲突并导致画面漂移。因此正文**只写图带不了的信息**：拍序、运动与状态变化、表演（表情变化）、声音与台词。不要重新描述环境、服装、构图、光向、色温、焦段。

**语言**：骨架全中文（Seedance 是中文模型）。例外：① `[Image N]` 标记原样保留（下游转 `@图片N`）；② [对白] 引号内台词按本片对白语言书写。除此之外正文不写英文词句。
**时间**：全程不写秒数 / 时间戳 / 时长，拍序一律用 镜头N（官方：模型对精确时间支持不稳定，强行限时会致画面异常）。

Output the prompt with EXACTLY these sections IN THIS ORDER (中文小标题原样输出):
[设定]
[风格]
[参考图]
[镜头]
[物理]
[时间轴]
[对白]
[音效]
[约束]

Section contracts（每节 = 它承载的信息类型 + 排除项）:
- [设定]: 1-2 句提炼 setting 的时代 / 地域 / 族群 / 语言氛围（供选角与口音方向）。不写景物、服装、建筑描述（图已携带）。
- [风格]: 媒介词逐字照抄 `=== STYLE ANCHOR ===` 开头声明的媒介（唯一权威源，如 "2D 手绘动漫" / "手绘中国传统写意水墨动画"）+ 至多一句全片情绪基调。不写焦段 / 光圈 / 色温 / 画质套话 / 调色板细节（图已携带）。
- [参考图]: 先原样粘贴下方预建的 [Image 1] 表，然后每位出场角色一行「角色 `id`：<标签>」—— 标签 = 从 STORY CONTEXT 的 look_description 提炼的 ≤15 字最显眼可见特征（性别 + 年龄段 + 一个标志物），用于把文本中的名字绑到图中正确的人。不引用表外的 [Image N]，不展开完整外形描述。
- [镜头]: 每 panel 一块，`镜头N` 开头，只写两件事：(a) **景别演进** —— 起幅景别 → 落幅景别，各带主体（如 "全景起幅 … 落幅塞翁面部近景"；有明确视点关系时可加 过肩 / POV，没有就不写）；(b) **一个运镜**，写成 起幅 + 运镜 + 落幅 的单条直接指令，类型从 推 / 拉 / 摇 / 横移 / 跟拍 / 环绕 / 升降 / 俯冲 / 急摇 / 固定 中选**最贴合该拍能量**的 —— 动作 / 追逐 / 坠落拍用 跟拍 / 俯冲 / 环绕 / 急速横移（镜头参与动作，禁配"缓慢"）；建立 / 空镜用缓慢平移 / 升降；对话 / 情绪拍用 固定 / 缓慢微推（这类拍慢是对的）。排除：光向 / 色温 / 焦段 / 场景内容（图已携带）；矛盾修饰叠加；"平稳丝滑无抖动"类阻尼尾巴。
- [物理]: 1-2 句，贴本 shot 主导动作写重量与惯性（如 持械有挥砍惯性 / 奔马蹄下有反作用力）；高爆发动作拆成连贯可控的中小幅度连续动作。不写通用物理课；人体结构归 [约束]。
- [时间轴]: 每 panel 一块，`镜头N` 开头，**一拍一个主焦点**，按此骨架写：谁（首次提及带 ≤15 字可见特征，之后直呼）→ 用哪个肢体部位做什么（幅度 / 速度 / 力度，如 "右手猛地收紧缰绳"）→ 一个关键表情变化（落到具体面部 / 身体细节：蹙眉、喉结滚动、肩线下塌；不写"看起来很痛苦"类抽象词）→ 与下一拍的惯性承接。融入 ACTIVE GUIDANCE 的题材语汇。排除：环境 / 背景 / 构图 / 光照重绘（图已携带）；该尺度渲染不出的微细节（尘粒 / 汗珠级 —— 每条微指令都是畸变入口）；次要角色至多一笔带过。
{dialogue_contract}
- [音效]: 每 panel 一行，`镜头N` 开头，只写声音事件（从题材 guidance 的 SFX 语汇取材）。
- [约束]: 收尾 1-2 句质量负向：面部清晰稳定、五官不畸变、人体结构与比例正常、动作连贯不抖帧；可加一句贴本 shot 主体的（如 多角色同框五官 / 比例独立不串脸）。不复述其它 section。

=== SHOT ===
{json.dumps(shot.model_dump(mode="json"), ensure_ascii=False, indent=2)}

=== WORLD SETTING (提炼进 [设定]，不要整段照抄) ===
{story.setting}

=== STYLE ANCHOR (the visual MEDIUM stated at its START is authoritative — copy it verbatim into [风格]) ===
{story.style_anchor}

=== STORY CONTEXT (characters + locations for lookup) ===
{json.dumps({
    "characters": [c.model_dump(mode="json") for c in story.characters],
    "locations": [l.model_dump(mode="json") for l in story.locations],
}, ensure_ascii=False, indent=2)}

=== PRE-BUILT [Image N] ROLE TABLE (paste verbatim into [参考图]) ===
{role_table}

=== ACTIVE GUIDANCE DOCS (vocabularies / rhythm / SFX — integrate ALL coherently) ===
{active_guidance}
"""


# Minimal on purpose: ALL section rules live in _build_user_prompt's contracts —
# a single copy. (The old system prompt duplicated the camera / no-seconds /
# language rules; the two copies drifted apart and its micro-detail example
# contradicted the [时间轴] anti-bombardment rule.)
_SHOT_PROMPT_SYSTEM = """You are a prompt engineer crafting video-generation prompts for Seedance 2.0 (a Chinese-native video model). The prompt pairs with an ordered image set referenced as `[Image 1]`, `[Image 2]`, ... (1-based, matching image order).

Write only the prompt itself — no preamble, no explanation, no code fences.

Register: verb-driven, physically concrete language for everything that MOVES (body, camera, environment); the attached reference image owns everything that doesn't. Multi-category panels: weave the categories into one beat, don't split sub-sections. The section contracts in the user message are the single copy of all rules — follow them exactly.
"""
