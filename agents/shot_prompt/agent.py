"""ShotPromptAgent — per-shot Seedance video-gen prompt crafter (agents/ FORM).

Sits MID-chain: story BRAIN -> keyframe_sheet -> shot_prompt -> clip. From the
loose-in upstream story + keyframe-sheet JSON, it authors ONE Seedance prompt
per shot — the verified 9-section Chinese contract
([设定] [风格] [参考图] [镜头] [物理] [时间轴] [对白] [音效] [约束]) — and pairs
each with the shot's storyboard SHEET image ref.

GENERATION MODEL (ported from sub_agents/shot_prompt, but folded into ONE
agents/ execution):
  1. A lightweight LLM "shot-extraction" pass re-reads the loose-in story +
     keyframes JSON and re-emits a normalized per-shot plan (shot_id, ordered
     panels with categories / dialogue / characters_present, setting,
     style_anchor, the cast look-tags). This is the loose-in re-read (CLAUDE.md
     §7) — NO Python key-access on the upstream payloads; the LLM is the sole
     reader of their shapes.
  2. asyncio.gather: one authoring LLM call PER shot (the same fan-out the
     sub_agents pipeline did at orchestration level, here internal to one
     execution). Each call writes that shot's 9 sections.
  3. Python post-processing on the agent's OWN output, per shot:
       * pre-pend the deterministic [参考图] role/grid table (matching the
         storyboard sheet's actual grid geometry),
       * force the [对白] section to the canonical "本 shot 无对白" when the shot
         has no dialogue (deterministic guard so an LLM that ignores the
         contract still cannot leak invented narration into the video prompt),
       * append the deterministic no-text + conditional-audio negatives so the
         saved prompt IS the full prompt (single source of truth).

This is pure LLM + Python text assembly — NO materializer / image / video
service. The clip stage downstream consumes ``video_image_refs`` + ``text_prompt``.
"""

from __future__ import annotations

from .. import output_language as _OUT_LANG

import asyncio
import json
import logging
import re
from typing import Any

from .._shot_craft.brain_common import CATEGORY_LIST
from .._shot_craft.categories import ShotCategory
from .._shot_craft.story_schema import NARRATOR_SPEAKER_IDS
from ..base_agent import BaseAgent as LLMBaseAgent
from .guidance_loader import active_categories_for_shot_panels, load_guidance
from .schema import ShotPromptAgentInput, ShotPromptItem, ShotPromptOutput

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Deterministic negatives — appended to EVERY shot prompt so the saved prompt
# IS the full prompt (single source of truth; edit here, nowhere else). We burn
# our own controlled subtitles downstream, so the generator must output clean
# frames with no baked-in text. Official Seedance: 无 API 参数可关字幕 — a negative
# phrase only lowers the probability. (Ported verbatim from sub_agents.)
# ---------------------------------------------------------------------------

_NEG_NO_TEXT = (
    "保持无字幕，画面中不得出现任何字幕 / 台词字幕 / 说明文字 / 标题 / 水印 / "
    "Logo / 标志 / 品牌标识 / 叠加文字。"
)
# Brand-mark variant — used when the shot INTENTIONALLY features a brand
# logo / wordmark / branded product (ad end-card, hero product carrying its
# own mark). The blanket ban above would contradict the shot's own content
# ([镜头]/[时间轴] direct the logo on screen) and risk the model scrubbing
# the mark off the product; this variant keeps every anti-slop clause but
# scopes the mark to EXACTLY what the reference images carry. agents/-only
# intentional delta vs sub_agents (see test_sub_agents_port_drift_guards).
_NEG_NO_TEXT_BRAND_MARK = (
    "保持无字幕，画面中不得出现任何字幕 / 台词字幕 / 说明文字 / 标题 / 水印 / "
    "叠加文字；品牌 LOGO / 品牌标识仅允许以参考图中的原样出现，不得新增、改写或"
    "变形任何其他标志与文字。"
)
# Audio negative is CONDITIONAL on whether this shot actually has dialogue
# (ported verbatim from sub_agents — these are PROMPT-level suppressions, not
# API knobs; generate_audio stays ON at the clip stage either way):
#  - has dialogue  → on-screen speakers lip-sync; (画外)-marked narration must NOT
#                    move any on-screen mouth (the [对白] section marks VO lines).
#  - no dialogue   → SUPPRESS all human speech (Seedance otherwise invents
#                    gibberish foreign-language voices for on-screen people —
#                    empirically observed on the sample renders; the blank [对白]
#                    section alone does not stop it); keep ambient/foley sound.
# sub_agents has a third presenter-dubbed path (news/ad anchor mouths moving,
# voice muted) driven by the orchestrator's genre mode; this agent is genre-blind
# (loose-in: story+keyframes JSON only), so that path has no signal here and is
# deliberately not ported.
_NEG_AUDIO_DIALOGUE = (
    "对白只用声音表达，绝不烧录成画面可见文字；画面内开口说话的角色口型同步，"
    "标注（画外）的旁白不让任何画面角色动口。"
)
_NEG_AUDIO_NO_SPEECH = (
    "音频：画面中所有人物均不说话；不要生成任何人物说话的人声 / 对白 / 配音 / 旁白人声"
    "（尤其不要日语、韩语或任何外语人声）；只保留环境背景音、动作音效与 foley"
    "（如水流、脚步、布料与器械轻响、室内/公园环境音等）。"
)


# ---------------------------------------------------------------------------
# Deterministic [对白] guard. A no-dialogue shot must NEVER ship invented 旁白 to
# the video model — Seedance reads it aloud (a different random voice per shot,
# often garbled). The no-invent rule is stated in the section contract; this
# regex makes it DETERMINISTIC so an LLM that ignores the contract still cannot
# leak narration into the prompt. Matches [对白] up to the next header [音效].
# ---------------------------------------------------------------------------

_DIALOGUE_SECTION_RE = re.compile(r"\[对白\][\s\S]*?(?=\n\[音效\]|\Z)")


def _force_empty_dialogue_section(prompt_text: str) -> str:
    """Replace the [对白] section body with the canonical '本 shot 无对白'."""
    return _DIALOGUE_SECTION_RE.sub("[对白]\n本 shot 无对白", prompt_text, count=1)


# Speaker ids that denote off-screen NARRATION rather than on-screen character
# speech. Narration is the Voiceover stage's job (a separate clean TTS pass) —
# it must NEVER reach the video model, or Seedance voices it into the clip and it
# then DOUBLES with the pipeline VO (overlapping / garbled narration). The
# upstream ``dialogue`` field stores narration as ``"narrator: <text>"`` lines
# mixed in with real character dialogue, so we strip those here at the boundary.
# Imported from the schema module — see NARRATOR_SPEAKER_IDS there for why the
# evaluator and this stage must agree on the set.
_NARRATOR_SPEAKERS = NARRATOR_SPEAKER_IDS


def _strip_narrator_dialogue(dialogue: str) -> str:
    """Drop narrator/narration lines from a panel's dialogue, keeping only
    on-screen character speech. A line is ``"<speaker_id>: <text>"`` (half- or
    full-width colon); lines whose speaker is a narrator id are removed."""
    kept: list[str] = []
    for line in (dialogue or "").splitlines():
        s = line.strip()
        if not s:
            continue
        head = re.split(r"[:：]", s, maxsplit=1)[0].strip().lower()
        if head in _NARRATOR_SPEAKERS:
            continue
        kept.append(line)
    return "\n".join(kept)


# ---------------------------------------------------------------------------
# Grid geometry for the [参考图] table — mirrors the keyframe-sheet sheet layout
# so the table text matches the actual rendered pixels. (Ported from
# sub_agents/shot_prompt::_grid_geometry.)
# ---------------------------------------------------------------------------

def _grid_geometry(n: int) -> tuple[int, int, str, str]:
    """(cols, rows, last_panel_pos_zh, gray_note_zh) for the storyboard sheet."""
    cols, rows = {
        1: (1, 1), 2: (2, 1), 3: (3, 1),
        4: (2, 2), 5: (3, 2), 6: (3, 2),
    }.get(n, (3, 2))
    col, row = (n - 1) % cols, (n - 1) // cols
    if rows == 1:
        pos = (
            "最右" if (cols > 1 and col == cols - 1)
            else ("左起第 %d 格" % (col + 1) if cols > 1 else "唯一一格")
        )
    else:
        col_name = {0: "左", 1: "中" if cols == 3 else "右", 2: "右"}[col]
        pos = ("上排" if row == 0 else "下排") + col_name
    gray = "；右下角为纯灰填充格，不是分格" if (n == 5) else ""
    return cols, rows, pos, gray


def _build_role_table(n_panels: int, char_ids_present: list[str]) -> str:
    """Compact [参考图] table briefing [Image 1] = the storyboard sheet as the
    appearance authority (identity + per-panel looks), NOT a timeline. The cast
    line is a bare LIST; the ≤15字 tag-writing instruction lives in the [参考图]
    section contract (the table is pasted verbatim into the final prompt, so
    meta-instructions must not ship in it). (Ported from sub_agents.)"""
    cols, rows, last_pos, gray_note = _grid_geometry(n_panels)
    lines = [
        f"[Image 1]：本镜头的分镜网格图 —— {n_panels} 个分格按 {cols}×{rows} 网格排列，"
        f"阅读顺序先上排后下排、每排从左到右（第 1 格 = 左上，第 {n_panels} 格 = {last_pos}{gray_note}）。"
        f"这张图是全片外观的唯一权威：每格中角色的脸 / 发型 / 服装 / 体型与场景样貌即为标准，全片保持一致；"
        f"[镜头]/[时间轴] 中的 镜头N 对应第 N 格的内容。"
        f"每格左上角的白色编号与格间白线仅是分格索引，不是画面内容 —— 视频中不得再现任何编号、文字或网格线。"
    ]
    if char_ids_present:
        lines.append(
            "本 shot 出场角色：" + "、".join(f"`{cid}`" for cid in char_ids_present)
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Shot-extraction pass — re-emit the normalized per-shot plan (loose-in re-read)
# ---------------------------------------------------------------------------

_SHOT_EXTRACT_SYSTEM = (
    "You read a story plan + a keyframe-sheet plan and RE-EMIT a normalized, "
    "ordered per-shot plan that the per-shot prompt author will consume. You do "
    "NOT write the video prompt here — you only extract structure.\n\n"
    "=== INPUT FORMAT ===\n"
    "Both upstreams arrive as RAW JSON TEXT BLOBS. Do NOT assume field names in "
    "advance — READ the JSON and reason from its shape. The STORY typically "
    "carries content.setting, content.style_anchor, content.dialogue_language, "
    "content.characters[] (id, role, look_description, on_screen), "
    "content.shots[] (shot_id, primary_location, panels[] with categories, "
    "moment_description, dialogue, characters_present). The KEYFRAMES carry "
    "per-shot storyboard sheets (shot_visuals keyed by shot_id, each with "
    "re-emitted panels). Use the story as the structural source of truth for "
    "shots/panels/dialogue; the keyframes confirm shot ids.\n\n"
    "=== OUTPUT ===\n"
    "JSON only, no markdown, EXACTLY this shape:\n"
    "{\n"
    '  "setting": "<the story setting text>",\n'
    '  "style_anchor": "<the story style_anchor text VERBATIM>",\n'
    '  "dialogue_language": "<the story dialogue_language; \\"\\" if absent>",\n'
    '  "characters": [\n'
    '    {"id": "<character id>", "identity_tag": '
    '"<=15 chars: gender + age band + ONE distinguishing garment or prop, e.g. 女童穿黄连衣裙 / 老年男穿白背心. This is a NAME-BINDING label, not a portrait: never reproduce body, face, skin, hair-length or limb detail for ANY character>", '
    '"voice_description": "<that character\'s voice_description copied '
    'VERBATIM; \\"\\" if the story has none>"}\n'
    "  ],\n"
    '  "shots": [\n'
    "    {\n"
    '      "shot_id": "sh_001",\n'
    '      "primary_location": "<location id>",\n'
    '      "features_brand_mark": "<boolean — true ONLY when this shot\'s '
    "intended content includes a brand logo / wordmark / branded product "
    "surface (e.g. an ad's logo end-card, or a hero product visibly carrying "
    'its own brand mark per the story\'s props); false otherwise>",\n'
    '      "cast_present": ["<ordered unique ON-SCREEN character ids across this '
    "shot's panels — EXCLUDE voice-only (on_screen==false) characters>\"],\n"
    '      "panels": [\n'
    "        {\n"
    '          "panel_index": 1,\n'
    '          "categories": ["<one or more ShotCategory enum values>"],\n'
    '          "moment_description": "<the panel\'s moment>",\n'
    '          "dialogue": "<\'<speaker_id>: <text>\' verbatim, or empty string '
    "if the panel is silent>\",\n"
    '          "characters_present": ["<in-frame subject ids for this panel>"]\n'
    "        }\n"
    "      ]\n"
    "    }\n"
    "  ]\n"
    "}\n\n"
    "Rules: shots in story order; panels in time order with 1-based panel_index. "
    "Copy ids / dialogue / categories VERBATIM (do not translate dialogue, do "
    "not invent dialogue). cast_present is the ordered unique union of each "
    "panel's on-screen characters_present (drop voice-only / on_screen==false "
    "characters and props). `characters` lists every ON-SCREEN character once "
    "with a SHORT `identity_tag` (distilled per the schema above — never a full "
    "physical description) AND its `voice_description` copied VERBATIM from "
    "the story (the per-shot author distills each name's ≤15-char identity tag "
    "from the look, and casts the 音色 line from the voice — NOT optional; "
    "emit voice_description as \"\" only when the story truly has none). Use "
    "the EXACT ShotCategory enum values below; if a "
    "panel's category is unclear, pick the closest single value.\n\n"
    f"ShotCategory enum (use these exact values):\n{CATEGORY_LIST}\n"
)


# ---------------------------------------------------------------------------
# Per-shot authoring pass — the verified 9-section Seedance prompt CRAFT
# (ported from sub_agents/shot_prompt::_build_user_prompt + _SHOT_PROMPT_SYSTEM).
# ---------------------------------------------------------------------------

_SHOT_PROMPT_SYSTEM = (
    "You are a prompt engineer crafting video-generation prompts for Seedance "
    "2.0 (a Chinese-native video model). The prompt pairs with an ordered image "
    "set referenced as `[Image 1]`, `[Image 2]`, ... (1-based, matching image "
    "order).\n\n"
    "Write only the prompt itself — no preamble, no explanation, no code "
    "fences.\n\n"
    "Register: verb-driven, physically concrete language for everything that "
    "MOVES (body, camera, environment); the attached reference image owns "
    "everything that doesn't. Multi-category panels: weave the categories into "
    "one beat, don't split sub-sections. The section contracts in the user "
    "message are the single copy of all rules — follow them exactly.\n\n"
    "VISIBILITY TEST — every phrase must be seeable by the camera, hearable in "
    "the mix, or observable as motion. Hollow evaluator / feel-words that fail "
    "it (cinematic, epic, stunning, dynamic, atmospheric, 电影感, 大气, 唯美, "
    "震撼, 高级感, and the like) are banned: replace each with the ONE observable "
    "choice that earns it — a camera move, a body motion, or a sound event — or "
    "delete it. Do not summon quality with adjectives; show it with actions."
)


class ShotPromptAgent(LLMBaseAgent[ShotPromptAgentInput, ShotPromptOutput]):

    async def generate(
        self,
        input_data: ShotPromptAgentInput,
        *,
        rework_notes: str = "",
    ) -> ShotPromptOutput:
        """Extract the normalized per-shot plan (loose-in re-read), then fan out
        one authoring LLM call per shot with ``asyncio.gather``, then run the
        deterministic Python post-processing per shot."""
        plan = await self._extract_shot_plan(input_data, rework_notes)
        shots = plan.get("shots") or []
        if not shots:
            # No shots to craft — emit an empty package; the evaluator surfaces
            # the empty content as a structural error (rework / replan upstream).
            return ShotPromptOutput()

        setting = str(plan.get("setting", "") or "")
        style_anchor = str(plan.get("style_anchor", "") or "")
        dialogue_language = str(plan.get("dialogue_language", "") or "")
        if _OUT_LANG.FORCED:
            # The deliverable's language is a deployment policy, not a story
            # choice (agents/output_language.py). Pinned here as well as in the
            # brains because the empty-value branch below hands the decision to
            # whatever language the dialogue string was written in.
            dialogue_language = _OUT_LANG.NAME
        # id -> {look, voice}: [参考图] binds each name to the right person in the
        # sheet via a SHORT identity tag, and [对白] casts each speaker's 音色 line
        # from voice_description. The extraction pass distils the tag itself.
        #
        # The tag used to be the story's ``look_description`` copied VERBATIM. That
        # made Gemini reproduce a full physical description of every character, and
        # for a MINOR character it reliably tripped the safety layer: the call came
        # back with finish_reason=PROHIBITED_CONTENT and empty content, 4 attempts
        # in a row (2026-09-10; 17 of the booth's 27 failures). Isolated to one
        # field — a bisect on the live '爷爷在阳台上种了一棵小番茄' run showed the block
        # follows the pairing "character marked as a child" x "any appearance text",
        # and softening the WORDING does not help (6 rewrites, incl. clothing-only
        # with zero body parts, all blocked; the same detail on a 26-year-old
        # passes). Asking for a short name-binding label instead removes the
        # requirement to reproduce anyone's appearance and the call goes through —
        # which is also all the authoring pass ever wanted ("不展开完整外形描述").
        char_looks: dict[str, dict[str, str]] = {
            str(c.get("id", "") or "").strip(): {
                "look": str(c.get("identity_tag", "") or "").strip(),
                "voice": str(c.get("voice_description", "") or "").strip(),
            }
            for c in (plan.get("characters") or [])
            if isinstance(c, dict) and str(c.get("id", "") or "").strip()
        }
        sheet_by_scope = self._index_sheets_by_shot(input_data.storyboard_sheets)

        items = await asyncio.gather(*(
            self._author_one_shot(
                shot=shot,
                setting=setting,
                style_anchor=style_anchor,
                dialogue_language=dialogue_language,
                char_looks=char_looks,
                sheet_by_scope=sheet_by_scope,
            )
            for shot in shots
        ))

        output = ShotPromptOutput(content=[it for it in items if it is not None])
        return output

    # ------------------------------------------------------------------
    # Pass 1 — shot extraction (loose-in re-read of both upstreams)
    # ------------------------------------------------------------------

    async def _extract_shot_plan(
        self,
        input_data: ShotPromptAgentInput,
        rework_notes: str,
    ) -> dict[str, Any]:
        user = (
            "Read the upstream story + keyframe-sheet JSON below and RE-EMIT the "
            "normalized per-shot plan in the exact shape from the system "
            "prompt.\n\n"
            "=== STORY (raw JSON) ===\n"
            f"{input_data.story_json_text}\n"
            "=== END STORY ===\n\n"
            "=== KEYFRAMES (raw JSON) ===\n"
            f"{input_data.keyframes_json_text}\n"
            "=== END KEYFRAMES ===\n\n"
            "Return JSON only."
        )
        if rework_notes:
            user += self._rework_section(rework_notes)
        raw = await self.llm.chat_json(_SHOT_EXTRACT_SYSTEM, user)
        return raw if isinstance(raw, dict) else {}

    @staticmethod
    def _index_sheets_by_shot(sheets) -> dict[str, str]:
        """Map shot_id -> storyboard sheet path via each ref's ``shot:sh_NNN``
        scope (the keyframe-sheet stage's per-shot sys_id scope)."""
        out: dict[str, str] = {}
        for ref in sheets or []:
            scope = (getattr(ref, "scope", "") or "").strip()
            path = (getattr(ref, "path", "") or "").strip()
            if not path:
                continue
            shot_id = scope.split("shot:", 1)[1].strip() if "shot:" in scope else ""
            if shot_id:
                out[shot_id] = path
        return out

    # ------------------------------------------------------------------
    # Pass 2 — per-shot authoring (the 9-section CRAFT) + Python post-process
    # ------------------------------------------------------------------

    async def _author_one_shot(
        self,
        *,
        shot: dict[str, Any],
        setting: str,
        style_anchor: str,
        dialogue_language: str,
        char_looks: dict[str, str],
        sheet_by_scope: dict[str, str],
    ) -> ShotPromptItem | None:
        shot_id = str(shot.get("shot_id", "") or "").strip()
        panels = shot.get("panels") or []
        if not shot_id or not panels:
            return None

        # Strip narrator/narration lines from every panel's dialogue BEFORE the
        # video-prompt is built. Narration is the downstream Voiceover stage's job;
        # leaving it in ``dialogue`` makes the video model voice it (which then
        # doubles with the pipeline VO). Only on-screen character speech survives,
        # so ``has_dialogue`` and the shot JSON handed to the LLM stay narration-free.
        panels = [
            {**p, "dialogue": _strip_narrator_dialogue(str(p.get("dialogue", "") or ""))}
            for p in panels
        ]
        shot = {**shot, "panels": panels}

        # Per-panel categories → active guidance docs for this shot.
        panel_categories = [self._coerce_categories(p.get("categories")) for p in panels]
        active = active_categories_for_shot_panels(panel_categories)
        active_guidance = load_guidance(active)

        # Cast list (on-screen ids) for the [参考图] table.
        cast_present = [
            str(c).strip() for c in (shot.get("cast_present") or []) if str(c).strip()
        ]
        role_table = _build_role_table(len(panels), cast_present)
        # identity_tag + voice_description per on-screen cast member —
        # [参考图] distills each name's ≤15字 identity tag from the look;
        # [对白] casts each speaker's 音色 line from the voice. The contracts
        # reference "STORY CONTEXT"; without this block the author had
        # nothing to read and either omitted or fabricated both.
        def _ctx_line(cid: str) -> str:
            info = char_looks.get(cid) or {}
            look = info.get("look") or "(identity_tag missing upstream)"
            voice = info.get("voice") or ""
            return f"- `{cid}`: {look}" + (f"｜voice_description: {voice}" if voice else "")
        story_context = "\n".join(
            _ctx_line(cid) for cid in cast_present
        ) or "(no on-screen cast in this shot)"

        has_dialogue = any(
            (str(p.get("dialogue", "") or "").strip()) for p in panels
        )
        user_prompt = self._build_shot_user_prompt(
            shot=shot,
            setting=setting,
            style_anchor=style_anchor,
            dialogue_language=dialogue_language,
            role_table=role_table,
            story_context=story_context,
            active_guidance=active_guidance,
            has_dialogue=has_dialogue,
        )

        raw_text = await self.llm.chat_text(
            system_prompt=_SHOT_PROMPT_SYSTEM,
            user_prompt=user_prompt,
        )
        body = (raw_text or "").strip()

        # Deterministic [对白] guard for no-dialogue shots — keeps a no-dialogue
        # shot's [对白] genuinely empty so Seedance generates NO voice for it
        # (voice follows the content; there is no separate audio path to pick).
        if not has_dialogue:
            body = _force_empty_dialogue_section(body)

        # Brand-mark shots (extraction-pass judgment, same pattern as the
        # conditional audio negative) get the logo-exempt no-text variant so
        # the negative doesn't contradict the shot's own logo content.
        features_brand_mark = bool(shot.get("features_brand_mark"))
        neg = (
            _NEG_NO_TEXT_BRAND_MARK if features_brand_mark else _NEG_NO_TEXT
        ) + " " + (
            _NEG_AUDIO_DIALOGUE if has_dialogue else _NEG_AUDIO_NO_SPEECH
        )

        # The video model is fed ONLY the storyboard sheet for this shot.
        sheet_path = sheet_by_scope.get(shot_id, "")
        video_refs = [sheet_path] if sheet_path else []
        if not video_refs:
            # No matched sheet — keep a placeholder so the >=1 invariant holds;
            # the evaluator's >=1 check still passes and the missing-sheet
            # situation surfaces as an empty path the clip stage will reject.
            video_refs = [f"error: no storyboard sheet matched for {shot_id}"]

        return ShotPromptItem(
            shot_id=shot_id,
            text_prompt=body + "\n\n" + neg,
            video_image_refs=video_refs,
        )

    @staticmethod
    def _coerce_categories(raw) -> list[ShotCategory]:
        """Coerce a panel's category strings to ShotCategory, dropping unknowns."""
        out: list[ShotCategory] = []
        for v in raw or []:
            try:
                out.append(ShotCategory(str(v)))
            except ValueError:
                logger.warning("[ShotPromptAgent] unknown category %r — skipped", v)
        return out

    def _build_shot_user_prompt(
        self,
        *,
        shot: dict[str, Any],
        setting: str,
        style_anchor: str,
        dialogue_language: str,
        role_table: str,
        story_context: str,
        active_guidance: str,
        has_dialogue: bool,
    ) -> str:
        _lang = (dialogue_language or "").strip()
        dialogue_lang_rule = (
            f"台词必须用 **{_lang}** 书写（本片对白语言；Seedance 按台词文字的语言发音）"
            if _lang
            else "台词必须原样照抄 dialogue 字段里的文字、保留其本来的语言，逐字不翻译"
            "（下游按台词文字的语言发音）"
        )
        if has_dialogue:
            dialogue_contract = (
                "- [对白]: 先为每位说话角色写一行 `<speaker_id>（<可见外形锚>）音色：<voice_description>` "
                "—— 外形锚直接用该角色的 identity_tag（voice_description 为空则整行跳过）。然后**只**列【panel.dialogue 字段里实际有台词的 panel】："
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
- [参考图]: 先原样粘贴下方预建的 [Image 1] 表，然后每位出场角色一行「角色 `id`：<标签>」—— 标签直接用 STORY CONTEXT 里给出的 identity_tag（已是 ≤15 字的性别 + 年龄段 + 一个标志物），用于把文本中的名字绑到图中正确的人。不引用表外的 [Image N]，不自行展开完整外形描述。
- [镜头]: 每 panel 一块，`镜头N` 开头，只写两件事：(a) **景别演进** —— 起幅景别 → 落幅景别，各带主体（如 "全景起幅 … 落幅塞翁面部近景"；有明确视点关系时可加 过肩 / POV，没有就不写）；(b) **一个运镜**，写成 起幅 + 运镜 + 落幅 的单条直接指令，类型从 推 / 拉 / 摇 / 横移 / 跟拍 / 环绕 / 升降 / 俯冲 / 急摇 / 固定 中选**最贴合该拍能量**的 —— 动作 / 追逐 / 坠落拍用 跟拍 / 俯冲 / 环绕 / 急速横移（镜头参与动作，禁配"缓慢"）；建立 / 空镜用缓慢平移 / 升降；对话 / 情绪拍用 固定 / 缓慢微推（这类拍慢是对的）。排除：光向 / 色温 / 焦段 / 场景内容（图已携带）；矛盾修饰叠加；"平稳丝滑无抖动"类阻尼尾巴。
- [物理]: 1-2 句，贴本 shot 主导动作写重量与惯性（如 持械有挥砍惯性 / 奔马蹄下有反作用力）；高爆发动作拆成连贯可控的中小幅度连续动作。不写通用物理课；人体结构归 [约束]。
- [时间轴]: 每 panel 一块，`镜头N` 开头，**一拍一个主焦点**，按此骨架写：谁（首次提及带 ≤15 字可见特征，之后直呼）→ 用哪个肢体部位做什么（幅度 / 速度 / 力度，如 "右手猛地收紧缰绳"）→ 一个关键表情变化（落到具体面部 / 身体细节：蹙眉、喉结滚动、肩线下塌；不写"看起来很痛苦"类抽象词）→ 与下一拍的惯性承接。融入 ACTIVE GUIDANCE 的题材语汇。排除：环境 / 背景 / 构图 / 光照重绘（图已携带）；该尺度渲染不出的微细节（尘粒 / 汗珠级 —— 每条微指令都是畸变入口）；次要角色至多一笔带过。**无在场角色的空镜 / 建立拍**（画面里没有可表演的人）：骨架退化为「动态环境运动 + 承接下一拍」—— 只写**会动的**环境（如 狼烟升腾 / 云雾飘移 / 马匹低头吃草摆尾 / 旗帜翻卷 / 水面波动 / 落叶飘下），再加一句与下一拍的承接；**仍禁**前景 / 中景 / 后景平面分层、调色板（色彩对比 / 色调 / 暖橙灰蓝之类）、光向 / 光照（一缕金光之类）、构图（图已携带）。一句话：**空镜也只写「变化」不写「样子」**——没有会动的东西就让镜头自己动（运镜在 [镜头] 已给），[时间轴] 该拍可只写「景随镜头缓移，气氛承接下一拍」。
{dialogue_contract}
- [音效]: 每 panel 一行，`镜头N` 开头，只写声音事件（从题材 guidance 的 SFX 语汇取材）。
- [约束]: 收尾 1-2 句质量负向：面部清晰稳定、五官不畸变、人体结构与比例正常、动作连贯不抖帧；可加一句贴本 shot 主体的（如 多角色同框五官 / 比例独立不串脸）。不复述其它 section。

=== SHOT ===
{json.dumps(shot, ensure_ascii=False, indent=2)}

=== WORLD SETTING (提炼进 [设定]，不要整段照抄) ===
{setting}

=== STYLE ANCHOR (the visual MEDIUM stated at its START is authoritative — copy it verbatim into [风格]) ===
{style_anchor}

=== STORY CONTEXT (每位出场角色的 identity_tag + voice_description — [参考图] 直接用 identity_tag 作身份标签，[对白] 从 voice 写音色行；不展开完整外形) ===
{story_context}

=== PRE-BUILT [Image N] ROLE TABLE (paste verbatim into [参考图]) ===
{role_table}

=== ACTIVE GUIDANCE DOCS (vocabularies / rhythm / SFX — integrate ALL coherently) ===
{active_guidance}
"""
