"""Declarative rule registry for VIDEO (rendered shot clip) evaluation.

Mirrors ``keyframe_evaluator.rules`` but for a TEMPORAL artifact. Each ``VideoRule``
is an invariant a generated clip must satisfy + everything the engine needs to
detect a breach (over time-ordered frames + the audio transcript) and hand back a
PROMPT PATCH for the N=1 regen.

Two things differ from the keyframe rules:
  • ``temporal`` — True for defects that APPEAR / WORSEN across frames (the
    video-introduced ones: twins, limb spawning, flicker, drift, jitter…). The
    engine compares early-vs-late frames and the source storyboard for these.
  • ``repair_directive`` is a PROMPT PATCH (a constraint to add/strengthen when
    re-rendering the whole shot at its own duration), NOT a localized i2i edit.

Origin rule (decision: upstream defects are warn-only): a defect that is ALSO
visible in the source storyboard ORIGINATES UPSTREAM — the detector marks it
``warning`` (regenerating the shot won't fix what the video faithfully copied
from a bad sheet). Only video-INTRODUCED blocking defects trigger a regen.

The seed set covers the high-frequency Seedance r2v failure modes; append a
``VideoRule`` to add a check (the registry grows over time).
"""
from __future__ import annotations

from dataclasses import dataclass

# categories (for grouping / future filtering)
CAT_IDENTITY = "A_identity"
CAT_ANATOMY = "B_anatomy"
CAT_OBJECT = "C_object"
CAT_TEXT = "D_text"
CAT_MOTION = "E_motion"
CAT_AUDIO = "F_audio"
CAT_STYLE = "G_style"

# evidence tokens (the engine attaches the standard bundle: storyboard + frames +
# story text + prompt + transcript; this tuple documents what each rule leans on).
EV_FRAMES = "frames"            # time-ordered sampled frames of the clip
EV_STORYBOARD = "storyboard"    # the source storyboard sheet (upstream reference)
EV_PROMPT = "prompt_text"       # the original shot text prompt ([镜头]/[时间轴]/[对白]/[约束])
EV_AUDIO = "audio_transcript"   # Whisper transcript of the clip's audio
EV_STORY = "story_text"         # setting / style_anchor / character specs / beats


@dataclass(frozen=True)
class VideoRule:
    id: str
    category: str
    severity: str            # "blocking" | "warning"
    temporal: bool           # True = look ACROSS frames (a video-introduced, regen-worthy mode)
    invariant: str
    check_question: str
    evidence: tuple
    repair_directive: str    # PROMPT PATCH appended to the regen prompt (a constraint, not an i2i edit)


VIDEO_RULES: tuple[VideoRule, ...] = (
    # ─────────────────────────── A: identity ───────────────────────────
    VideoRule(
        id="V01_subject_duplication", category=CAT_IDENTITY, severity="blocking", temporal=True,
        invariant="Each named character/subject appears exactly once unless the storyboard shows duplicates.",
        check_question=("Across the frames, does any single character/subject get duplicated, split into "
                        "two, or spawn a same-face clone (including in the background)? Compare the head/"
                        "subject count to the storyboard for this shot."),
        evidence=(EV_FRAMES, EV_STORYBOARD, EV_STORY),
        repair_directive=("明确画面中每个角色 / 主体只有一个，严禁出现复制 / 分身 / 双胞胎 / 同脸路人；"
                          "主体数量与分镜一致。"),
    ),
    VideoRule(
        id="V07_identity_drift", category=CAT_IDENTITY, severity="blocking", temporal=True,
        invariant="A character's face/hair/costume stays constant across the clip and matches the storyboard.",
        check_question=("Does any character's face / hairstyle / costume morph into a different person "
                        "across the frames (identity drift or flicker)? Compare early vs late frames and "
                        "the storyboard."),
        evidence=(EV_FRAMES, EV_STORYBOARD, EV_STORY),
        repair_directive="全程锁定角色身份：脸 / 发型 / 服装跨帧保持一致，不得变成另一个人；与分镜一致。",
    ),
    # ─────────────────────────── B: anatomy ───────────────────────────
    VideoRule(
        id="V02_extra_limbs_fingers", category=CAT_ANATOMY, severity="blocking", temporal=True,
        invariant="Anatomically correct limb and finger counts throughout, including mid-motion.",
        check_question=("In any frame (especially during motion), do characters grow extra arms / legs / "
                        "hands, or extra / fused fingers?"),
        evidence=(EV_FRAMES,),
        repair_directive=("保持正常人体结构：四肢与手指数目正确，运动中不得长出多余的手 / 脚 / 手指，关节不反向畸变。"),
    ),
    VideoRule(
        id="V08_limb_fusion_clip_vanish", category=CAT_ANATOMY, severity="blocking", temporal=True,
        invariant="Limbs don't fuse with the body/objects, clip through them, or vanish.",
        check_question=("Do limbs merge into the body, pass through objects / other characters, or "
                        "disappear across frames?"),
        evidence=(EV_FRAMES,),
        repair_directive="肢体保持独立、有真实接触边界，不与身体 / 物体融合穿模，不中途消失。",
    ),
    # ─────────────────────────── C: object / environment ───────────────────────────
    VideoRule(
        id="V03_object_flicker_pop", category=CAT_OBJECT, severity="blocking", temporal=True,
        invariant="Objects persist coherently; they don't flicker or pop in/out unmotivated.",
        check_question=("Does any prop / object flicker in and out, or suddenly appear / vanish across the "
                        "frame sequence without the action motivating it?"),
        evidence=(EV_FRAMES,),
        repair_directive="场景中的道具 / 物体保持连续存在，不闪烁、不无故凭空出现或消失。",
    ),
    VideoRule(
        id="V09_object_morphing", category=CAT_OBJECT, severity="blocking", temporal=True,
        invariant="Rigid props keep their shape and material.",
        check_question=("Do rigid props (weapons, tools, vehicles, furniture) bend / morph / change shape "
                        "or turn into something else across frames?"),
        evidence=(EV_FRAMES, EV_STORYBOARD),
        repair_directive="刚性道具保持形状与材质稳定，不软化 / 变形 / 变成别的东西。",
    ),
    VideoRule(
        id="V10_background_drift", category=CAT_OBJECT, severity="blocking", temporal=True,
        invariant="The setting / architecture / layout stays consistent across the clip.",
        check_question=("Does the background scene / architecture / layout morph or switch to a different "
                        "place between early and late frames?"),
        evidence=(EV_FRAMES, EV_STORYBOARD, EV_STORY),
        repair_directive="背景场景 / 建筑 / 布局全程保持一致，不漂移、不切换到别的地方。",
    ),
    # ─────────────────────────── D: text / branding ───────────────────────────
    VideoRule(
        id="V04_baked_in_text", category=CAT_TEXT, severity="blocking", temporal=True,
        invariant="No model-generated burned-in subtitles / captions / sentences / UI text.",
        check_question=("Do burned-in subtitles, captions, sentences, or UI text appear in the clip? "
                        "Do NOT count the storyboard's white panel-index numbers (1/2/3) or any text "
                        "already present in the storyboard (Image #1) — only NEW text the VIDEO generated."),
        evidence=(EV_FRAMES, EV_STORYBOARD),
        repair_directive=("画面中绝对不得出现任何字幕 / 台词字幕 / 说明文字 / 标题 / 文字段落；"
                          "上一版出现了烧录文字，本次务必干净无字。"),
    ),
    VideoRule(
        id="V14_watermark_logo", category=CAT_TEXT, severity="blocking", temporal=False,
        invariant="No spurious logos / watermarks / brand marks.",
        check_question="Do spurious logos, watermarks, or brand marks appear in the clip (not in the storyboard)?",
        evidence=(EV_FRAMES, EV_STORYBOARD),
        repair_directive="画面无任何水印 / Logo / 品牌标识 / 台标。",
    ),
    # ─────────────────────────── E: motion / physics / temporal ───────────────────────────
    VideoRule(
        # Plot/beat-following is generally adequate (Seedance follows good keyframes well —
        # see memory project_optimize_keyframe_not_video), so this is a WARNING, not a regen
        # trigger, and fires ONLY on a gross contradiction — not on partial / abstract beat
        # detail (a stylized / ink-wash clip legitimately abstracts minor beats).
        id="V06_beat_noncompliance", category=CAT_MOTION, severity="warning", temporal=True,
        invariant="The shot's central action is not replaced by a contradictory one.",
        check_question=("Plot-following is generally adequate — do NOT nitpick partial or abstract beat "
                        "detail (a stylized / ink-wash clip legitimately abstracts or omits minor beats). "
                        "ONLY flag a GROSS contradiction: the shot's CENTRAL action is entirely absent or "
                        "replaced by something that changes its meaning (e.g. a riderless horse rendered "
                        "with a rider / saddle). Partially-shown or abstracted beats are NOT violations."),
        evidence=(EV_FRAMES, EV_STORYBOARD, EV_PROMPT, EV_STORY),
        repair_directive=("仅当核心动作被换成相反 / 错误内容时修正：让本镜头的中心动作与分镜一致，不改变其含义；"
                          "不强求演出每一个细枝末节的 beat。"),
    ),
    VideoRule(
        id="V11_physics_violation", category=CAT_MOTION, severity="blocking", temporal=True,
        invariant="Gravity / inertia / contact / cloth obey basic physics.",
        check_question=("Do objects or characters float, teleport, ignore gravity/inertia, pass through each "
                        "other, or do cloth / hair move unnaturally across frames?"),
        evidence=(EV_FRAMES,),
        repair_directive="遵守基本物理：重力 / 惯性 / 接触与反作用真实，布料头发自然垂坠，不漂浮、不瞬移、不穿模。",
    ),
    VideoRule(
        id="V12_foot_sliding", category=CAT_MOTION, severity="blocking", temporal=True,
        invariant="Locomotion has matching foot contact (no skating).",
        check_question=("When a character translates across the ground, do the feet actually step "
                        "(plant + push off), or do they slide / skate without walking?"),
        evidence=(EV_FRAMES,),
        repair_directive="角色位移时脚步与位移匹配，脚掌有落地与蹬地，不滑步 / 不脚底打滑。",
    ),
    VideoRule(
        id="V13_temporal_artifact", category=CAT_MOTION, severity="blocking", temporal=True,
        invariant="Smooth forward temporal flow — no jitter / stutter / reverse / loop.",
        check_question=("Across frames, is there mechanical jitter / stutter, frame stutter, abrupt speed "
                        "jumps, or motion that reverses / ping-pongs / loops unnaturally?"),
        evidence=(EV_FRAMES,),
        repair_directive="时序平滑前进，无机械抖帧 / 卡顿 / 速度突变 / 倒放 / 乒乓循环。",
    ),
    VideoRule(
        id="V17_motion_quality_collapse", category=CAT_MOTION, severity="blocking", temporal=True,
        invariant="Detail and structure hold during motion (beyond intended motion blur).",
        check_question=("During fast motion, does the image smear / blur / lose structure to the point of "
                        "collapse — well beyond intended motion blur?"),
        evidence=(EV_FRAMES,),
        repair_directive="运动中保持画面锐利与结构稳定，不出现拖影糊化 / 结构崩坏。",
    ),
    VideoRule(
        id="V18_camera_noncompliance", category=CAT_MOTION, severity="warning", temporal=True,
        invariant="The [镜头] camera move is executed (not a static camera when a moving one was specified).",
        check_question=("Does the camera perform the [镜头] move specified in the prompt (e.g. 跟拍 / 俯冲 / "
                        "环绕 / 横移), or does it sit static when a moving camera was called for? (warning — "
                        "output may still be usable)"),
        evidence=(EV_FRAMES, EV_PROMPT),
        repair_directive="按 [镜头] 指定的运镜类型执行（如跟拍 / 俯冲 / 环绕 / 横移），不要该运动却呆推。",
    ),
    # ─────────────────────────── F: audio ───────────────────────────
    VideoRule(
        id="V05_invented_speech", category=CAT_AUDIO, severity="blocking", temporal=False,
        invariant="A no-dialogue shot contains no human speech.",
        check_question=("This shot has_dialogue={has_dialogue}. If false, does the AUDIO TRANSCRIPT contain "
                        "any spoken words / speech (especially foreign — Japanese / Korean)? Any invented "
                        "speech is a defect."),
        evidence=(EV_AUDIO,),
        repair_directive=("本镜头无对白：音频中不得出现任何人物说话的人声 / 对白 / 配音 / 旁白（尤其不要日语 / "
                          "韩语 / 任何外语人声）；只保留环境音、动作音效与 foley。"),
    ),
    VideoRule(
        id="V15_wrong_dialogue_language", category=CAT_AUDIO, severity="blocking", temporal=False,
        invariant="Dialogue is spoken in the intended dialogue language.",
        check_question=("This shot has dialogue. Does the AUDIO TRANSCRIPT language match the intended "
                        "dialogue language ({dialogue_language})? Flag wrong-language speech."),
        evidence=(EV_AUDIO, EV_STORY),
        repair_directive="对白必须用本片对白语言发音，不得说成其它语言。",
    ),
    # ─────────────────────────── G: style / medium ───────────────────────────
    VideoRule(
        id="V16_medium_drift", category=CAT_STYLE, severity="warning", temporal=True,
        invariant="The visual medium matches the style_anchor (e.g. 2D anime / 3D cartoon / ink-wash).",
        check_question=("Does the clip's visual MEDIUM drift away from the style_anchor (e.g. a 2D-anime "
                        "shot drifting toward photoreal)? If the storyboard already has this look, it's "
                        "upstream → mark warning."),
        evidence=(EV_FRAMES, EV_STORYBOARD, EV_STORY),
        repair_directive="画面媒介 / 风格严格贴合 style_anchor，不向写实 / 其它媒介漂移。",
    ),
)


def rules_for(category: str | None = None) -> list[VideoRule]:
    """All video rules, or just one category. (One artifact kind — a shot clip —
    so unlike the keyframe engine there's no anchor/panel split.)"""
    if category is None:
        return list(VIDEO_RULES)
    return [r for r in VIDEO_RULES if r.category == category]
