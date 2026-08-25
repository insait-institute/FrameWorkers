"""Pointed-VLM video review + prompt-patch repair.

``evaluate_shot_video`` assembles the evidence — time-ordered frames of the clip,
the source storyboard sheet (upstream reference), the original text prompt, the
story spec, and the audio transcript — and runs the VIDEO_RULES checklist in ONE
pointed VLM call → ``EvalResult``. ``patch_prompt`` turns the blocking violations
into a targeted patch appended to the shot prompt for the N=1 regen.

Mirrors ``keyframe_evaluator.engine``. Differences:
  • artifact is temporal → evidence is frames + audio (not panels + anchors);
  • repair is a PROMPT PATCH (regen the whole shot at its own duration via the
    same render function, so duration stays matched), not a localized i2i edit;
  • a defect ALSO visible in the storyboard is UPSTREAM → the detector marks it
    ``warning`` (don't regen what the video faithfully copied from a bad sheet).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from inference.clients import LLMClient

from .. import DEFAULT_LLM_MODEL
from ..shot_prompt.schema import ShotPromptOutput
from .frames import clip_speech_text, sample_frames
from .rules import VideoRule, VIDEO_RULES
from .schema import EvalResult, RuleViolation


_OUT_INSTR = (
    'Return ONE JSON object: {"violations": [{"rule_id": <id from the checklist>, '
    '"target": "<shot id>", "observed": <the concrete defect you SEE/HEAR across the frames or '
    'transcript>, "severity": "blocking"|"warning", "origin": "video"|"upstream", "repair": '
    '<a concrete Chinese PROMPT-PATCH instruction to add when re-rendering this shot, following '
    "that rule's repair style>}]}. Only report breaches you can VISUALLY/AUDIBLY confirm against "
    "the evidence — do NOT speculate. If a defect is ALSO present in the storyboard (Image #1), it "
    'ORIGINATES UPSTREAM: set origin="upstream" AND severity="warning" (regenerating the shot will '
    'not fix it). A defect that appears or worsens across the time-ordered frames but is NOT in the '
    'storyboard is origin="video". If a check is ambiguous, omit it or mark "warning". If nothing is '
    'wrong, return {"violations": []}. Output ONLY the JSON, no prose, no code fences.'
)

_SYSTEM = (
    "You are a rigorous VIDEO QA evaluator for a reference-to-video pipeline. You are given (a) a "
    "fixed CHECKLIST of rules, (b) GROUND-TRUTH text (story setting / style / the shot's beats / the "
    "original prompt / dialogue facts), (c) the SOURCE STORYBOARD sheet (Image #1 — what the clip was "
    "generated from), (d) time-ordered FRAMES sampled from the generated clip (Images #2..#K), and "
    "(e) the clip's AUDIO TRANSCRIPT. Go through EVERY rule on the checklist against this evidence and "
    "report only the breaches you can confirm. For temporal rules, COMPARE early vs late frames. "
    "Distinguish video-introduced defects (regen-worthy) from defects already in the storyboard "
    "(upstream → warning). Do NOT flag the storyboard's baked-in white panel-index numbers as text. "
    + _OUT_INSTR
)


def _render_checklist(rules: tuple[VideoRule, ...], *, has_dialogue: bool, dialogue_language: str) -> str:
    lines = []
    for r in rules:
        q = r.check_question.replace("{has_dialogue}", "true" if has_dialogue else "false")
        q = q.replace("{dialogue_language}", dialogue_language or "(unspecified)")
        temporal = " [look ACROSS frames]" if r.temporal else ""
        lines.append(
            f"- [{r.id}] (category={r.category}, default severity={r.severity}){temporal} {q}\n"
            f"    repair style: {r.repair_directive}"
        )
    return "\n".join(lines)


def _validate(raw, rules: tuple[VideoRule, ...], shot_id: str) -> EvalResult:
    by_id = {r.id: r for r in rules}
    out: list[RuleViolation] = []
    for v in (raw or {}).get("violations", []) or []:
        if not isinstance(v, dict):
            continue
        rule = by_id.get(v.get("rule_id"))
        if rule is None:
            continue  # VLM invented a rule id not in the registry — drop
        sev = v.get("severity") if v.get("severity") in ("blocking", "warning") else rule.severity
        # Upstream origin is never regen-worthy → force warning (decision: warn, don't repair).
        if str(v.get("origin", "")).strip().lower() == "upstream":
            sev = "warning"
        observed = str(v.get("observed", "")).strip()
        if str(v.get("origin", "")).strip().lower() == "upstream":
            observed = (observed + " (origin: upstream — also in storyboard)").strip()
        out.append(RuleViolation(
            rule_id=rule.id,
            severity=sev,
            target=str(v.get("target", shot_id)) or shot_id,
            observed=observed,
            repair=str(v.get("repair", rule.repair_directive)).strip() or rule.repair_directive,
            flip_panel=False,
        ))
    return EvalResult(artifact=shot_id, violations=out)


async def evaluate_shot_video(
    shot,
    story,
    clip_path: str | Path,
    storyboard_path: Optional[str | Path],
    text_prompt: str,
    *,
    llm: Optional[LLMClient] = None,
    fps: float = 1.0,
    width: int = 512,
    frames_out_dir=None,
) -> EvalResult:
    """Evaluate ONE rendered shot clip against the VIDEO_RULES checklist."""
    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)
    rules = VIDEO_RULES

    frames = await sample_frames(clip_path, fps=fps, width=width, out_dir=frames_out_dir)
    transcript = await clip_speech_text(clip_path, llm=llm)
    has_dialogue = any(getattr(p, "dialogue", None) for p in shot.panels)
    dialogue_language = (getattr(story, "dialogue_language", "") or "").strip()

    char_look = {c.id: getattr(c, "look_description", "") for c in getattr(story, "characters", [])}
    present = []
    for p in shot.panels:
        for cid in getattr(p, "characters_present", []) or []:
            if cid not in present:
                present.append(cid)
    char_specs = "\n".join(f"  {cid}: {char_look.get(cid, '')}" for cid in present) or "  (none)"
    beats = "\n".join(
        f"  panel p{i+1}: {getattr(p, 'moment_description', '')}" for i, p in enumerate(shot.panels)
    )

    # Image #1 = the source storyboard (upstream reference); #2..#K = clip frames in time order.
    media: list[dict] = []
    legend: list[str] = []
    img_n = 1
    if storyboard_path and Path(storyboard_path).exists():
        media.append({"type": "image", "path": str(storyboard_path)})
        legend.append(f"Image #{img_n} = the SOURCE STORYBOARD this clip was generated from "
                      f"(upstream reference — defects already here are NOT video-introduced).")
        img_n += 1
    frame_start = img_n
    for f in frames:
        media.append({"type": "image", "path": f})
        legend.append(f"Image #{img_n} = clip frame {img_n - frame_start + 1} of {len(frames)} (time order).")
        img_n += 1

    user = (
        f"ARTIFACT: rendered clip for shot {shot.shot_id} ({len(shot.panels)} panels / beats).\n\n"
        + "\n".join(legend) + "\n\n"
        f"=== STORY SETTING ===\n{getattr(story, 'setting', '')}\n\n"
        f"=== STYLE / MEDIUM (style_anchor) ===\n{getattr(story, 'style_anchor', '')}\n\n"
        f"=== CHARACTERS PRESENT ===\n{char_specs}\n\n"
        f"=== STORYBOARD BEATS (in order) ===\n{beats}\n\n"
        f"=== has_dialogue: {has_dialogue} | dialogue_language: {dialogue_language or '(unspecified)'} ===\n"
        f"=== CLIP AUDIO TRANSCRIPT ===\n{transcript or '(no speech detected)'}\n\n"
        f"=== ORIGINAL SHOT PROMPT (the spec the clip should follow) ===\n{text_prompt}\n\n"
        f"=== CHECKLIST (go through EVERY rule; for temporal rules compare early vs late frames) ===\n"
        f"{_render_checklist(rules, has_dialogue=has_dialogue, dialogue_language=dialogue_language)}\n\n"
        f"target = \"{shot.shot_id}\"."
    )
    raw = await llm.chat_json(system_prompt=_SYSTEM, user_prompt=user, media_attachments=media)
    return _validate(raw, rules, shot.shot_id)


def patch_prompt(prompt: ShotPromptOutput, violations: list[RuleViolation]) -> ShotPromptOutput:
    """Append a targeted correction block (the blocking violations' repairs) to the
    shot prompt for the N=1 regen. Same shot_id + same image refs (storyboard) so
    identity / beats / duration are preserved — only the spec gains the fixes."""
    fixes = [v.repair for v in violations if (v.repair or "").strip()]
    if not fixes:
        return prompt
    block = "\n\n[上一版本生成缺陷，本次务必修正]\n" + "\n".join(f"- {f}" for f in fixes)
    return ShotPromptOutput(
        shot_id=prompt.shot_id,
        text_prompt=prompt.text_prompt.rstrip() + block,
        video_image_refs=list(prompt.video_image_refs),
    )
