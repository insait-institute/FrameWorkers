"""KeyframeAgent — image factory.

Phase 1: render story-level anchors (character + location variants) in parallel.
Phase 2: for each shot in parallel, LLM-plan composition → render storyboard
         sheet, capture composition notes. (Blocking diagram dropped — camera
         info lives in ShotPromptAgent's [CAMERA] text section.)

gpt-image-2 calls are inline (not going through ``inference/generation/`` registry)
per prototyping scope. ``inference.clients.LLMClient`` reused for planning.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
from typing import Optional

from inference.clients import LLMClient

from .. import DEFAULT_LLM_MODEL
from .._guidance_loader import active_categories_for_shot, load_guidance
from ..keyframe_evaluator import engine as keyframe_eval
from ..story.schema import ShotIntent, StoryOutput
from .schema import KeyframeOutput, ShotVisualPack


_CONCURRENCY = asyncio.Semaphore(8)  # gpt-image-2 + LLM, conservative

# VLM audit loop. When _AUDIT_ENABLED=1, both anchors AND storyboards go through
# audit + retry loop. Storyboard audit context uses LENIENT severity thresholds
# (only EGREGIOUS issues blocking; minor drift → warning → no retry).
# Use FW_SUB_AGENTS_AUDIT_STORYBOARD=0 to disable storyboard audit specifically.
_AUDIT_ENABLED = os.environ.get("FW_SUB_AGENTS_AUDIT", "0") == "1"
_AUDIT_STORYBOARD = os.environ.get("FW_SUB_AGENTS_AUDIT_STORYBOARD", "1") == "1"
_AUDIT_MAX_ATTEMPTS = int(os.environ.get("FW_SUB_AGENTS_AUDIT_MAX_ATTEMPTS", "3"))


def _resolve_ref(entity, reference_images: Optional[list[str]]) -> Optional[str]:
    """Identity-lock ref path for an entity: its 1-based ``reference_image_index`` into the
    run's reference_images (the uploaded asset its identity is locked to), else None (pure t2i)."""
    idx = getattr(entity, "reference_image_index", None)
    if not reference_images or not isinstance(idx, int):
        return None
    return reference_images[idx - 1] if 1 <= idx <= len(reference_images) else None


async def run(
    story: StoryOutput,
    *,
    output_dir: Path,
    reference_images: Optional[list[str]] = None,
    llm: Optional[LLMClient] = None,
) -> KeyframeOutput:
    """Render all anchors + per-shot visuals. Fans out across all variants & shots.

    ``reference_images``: user-uploaded asset paths (product photo / logo / real
    person / place). An entity whose ``reference_image_index`` points into this list
    has its anchor rendered by i2i FROM that image (identity locked to the upload),
    instead of synthesized t2i from look_description. None → all anchors are pure t2i
    (unchanged behavior). NOTE: only the rendered storyboard SHEET reaches the video
    backend downstream — the real-person upload never does, so it never trips the ARK
    real-person video filter (that is a video-stage concern; the keyframe/image stage
    is unaffected)."""
    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)
    anchors_dir = output_dir / "anchors"
    shots_dir = output_dir / "shots"
    anchors_dir.mkdir(parents=True, exist_ok=True)
    shots_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1 — anchors fan-out (style + chars + locations, 1 each, no variants)
    # world_brief carries the SETTING only (era / culture / ethnicity). style_anchor
    # is passed separately and pasted once by the template's style clause — the old
    # f"{setting} | {style_anchor}" duplicated the full style text into every anchor
    # prompt under a "World / era context" header it didn't belong to.
    world_brief = story.setting

    # Voice-only characters (on_screen=False, e.g. narrator / 画外旁白) are NEVER
    # rendered — they carry dialogue (delivered 画外 downstream) but no visual, so an
    # anchor is wasted spend AND risks the narrator leaking into a frame as a ref.
    on_screen_chars = [c for c in story.characters if getattr(c, "on_screen", True)]

    # Three anchor kinds (mirrors agents/keyframe): character (FACE+FRONT person card),
    # location (FRONT+BACK+OVERHEAD place card), product (HERO+FRONT object card for a
    # story.props hero object / product / logo). Each can be identity-locked to an
    # uploaded asset via its reference_image_index (→ i2i instead of t2i).
    props = list(getattr(story, "props", []) or [])
    if _AUDIT_ENABLED:
        print(f"[keyframe] audit ON (max_attempts={_AUDIT_MAX_ATTEMPTS})")
        anchor_tasks: list = []
        for char in on_screen_chars:
            anchor_tasks.append(
                _render_anchor_with_audit(
                    char, kind="character", story=story,
                    out_dir=anchors_dir, style_brief=world_brief,
                    reference_path=_resolve_ref(char, reference_images),
                )
            )
        for loc in story.locations:
            anchor_tasks.append(
                _render_anchor_with_audit(
                    loc, kind="location", story=story,
                    out_dir=anchors_dir, style_brief=world_brief,
                    reference_path=_resolve_ref(loc, reference_images),
                )
            )
        for prop in props:
            anchor_tasks.append(
                _render_anchor_with_audit(
                    prop, kind="product", story=story,
                    out_dir=anchors_dir, style_brief=world_brief,
                    reference_path=_resolve_ref(prop, reference_images),
                )
            )
    else:
        anchor_tasks = []
        for char in on_screen_chars:
            anchor_tasks.append(
                _render_anchor(char, kind="character", out_dir=anchors_dir, style_brief=world_brief, style_anchor=story.style_anchor, reference_path=_resolve_ref(char, reference_images))
            )
        for loc in story.locations:
            anchor_tasks.append(
                _render_anchor(loc, kind="location", out_dir=anchors_dir, style_brief=world_brief, style_anchor=story.style_anchor, reference_path=_resolve_ref(loc, reference_images))
            )
        for prop in props:
            anchor_tasks.append(
                _render_anchor(prop, kind="product", out_dir=anchors_dir, style_brief=world_brief, style_anchor=story.style_anchor, reference_path=_resolve_ref(prop, reference_images))
            )
    anchor_results = await asyncio.gather(*anchor_tasks)

    # When audit ON, anchor_results are 4-tuples (kind, id, path, corrections).
    # Without audit they're 3-tuples. Normalize to extract paths + (audit) collect corrections.
    style_anchor_path = None
    character_anchors = {}
    location_anchors = {}
    prop_anchors = {}
    char_corrs_collected: dict[str, list[str]] = {}
    loc_corrs_collected: dict[str, list[str]] = {}
    for res in anchor_results:
        if len(res) == 4:
            k, eid, p, corrs = res
        else:
            k, eid, p = res
            corrs = []
        if k == "character":
            character_anchors[eid] = p
            if corrs:
                char_corrs_collected[eid] = corrs
        elif k == "product":
            prop_anchors[eid] = p
        elif k == "location":
            location_anchors[eid] = p
            if corrs:
                loc_corrs_collected[eid] = corrs

    # Storyboard i2i looks up a panel's characters_present against ONE subject map —
    # characters AND props are both in-frame subjects keyed by id, so merge them.
    subject_anchors = {**character_anchors, **prop_anchors}

    # Phase 2 — per-shot storyboards, HYBRID seed + parallel. The FIRST shot
    # renders alone (no prior → no continuity ref); its rendered storyboard becomes
    # the single PALETTE/LIGHTING SEED that every remaining shot anchors to. Those
    # remaining shots then render CONCURRENTLY (asyncio.gather; actual gpt-image-2 /
    # LLM parallelism is bounded by _CONCURRENCY), each carrying exactly ONE
    # continuity ref (the seed) — NOT a growing chain. This keeps cross-shot /
    # cross-location ink-treatment consistency without serial drift compounding,
    # and caps content-bleed risk at one prev-sheet. Latency: N serial renders →
    # 2 stages (seed, then one parallel batch). Audit gated separately (default OFF).
    _hybrid_audit = _AUDIT_ENABLED and _AUDIT_STORYBOARD
    if _AUDIT_ENABLED:
        _astate = "ON" if _AUDIT_STORYBOARD else "OFF (FW_SUB_AGENTS_AUDIT_STORYBOARD=0)"
        print(f"[keyframe] storyboard seed+parallel + audit {_astate}")

    async def _render_storyboard(shot, seed_paths):
        if _hybrid_audit:
            return await _render_shot_visuals_with_audit(
                shot, story, subject_anchors, location_anchors,
                out_dir=shots_dir, llm=llm, prev_storyboard_paths=seed_paths,
            )
        return await _render_shot_visuals(
            shot, story, subject_anchors, location_anchors,
            out_dir=shots_dir, llm=llm, prev_storyboard_paths=seed_paths,
        )

    async def _safe_render(shot, seed_paths):
        try:
            return await _render_storyboard(shot, seed_paths)
        except Exception as exc:
            return exc

    shots = list(story.shots)
    shot_packs_raw: list = []
    seed_paths: list[str] = []
    if shots:
        # Seed shot first (alone). Its storyboard is the film-wide palette seed.
        seed_raw = await _safe_render(shots[0], [])
        shot_packs_raw.append(seed_raw)
        if not isinstance(seed_raw, Exception):
            seed_pack = seed_raw[0] if isinstance(seed_raw, tuple) else seed_raw
            seed_paths = [seed_pack.storyboard_image_path]
        # Remaining shots render concurrently, each referencing ONLY the seed.
        # (If the seed failed, seed_paths stays [] → they fall back to char/loc
        # anchors only — graceful, just without cross-shot palette pinning.)
        if len(shots) > 1:
            rest = await asyncio.gather(
                *[_safe_render(s, list(seed_paths)) for s in shots[1:]]
            )
            shot_packs_raw.extend(rest)
    shot_visuals = {}
    shot_corrs_collected: dict[str, list[str]] = {}
    for shot, raw in zip(story.shots, shot_packs_raw):
        if isinstance(raw, Exception):
            print(f"  [SHOT FAILED] {shot.shot_id}: {type(raw).__name__}: {raw}")
            continue
        # Audit ON path returns (pack, corrections); non-audit path returns pack
        if isinstance(raw, tuple):
            pack, corrs = raw
            if corrs:
                shot_corrs_collected[shot.shot_id] = corrs
        else:
            pack = raw
        shot_visuals[shot.shot_id] = pack

    # Repair now happens IMAGE-LEVEL inside the per-anchor / per-shot evaluator
    # loops above (re-render the anchor / localized panel edit-or-flip) — there is
    # no story.json text write-back any more. The *_corrs_collected dicts stay
    # empty and are kept only for the existing tuple-shaped return signatures.

    return KeyframeOutput(
        style_anchor_path=style_anchor_path,
        character_anchors=character_anchors,
        location_anchors=location_anchors,
        prop_anchors=prop_anchors,
        shot_visuals=shot_visuals,
    )


# ─── Phase 1 ─────────────────────────────────────────────────────────────

# Multi-view anchor labels — PIL-stamped post-render so downstream i2i can
# identify which section is which orientation. Universal across all
# characters and locations (no per-instance customization). Character has
# 2 views: FACE (head-and-shoulders portrait close-up) + FRONT (full body).
# FACE column locks face identity tighter (the FRONT full-body view renders the
# face too small). SIDE/BACK were dropped — small storyboard panels extrapolate
# non-frontal poses from FACE+FRONT well enough, and the video model gets a clean
# FACE+FRONT crop (a multi-angle turnaround reads as multiple subjects). Location
# keeps 3 views: FRONT (canonical / approach) + BACK (180° opposite) + OVERHEAD.
_LOC_VIEW_LABELS = ["FRONT", "BACK", "OVERHEAD"]


def _stamp_view_labels(out_path: Path, labels: list[str]) -> None:
    """Overlay direction labels on a multi-section anchor sheet. Small font
    (32pt) + black outline so downstream i2i prompts can be told to treat
    these as direction tags (e.g. 'use the FRONT section of [Image 1]')
    without the labels themselves dominating the visual signal. Column
    count derived from len(labels). Now called for the LOCATION card only
    (3-view FRONT/BACK/OVERHEAD); character anchors are left unlabeled.
    """
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(out_path).convert("RGB")
    w, h = img.size
    col_w = w // len(labels)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32
        )
    except (OSError, IOError):
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(img)
    for i, label in enumerate(labels):
        x = i * col_w + 14
        y = 12
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                draw.text((x + dx, y + dy), label, fill="black", font=font)
        draw.text((x, y), label, fill="white", font=font)
    img.save(out_path)


async def _render_anchor(
    entity,
    *,
    kind: str,
    out_dir: Path,
    style_brief: str = "",
    style_anchor: str = "",
    reference_path: Optional[str] = None,
    correction: str = "",
) -> tuple[str, str, str]:
    """Render one entity anchor as a multi-view sheet via gpt-image-2.

    entity: Character (kind="character"), a product/logo (kind="product"), or
            Location (kind="location") — exposes ``.id`` and ``.look_description``.

    Output: a single 1536x1024 image divided into equal-width vertical
    sections — 2 for character (FACE + FRONT), 2 for product (HERO 3/4 + FRONT),
    and 3 for location (FRONT + BACK + OVERHEAD). PIL-stamped with direction labels
    in the top-left of each section (location only). Downstream i2i (storyboard
    render) references the card as the entity's identity anchor.

    reference_path: when set, the entity's identity is LOCKED to this uploaded asset
            — the card is rendered by i2i FROM this image (identity preserved exactly)
            rather than synthesized t2i from look_description.

    correction: optional VLM-supplied correction text appended at the
    bottom; used by the audit loop on retry attempts.
    """
    if kind == "product":
        style_clause = (
            f"Rendered entirely in this visual style / medium (governs the whole image):\n{style_anchor}\n\n"
        ) if style_anchor else ""
        setting_clause = f"\nWorld / market / usage context: {style_brief}" if style_brief else ""
        prompt = (
            style_clause +
            "A single-product reference card. The single 16:9 widescreen image is "
            "composed of TWO equal-width vertical sections showing the SAME product "
            "(identical shape, color, materials, markings, proportions), only the "
            "camera angle differing:\n"
            "- SECTION 1 (leftmost): HERO 3/4 view — the product at a flattering "
            "three-quarter angle, filling most of the section.\n"
            "- SECTION 2 (rightmost): FRONT view — the product straight-on, showing "
            "its face / label / front surface.\n\n"
            "Strict rules:\n"
            "- Both sections the EXACT same product identity (shape, color, materials, "
            "logo placement, proportions); only the angle differs. Do NOT redesign or "
            "invent features.\n"
            "- Clean studio product-shot lighting, even and flattering, showing form "
            "and surface; sharp and clearly readable.\n"
            "- Plain seamless neutral studio backdrop — no scene props, no environment, "
            "no human hands or body.\n"
            "- A clean reference plate: NO added text / captions / watermarks / extra "
            "logos beyond the product's own real markings.\n\n"
            f"Product: {entity.look_description}"
            f"{setting_clause}"
        )
    elif kind == "character":
        style_clause = (
            f"Rendered entirely in this visual style / medium (governs the whole image):\n{style_anchor}\n\n"
        ) if style_anchor else ""
        setting_clause = f"\nWorld / era / cultural context (costume, materials, ethnicity): {style_brief}" if style_brief else ""
        prompt = (
            style_clause +
            "A single-subject character reference card. The single 16:9 widescreen image is "
            "composed of TWO equal-width vertical sections, each showing the SAME single subject "
            "— same identity, costume, and the SAME visual medium — only framing differing:\n"
            "- SECTION 1 (leftmost): FACE — head-and-shoulders close-up, subject facing camera; "
            "face fills ~60% of section height, clearly readable.\n"
            "- SECTION 2 (rightmost): FRONT view — subject facing camera straight on, full body, centered.\n\n"
            "Strict rules:\n"
            "- Render both sections in the SAME visual style stated above — face, hair, fabric, "
            "metal all consistent to that style. A unified card, not a disjoint turnaround.\n"
            "- Both sections MUST be the EXACT same identity (face, age, build, hair, costume, "
            "accessories); only framing differs.\n"
            "- Both sections sharp and clearly readable; even, clear lighting that shows the design.\n"
            "- Neutral pose (standing relaxed, arms at sides), neutral expression.\n"
            "- Plain seamless backdrop in the medium's natural ground color (e.g. raw paper "
            "for ink-wash, neutral gray for photoreal), no scene props, no environmental context.\n"
            "- This is a clean reference plate: NO rendered text of any kind — no captions, "
            "view labels, watermarks, logos, or lettering anywhere on the card.\n\n"
            f"Subject: {entity.look_description}"
            f"{setting_clause}"
        )
    elif kind == "location":
        style_clause = (
            f"Rendered entirely in this visual style / medium (governs the whole image):\n{style_anchor}\n\n"
        ) if style_anchor else ""
        setting_clause = f"\nWorld / era context (architecture, materials, atmospheric era): {style_brief}" if style_brief else ""
        prompt = (
            style_clause +
            "A single physical place rendered as a location reference card. "
            "The single 16:9 widescreen image is composed of THREE equal-width vertical "
            "sections, each showing the SAME location from a different camera "
            "position, captured in one coherent pass:\n"
            "- LEFT section: FRONT view — the iconic / canonical / approach view of this "
            "location (camera at adult eye-level height, horizon roughly at lower-third), "
            "the angle a director would default to for establishing this place.\n"
            "- MIDDLE section: BACK view — 180-degree opposite of FRONT (same eye-level "
            "height, camera turned around to look back from where FRONT was facing toward).\n"
            "- RIGHT section: OVERHEAD view — aerial drone-altitude top-down view "
            "(~30-50m up) revealing spatial layout, dominant pathways, roof lines, "
            "arrangement of structures.\n\n"
            "Strict rules:\n"
            "- A single coherent place rendered in the brief's medium — consistent "
            "architecture and materials across all sections, not a disjoint collage.\n"
            "- All three sections depict the EXACT same physical location (same architecture, "
            "era, atmosphere, lighting, time of day).\n"
            "- NO people / characters / figures / animals in any section.\n"
            "- This is a clean reference plate: NO rendered text of any kind — no captions, "
            "view-name labels (no \"FRONT VIEW\" plates), watermarks, logos, or lettering; "
            "the section tags are stamped on programmatically AFTER rendering.\n\n"
            f"Location: {entity.look_description}"
            f"{setting_clause}"
        )
        labels = _LOC_VIEW_LABELS
    else:
        raise ValueError(f"unknown anchor kind: {kind!r}")
    # Identity lock: when an uploaded asset is supplied, render the card by i2i FROM
    # it and tell the model the reference IS this exact subject (preserve its identity,
    # trust the image over the text). Mirrors agents/keyframe's asset-anchoring.
    refs = None
    if reference_path:
        prompt = (
            "IDENTITY LOCK: the attached reference image IS this exact subject. "
            "Reproduce its identity — shape, color, proportions, materials, "
            "logo / markings, facial identity — EXACTLY into the card layout below. "
            "Do NOT redesign, restyle, or invent features it lacks. Where the text "
            "description and the reference image disagree on identity, TRUST THE IMAGE.\n\n"
            + prompt
        )
        refs = [reference_path]
    if correction:
        prompt = prompt + "\n\n" + correction
    out_path = out_dir / f"{entity.id}.png"
    await _gpt_image_2_call(prompt=prompt, out_path=out_path, refs=refs, size="1536x1024",
                            prompt_path=_image_prompt_path(out_path))
    # Character anchor stays UNLABELED — its 2 sections (FACE close-up / FRONT full
    # body) are self-evident by position, so storyboard i2i needs no burned labels
    # and the same clean image doubles as the video reference (no separate crop).
    # Location keeps stamped labels (FRONT / BACK / OVERHEAD are less self-evident).
    if kind == "location":
        _stamp_view_labels(out_path, labels)
    return (kind, entity.id, str(out_path))


# ─── Audit-loop wrappers (opt-in via FW_SUB_AGENTS_AUDIT=1) ──────────────


def _format_accumulated_corrections(corrections: list[str]) -> str:
    """Render the running list of VLM corrections as appendable prompt text."""
    if not corrections:
        return ""
    return "\n\n".join(
        f"CORRECTION (round {i+1}): {c}" for i, c in enumerate(corrections)
    )


async def _render_anchor_with_audit(
    entity, *, kind: str, story: StoryOutput, out_dir: Path, style_brief: str = "",
    reference_path: Optional[str] = None,
) -> tuple[str, str, str, list[str]]:
    """Render-audit-retry loop for character / location anchors.

    Resume optimization: if the PNG already exists on disk, audit it FIRST —
    only re-render if it fails audit. Skip re-render of already-passing anchors.

    Returns 4-tuple (kind, id, path, corrections_from_this_run).
    """
    out_path = out_dir / f"{entity.id}.png"
    corrections: list[str] = []

    # Resume skip: if PNG exists and passes the spec evaluation, no render needed.
    if out_path.exists():
        res = await keyframe_eval.evaluate_anchor(entity, kind, story, out_path)
        if res.passed:
            print(f"  [kf-eval] {entity.id} EXISTING anchor passed — skip re-render")
            return (kind, entity.id, str(out_path), [])
        print(f"  [kf-eval] {entity.id} existing anchor fails {[v.rule_id for v in res.blocking]}; will re-render")
        corrections = [v.repair for v in res.blocking]

    for attempt in range(_AUDIT_MAX_ATTEMPTS):
        await _render_anchor(
            entity, kind=kind, out_dir=out_dir,
            style_brief=style_brief, style_anchor=story.style_anchor,
            reference_path=reference_path,
            correction=_format_accumulated_corrections(corrections),
        )
        res = await keyframe_eval.evaluate_anchor(entity, kind, story, out_path)
        if res.passed:
            print(f"  [kf-eval] {entity.id} passed (attempt {attempt+1}/{_AUDIT_MAX_ATTEMPTS})")
            return (kind, entity.id, str(out_path), [])
        print(f"  [kf-eval] {entity.id} attempt {attempt+1} fails: {[v.rule_id for v in res.blocking]}")
        corrections = [v.repair for v in res.blocking]
    print(f"  [kf-eval] {entity.id} EXHAUSTED {_AUDIT_MAX_ATTEMPTS}; accepting last render")
    return (kind, entity.id, str(out_path), [])


# ─── localized panel repair ───────────────────────────────────────────────
# A storyboard defect is fixed by editing ONLY the offending panel, never by
# re-rolling the whole sheet (which regenerates — and often breaks — the panels
# that were already correct). Two modes:
#   • flip — the cheap, lossless fix for a coherent whole-panel mirror (R01
#     laterality where wound + hand + mark all flipped together): crop the panel,
#     flip horizontally, paste back. No gen call.
#   • edit — i2i-edit the cropped panel with the violation's repair directive
#     (+ the relevant anchors as identity refs), then paste back.
import re as _re


def _parse_panel_idx(target: str) -> Optional[int]:
    """'p3' -> 2 (0-based). None for non-panel targets (e.g. an anchor id)."""
    m = _re.search(r"p(\d+)", str(target).lower())
    return int(m.group(1)) - 1 if m else None


def _panel_box(size: tuple[int, int], n_panels: int, idx: int) -> tuple[int, int, int, int]:
    """Pixel box of panel ``idx`` in the sheet — same grid as the render."""
    cols, rows = _grid_dims(n_panels)
    w, h = size
    pw, ph = w // cols, h // rows
    col, row = idx % cols, idx // cols
    return (col * pw, row * ph, (col + 1) * pw, (row + 1) * ph)


def _flip_panel(sheet_path: Path, n_panels: int, idx: int) -> None:
    from PIL import Image
    img = Image.open(sheet_path).convert("RGB")
    box = _panel_box(img.size, n_panels, idx)
    img.paste(img.crop(box).transpose(Image.FLIP_LEFT_RIGHT), box)
    img.save(sheet_path)


async def _edit_panel(
    sheet_path: Path, shot: ShotIntent, idx: int, repair: str,
    character_anchors: dict, location_anchors: dict,
) -> None:
    """i2i-edit one panel in place: crop -> edit (anchors as identity refs) -> paste back."""
    import tempfile
    from PIL import Image

    img = Image.open(sheet_path).convert("RGB")
    box = _panel_box(img.size, len(shot.panels), idx)
    panel = img.crop(box)
    pw, ph = panel.size
    edit_size = "1536x1024" if pw >= ph else "1024x1536"
    present = [c for c in (getattr(shot.panels[idx], "characters_present", []) or [])
               if c in character_anchors]
    with tempfile.TemporaryDirectory(prefix=f"panel_repair_{shot.shot_id}_") as d:
        d = Path(d)
        crop_path = d / "panel.png"
        panel.save(crop_path)
        refs = [str(crop_path)] + [character_anchors[c] for c in present]
        loc = location_anchors.get(getattr(shot, "primary_location", ""))
        if loc:
            refs.append(loc)
        out = d / "panel_fixed.png"
        prompt = (
            "This image is ONE storyboard panel (Image #1) that needs a SMALL, LOCALIZED fix. "
            f"{repair} "
            "Change ONLY what that instruction requires; keep the composition, the other characters, "
            "the framing, the large white panel-index number, and the visual style EXACTLY as they are. "
            "The attached anchor images are the ground-truth identities. Output the corrected single panel."
        )
        await _gpt_image_2_call(prompt=prompt, out_path=out, refs=refs, size=edit_size,
                                prompt_path=_image_prompt_path(sheet_path, suffix=f"_p{idx+1}_repair"))
        fixed = Image.open(out).convert("RGB").resize((pw, ph))
    img.paste(fixed, box)
    img.save(sheet_path)


async def _repair_violations(
    sheet_path: Path, shot: ShotIntent, violations: list,
    character_anchors: dict, location_anchors: dict,
) -> int:
    """Apply localized repairs for each panel-localizable violation (sequential —
    each touches the shared sheet file). Returns the number actually repaired."""
    n = 0
    for v in violations:
        idx = _parse_panel_idx(v.target)
        if idx is None or not (0 <= idx < len(shot.panels)):
            continue  # not panel-localizable (e.g. an anchor-level issue) — skip
        if getattr(v, "flip_panel", False):
            _flip_panel(sheet_path, len(shot.panels), idx)
            print(f"    [repair] {shot.shot_id} p{idx+1}: FLIP ({v.rule_id})")
        else:
            await _edit_panel(sheet_path, shot, idx, v.repair, character_anchors, location_anchors)
            print(f"    [repair] {shot.shot_id} p{idx+1}: i2i edit ({v.rule_id})")
        n += 1
    return n


async def _render_shot_visuals_with_audit(
    shot: ShotIntent,
    story: StoryOutput,
    character_anchors: dict[str, str],
    location_anchors: dict[str, str],
    *,
    out_dir: Path,
    llm: LLMClient,
    prev_storyboard_paths: list[str] = (),
) -> tuple[ShotVisualPack, list[str]]:
    """Render the storyboard sheet (once), then EVALUATE it whole-sheet (all panels
    + anchors in-frame, so cross-panel + panel-vs-anchor rules actually work) and
    apply LOCALIZED repairs — flip or i2i-edit ONLY the offending panel, never
    re-roll the whole sheet (which regenerates the panels that were already right).

    Returns (pack, []) — the legacy corrections slot is now always empty (repair is
    image-level, no story.json write-back).
    """
    storyboard_path = out_dir / f"{shot.shot_id}_storyboard.png"

    # Resume skip: an existing sheet that already passes is kept as-is.
    if storyboard_path.exists():
        res = await keyframe_eval.evaluate_storyboard(
            shot, story, storyboard_path,
            character_anchors=character_anchors, location_anchors=location_anchors,
            planner_notes=None, llm=llm,
        )
        if res.passed:
            print(f"  [kf-eval] {shot.shot_id} EXISTING sheet passed — skip re-render")
            return (
                ShotVisualPack(
                    storyboard_image_path=str(storyboard_path),
                    storyboard_prompt="(resumed from cached render — no fresh plan)",
                ),
                [],
            )
        print(f"  [kf-eval] {shot.shot_id} existing sheet fails {[v.rule_id for v in res.blocking]}; re-render + repair")

    # Fresh full render of the sheet (once). Reuses the plain renderer so the
    # plan / ref / continuity logic lives in exactly one place.
    pack = await _render_shot_visuals(
        shot, story, character_anchors, location_anchors,
        out_dir=out_dir, llm=llm, prev_storyboard_paths=prev_storyboard_paths,
    )

    # Evaluate -> localized-repair loop: re-evaluate after each repair round; stop
    # when clean, when nothing is panel-localizable, or when attempts run out.
    for attempt in range(_AUDIT_MAX_ATTEMPTS):
        res = await keyframe_eval.evaluate_storyboard(
            shot, story, storyboard_path,
            character_anchors=character_anchors, location_anchors=location_anchors,
            planner_notes=None, llm=llm,
        )
        if res.passed:
            print(f"  [kf-eval] {shot.shot_id} clean (attempt {attempt+1}/{_AUDIT_MAX_ATTEMPTS})")
            break
        print(f"  [kf-eval] {shot.shot_id} attempt {attempt+1}: blocking {[v.rule_id for v in res.blocking]}")
        if await _repair_violations(storyboard_path, shot, res.blocking, character_anchors, location_anchors) == 0:
            print(f"  [kf-eval] {shot.shot_id} no panel-localizable repairs left; accepting")
            break
    else:
        print(f"  [kf-eval] {shot.shot_id} EXHAUSTED {_AUDIT_MAX_ATTEMPTS}; accepting last render")

    return (pack, [])


# ─── Phase 2 ─────────────────────────────────────────────────────────────

_SHOT_PLAN_SYSTEM = """You are a storyboard artist planning the VISUAL CONTENT of ONE shot as a multi-panel sheet.

A storyboard panel is a still IMAGE. Your job is to describe WHAT IS IN THE FRAME — who, where, the action, the composition, the light. Do NOT emit a separate camera spec (focal length / lens / camera-movement directives): 镜头 (lens, shot-size convention, camera movement) is a VIDEO concern handled entirely downstream by ShotPromptAgent, which derives it from each panel's moment_description. You still DRAW each panel at whatever framing the moment needs — wide establishing vs tight on the action — because framing is a property of the image itself; just describe it as content, don't hand off a cinematography sheet.

Produce ONE JSON object with EXACTLY one key: "storyboard_prompt".

════════════════════════════════════════════════════════════════════
"storyboard_prompt": str — the image-model prompt that renders a MULTI-PANEL STORYBOARD SHEET as a widescreen 16:9 landscape sheet.

The storyboard_prompt MUST follow this EXACT template. Keep the [BRACKETED HEADERS] verbatim — they bracket each invariant section. Fill the {…} placeholders with concrete content. NEVER omit a header; if a section has nothing to add, write "(none for this shot)" so the structure is preserved.

  [ASPECT & GRID]
  {paste the input payload's "aspect_grid_spec" VERBATIM — it is precomputed in code for this shot's exact panel count (grid shape, reading order, last-panel position, gray filler cell if any). Do not improvise grid geometry.}

  [STYLE FOUNDATION]
  VISUAL MEDIUM and aesthetic are dictated entirely by story.style_anchor (below) — live-action film, 2D anime, illustration, 3D, etc.; do NOT default to photoreal, do NOT impose any medium the brief omits. Apply verbatim: {paste story.style_anchor verbatim}

  [IDENTITY LOCK]
  All characters across all panels MUST match the attached character anchor refs EXACTLY (face / age / build / hair / costume / accessories). All locations across all panels match the attached location anchor ref EXACTLY (architecture / materials / time-of-day / atmosphere). Color palette and lighting key come from the [STYLE FOUNDATION] text above (there is NO style reference image) and apply uniformly across all panels.

  [SHOT RHYTHM]
  {one line — every panel's shot size in order, e.g. "P1 wide → P2 medium → P3 medium → P4 close-up → P5 wide". Choose deliberately: a scale jump (a full-bleed face next to wide panels) must be a narrative decision, not an accident; vary sizes with the beats' energy.}

  [PANEL 1]
  SHOT: {ONE size from: extreme-wide / wide / medium / close-up / detail (+ optional viewpoint height: eye-level / high / low). Must match this panel's entry in [SHOT RHYTHM].}
  PLACEMENT: {THE SCALE-STABILITY SLOT. One clause per visible character: who — call out the anchor section ("use the FACE section of the jin character anchor" for close-ups, FRONT for full-body) — plus a CONTACT/CONTAINMENT bind to ONE stable environment object that fixes the figure's scale ("standing inside the doorway, head below the lintel" / "hand pressed flat on the table edge" / "both feet on the second stone step"). With 2+ figures, add their mutual relation: distance in steps / arm-lengths, height comparison, depth order ("two steps behind him", "half a head taller", "small in the far background"). Figure scale must come from these RELATIONS, never be left implicit. Pick bind objects with STABLE geometry — never something currently shattering / flying / deforming. NO DISEMBODIED LIMBS: when a panel is a close-up / detail of a HAND (or any body part) performing the action, that limb MUST visibly connect to an arm / forearm (a wrist, sleeve, or forearm entering the frame) belonging to its owner — never a free-floating, owner-less, or severed-looking hand / limb; if the actor is otherwise cropped out of frame, still draw a forearm / sleeve entering from a frame edge so the hand reads as a real person's. A panel with no figures binds its focal object to the environment the same way.}
  ACTION: {the ONE key action / state-shift frozen at its most readable instant — pose and physical facts only. NO dialogue / narration / voice-over / subtitle wording ("as if narrating", "his line lands") and NO sound — a still has no audio channel; if a mouth is open or closed, state the pose fact alone.}
  ENV: {visible environment elements — call out the location anchor section (FRONT / BACK / OVERHEAD) when applicable; light / weather as a visible fact. CUT un-renderable micro-detail anywhere in this panel — sub-pixel particle counts ("two grains of dust"), fleeting micro-expressions ("a wet glint in the eye"), sub-second timing: at ~1/5-of-a-sheet panel size they cannot render and only steal budget from identity / pose / scale.}

  [PANEL 2]
  SHOT: {…}
  PLACEMENT: {…}
  ACTION: {…}
  ENV: {…}

  …continue [PANEL N] blocks (same four slots) for every panel in shot.panels order…

  [PANEL INDEX LABELS]
  In each panel's TOP-LEFT corner, render a LARGE BOLD WHITE numeric label ("1", "2", "3", ... matching the panel's order). The numeric must be approximately 1/5 of the panel's short edge tall, clearly dominant against the panel content, with a thin black outline / drop shadow for legibility on any background. This is the ONLY rendered text allowed — do NOT add other captions, timestamps, dialogue subtitles, watermarks, or labels inside panels. (Index labels are part of the rendered image, NOT added post-render.)

════════════════════════════════════════════════════════════════════
REFERENCE IMAGE STRUCTURE — the i2i refs attached to this storyboard render, in order, are: the character anchor card(s) for the characters in this shot, then the PRIMARY location's anchor card (ONLY shot.primary_location's card is attached — if a panel takes place at any OTHER location, describe that place in prose; do NOT call out anchor sections for a location whose card is not attached, the model would have nothing to look at), then (for every shot after the first) the film's single palette/lighting SEED storyboard sheet (continuity only — see [CROSS-SHOT CONTINUITY REFS] if present). The two anchor card types:
  * Character anchors: 2 vertical sections (UNLABELED — identify by position): LEFT = FACE (head-and-shoulders close-up, for tight identity lock — close-up / emotional / dialogue / reaction); RIGHT = FRONT (full-body, for full-body framing). There is NO side/back ref — for non-frontal panels (over-the-shoulder / back / profile) extrapolate the pose from FACE+FRONT, keeping identity consistent.
  * Location anchors: 3 vertical sections labeled FRONT / BACK / OVERHEAD (FRONT = canonical iconic approach; BACK = 180° opposite; OVERHEAD = bird's-eye).
  (There is NO style reference image — the visual medium / palette is carried only by the [STYLE FOUNDATION] text above.)

When a panel needs a section that EXISTS, the [PANEL N] description must explicitly call it out — character FACE (close-up) or FRONT, location FRONT / BACK / OVERHEAD (e.g. "use the OVERHEAD section … for the aerial wide"). Characters have NO side/back section — for over-the-shoulder / back / profile framings, describe the pose directly and let it extrapolate from FACE+FRONT. Do NOT include section labels themselves in the rendered output — they are direction tags only.

Apply the active GUIDANCE DOCS (passed below) as the aesthetic / vocabulary axis throughout the storyboard_prompt — body-horror → material decay / pulsing veins; action-fight → mid-air impact frames / motion blur; emotional close-ups → micro-expressions / light play; etc.

CONTENT MODERATION (critical — gpt-image-2's safety filter is strict; explicit violence gets the WHOLE storyboard sheet REJECTED, so that shot loses its image AND its video): when a shot involves combat / blood / injury / death, the "storyboard_prompt" (the text sent to the image model) MUST use cinematic RESTRAINT — imply the conflict through tension / motion / shadow / aftermath / reaction, and do NOT depict explicit gore (no blood spray, open wounds, severed limbs, a blade entering a body, mangled flesh) or pile on graphic-violence wording. Keep the dramatic weight without the graphic detail — e.g. write "the blade edge a breath from the throat, the opponent's pupils constricting" NOT "the blade pierces the throat, blood spraying". (The storyboard_prompt — the text sent to the image model — must stay moderation-safe.)

Output ONLY the JSON object, no surrounding prose, no code fences."""


async def _render_shot_visuals(
    shot: ShotIntent,
    story: StoryOutput,
    character_anchors: dict[str, str],
    location_anchors: dict[str, str],
    *,
    out_dir: Path,
    llm: LLMClient,
    prev_storyboard_paths: list[str] = (),
) -> ShotVisualPack:
    storyboard_prompt = await _plan_shot_visuals(shot, story, llm)

    # Storyboard i2i refs (gpt-image-2 multi-image edit):
    #   [char anchors] + [loc anchor] + [seed storyboard].
    # Identity-critical refs first; the seed storyboard (first shot's render) last
    # as a stylistic continuity anchor (color / lighting / texture lock across
    # shots). prev_storyboard_paths carries [seed] for every shot after the first,
    # [] for the seed shot itself — see run()'s Phase 2 (seed + parallel).
    shot_char_refs = list({
        character_anchors[cid]
        for panel in shot.panels
        for cid in panel.characters_present
        if cid in character_anchors
    })
    loc_ref = location_anchors.get(shot.primary_location)
    storyboard_refs = (
        shot_char_refs
        + ([loc_ref] if loc_ref else [])
        + list(prev_storyboard_paths)
    )

    storyboard_path = out_dir / f"{shot.shot_id}_storyboard.png"

    final_storyboard_prompt = _maybe_append_continuity_clause(
        storyboard_prompt, storyboard_refs, prev_storyboard_paths,
    )

    await _gpt_image_2_call(
        prompt=final_storyboard_prompt,
        out_path=storyboard_path,
        refs=storyboard_refs or None,
        size="1536x1024",
        prompt_path=_image_prompt_path(storyboard_path),
    )

    return ShotVisualPack(
        storyboard_image_path=str(storyboard_path),
        storyboard_prompt=final_storyboard_prompt,
    )


def _maybe_append_continuity_clause(
    prompt: str,
    all_refs: list,
    prev_storyboard_paths,
) -> str:
    """Append a [CROSS-SHOT CONTINUITY REFS] clause to the storyboard prompt
    when a seed storyboard (the first shot's render) is part of the i2i refs.

    Without this, gpt-image-2 sees N reference images but the LLM-written
    [IDENTITY LOCK] section only mentions char/loc anchors — leaving
    image-gen to guess what to do with the tail seed-storyboard ref(s).
    Risk: it tries to "match exactly" (including panel content), causing
    cross-shot content bleed. This clause segregates identity refs (first
    K, match exactly) from continuity refs (last N, match palette/light
    only — no content copy).
    """
    n_prev = len(prev_storyboard_paths) if prev_storyboard_paths else 0
    if n_prev == 0:
        return prompt
    n_identity = len(all_refs) - n_prev
    return prompt + (
        f"\n\n[CROSS-SHOT CONTINUITY REFS]\n"
        f"The LAST {n_prev} reference image(s) in this i2i call are the film's "
        f"palette/lighting SEED storyboard(s) from an earlier shot (NOT identity "
        f"anchors). DO NOT copy any panel content, character pose, or specific "
        f"composition from them. Their ONLY purpose is to keep THIS shot's "
        f"color palette, color temperature, lighting key direction and intensity, "
        f"atmospheric density / particle level, and overall world tonality "
        f"CONSISTENT with the rest of the film — so the final cut flows smoothly. "
        f"Identity (character / location) is still locked exclusively by the "
        f"FIRST {n_identity} refs (character anchors / location anchor)."
    )


def _grid_dims(n: int) -> tuple[int, int]:
    """Map panel count to fixed (cols, rows) grid for the storyboard sheet.
    Single source of grid truth: ``_panel_box`` (localized panel repair) and
    ``_aspect_grid_spec`` (the [ASPECT & GRID] text the planner pastes) both
    derive from it, so PIL crop positions, the prompt text, and the actual
    layout can never disagree.
    """
    return {
        1: (1, 1), 2: (2, 1), 3: (3, 1),
        4: (2, 2), 5: (3, 2), 6: (3, 2),
    }.get(n, (3, 2))  # fallback for >6


def _aspect_grid_spec(n: int) -> str:
    """Deterministic [ASPECT & GRID] body for exactly ``n`` panels. Replaces the
    old template text that hardcoded "panel {N} = bottom-right" for every N
    (false for N=5, whose bottom-right is a gray filler cell) and shipped the
    whole N→grid mapping table to the image model as noise."""
    cols, rows = _grid_dims(n)
    col, row = (n - 1) % cols, (n - 1) // cols
    if n == 1:
        pos = "the single full-frame panel"
    elif rows == 1:
        pos = "rightmost"
    else:
        col_name = {0: "left", 1: "middle" if cols == 3 else "right", 2: "right"}[col]
        pos = ("top-" if row == 0 else "bottom-") + col_name
    gray = (
        " The sixth (bottom-right) cell is solid neutral gray — it is NOT a panel."
        if n == 5 else ""
    )
    grid = (
        f"{n} panels arranged in a {cols}×{rows} grid" if n > 1 else "a single panel"
    )
    return (
        f"Widescreen 16:9 landscape, {grid}, equal panel size, 2px white border "
        f"between panels. Reading order: top row left-to-right, then next row "
        f"left-to-right. Panel 1 = top-left; panel {n} = {pos}.{gray}"
    )


async def _plan_shot_visuals(
    shot: ShotIntent, story: StoryOutput, llm: LLMClient,
) -> str:
    active_guidance = load_guidance(active_categories_for_shot(shot))
    payload = {
        "shot": shot.model_dump(mode="json"),
        "characters": [c.model_dump(mode="json") for c in story.characters],
        "locations": [l.model_dump(mode="json") for l in story.locations],
        "setting": story.setting,
        "style_anchor": story.style_anchor,
        # Precomputed grid geometry — the planner pastes this verbatim into
        # [ASPECT & GRID] (see _SHOT_PLAN_SYSTEM); code, not the LLM, owns geometry.
        "aspect_grid_spec": _aspect_grid_spec(len(shot.panels)),
        # shot.audit_notes carries persisted audit constraints from prior runs
        # of this same shot — planner must respect them as hard rules.
        "audit_notes_from_prior_runs": shot.audit_notes or "(none — first render of this shot)",
    }
    user_prompt = (
        json.dumps(payload, ensure_ascii=False, indent=2)
        + "\n\n=== ACTIVE GUIDANCE DOCS (apply as aesthetic / vocabulary axis) ===\n\n"
        + active_guidance
    )
    plan = await llm.chat_json(
        system_prompt=_SHOT_PLAN_SYSTEM,
        user_prompt=user_prompt,
    )
    return plan["storyboard_prompt"]




# ─── Image render call (backend-agnostic) ────────────────────────────────
# Used for anchors AND storyboard sheets. Routes through _image_service():
# nano-banana-pro @ 2K by default (matches the code since 2026-07-21 — OpenAI
# billing-dead), gpt-image-2 only when FW_SUB_AGENTS_IMAGE_BACKEND=gpt_image_2.
# (Name kept as _gpt_image_2_call for now — many call sites import it.)


def _image_prompt_path(png_path: Path, *, suffix: str = "") -> Path:
    """Map a rendered image path ``<run>/keyframes/<sub>/<name>.png`` to its prompt
    log path ``<run>/image_prompts/<sub>/<name><suffix>.txt`` — parallel to the
    ``video_prompts/`` dir pipeline.py writes for the video-gen prompts."""
    p = Path(png_path)
    run_root = p.parents[2]            # <run>/keyframes/<sub>/<name>.png -> <run>
    sub = p.parents[0].name            # "anchors" | "shots"
    return run_root / "image_prompts" / sub / f"{p.stem}{suffix}.txt"


def _save_image_prompt(prompt_path: Optional[Path], prompt: str, refs, size: str) -> None:
    """Persist the EXACT prompt sent to gpt-image-2 (+ a tiny header recording the
    i2i refs + size), so every image call is auditable like the video prompts.
    Written BEFORE the API call so even a safety-filter rejection leaves a trace."""
    if prompt_path is None:
        return
    ref_names = [Path(r).name for r in (refs or [])]
    mode = f"i2i edit, {len(ref_names)} ref(s)" if ref_names else "t2i"
    label = "gpt-image-2" if _image_backend() == "gpt_image_2" else "nano-banana-pro"
    header = (
        f"# {label} · {mode} · size={size}\n"
        f"# refs: {', '.join(ref_names) if ref_names else '(none)'}\n\n"
    )
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(header + prompt, encoding="utf-8")


# ─── Image backend selection ─────────────────────────────────────────────
# Default = nano-banana-pro = Gemini 3 Pro Image (gemini-3-pro-image-preview) @ 2K via
# the DIRECT Gemini API (CF AI Gateway, NOT fal — fal-ai/nano-banana-2 is just a
# reseller). gpt-image-2 (OpenAI) is **billing-dead as of 2026-07-21** and demoted to
# the FW_SUB_AGENTS_IMAGE_BACKEND=gpt_image_2 escape hatch — it had won the stylized /
# ink-wash A/B (style depth + anchor following), so if OpenAI billing revives, re-run
# the A/B before flipping back. CAVEAT the old OpenAI preference also covered: Gemini's
# safety layer hard-blocks dark / violent story panels that gpt-image-2 rendered —
# dark-plot storyboards on the default backend may hit refusals. Both are inference
# services (OpenAIImageService / GeminiImageService) — sub_agents does NOT roll its own
# HTTP. nano's resolution goes via GeminiImageService(resolution=...); the per-call
# gpt-image-2 ``size`` maps to a Gemini aspect_ratio inside the service. No model id
# hardcoded (env: FW_SUB_AGENTS_NANO_MODEL / OPENAI_IMAGE_MODEL).
def _image_backend() -> str:
    return os.getenv("FW_SUB_AGENTS_IMAGE_BACKEND", "nano_banana").strip().lower()


_IMAGE_SVC = None


def _image_service():
    global _IMAGE_SVC
    if _IMAGE_SVC is None:
        if _image_backend() == "gpt_image_2":
            from inference.generation.image_generators.service import OpenAIImageService
            _IMAGE_SVC = OpenAIImageService()
        else:
            from inference.generation.image_generators.service import GeminiImageService
            _IMAGE_SVC = GeminiImageService(
                model=os.getenv("FW_SUB_AGENTS_NANO_MODEL", "gemini-3-pro-image-preview"),
                resolution=os.getenv("FW_SUB_AGENTS_NANO_RESOLUTION", "2K"),
            )
    return _IMAGE_SVC


async def _gpt_image_2_call(
    *, prompt: str, out_path: Path, refs: Optional[list[str]], size: str = "1024x1024",
    prompt_path: Optional[Path] = None,
) -> None:
    """Render one image via the selected image backend (_image_service): nano-banana-pro
    @ 2K by default, or gpt-image-2 when FW_SUB_AGENTS_IMAGE_BACKEND=gpt_image_2.
    Text-to-image, or multi-image i2i edit when ``refs`` is given. This wrapper only
    logs the exact prompt + bounds concurrency; the backend call lives in the service.

    ``size`` is a gpt-image-2 pixel string (1024x1024 / 1024x1536 / 1536x1024 / auto);
    under nano it is read only for orientation (-> aspect_ratio) and output is 2K.
    ``prompt_path``: when set, the exact prompt (+ backend/ref header) is logged there
    before the call.
    """
    _save_image_prompt(prompt_path, prompt, refs, size)
    svc = _image_service()
    async with _CONCURRENCY:
        if refs:
            result = await svc.edit_image(
                [Path(p).read_bytes() for p in refs], prompt, size=size,
            )
        else:
            result = await svc.generate_image(prompt, size=size)
    out_path.write_bytes(result.bytes)
