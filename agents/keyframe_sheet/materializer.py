"""Sheet-model keyframe image materializer — anchors + per-shot storyboard sheets.

Two phases (porting the verified ``sub_agents/keyframe`` render CRAFT into the
agents/ framework FORM):

  Phase 1 — multi-view ANCHOR cards, one per entity:
            character (FACE + FRONT), location (FRONT + BACK + OVERHEAD),
            prop (HERO + FRONT). Rendered i2i FROM ``reference_image_uri`` when
            the agent pre-filled one (identity-lock to a user upload), else t2i
            from the anchor's ``prompt_summary``. Location cards get PIL
            view-label stamps (FRONT/BACK/OVERHEAD) so downstream i2i can be
            told which section is which orientation.
            sys_id: ``img_{entity_id}_anchor``, scope ``global``.

  Phase 2 — hybrid-seed STORYBOARD SHEETS, one multi-panel sheet per shot:
            the FIRST shot renders alone (no continuity ref) and becomes the
            film-wide PALETTE/LIGHTING SEED; every remaining shot renders with
            that seed as its single continuity ref (i2i), plus the in-frame
            character / prop anchors and the primary-location anchor as identity
            refs. Grid geometry is fixed in code (``_grid_dims`` on len(panels)).
            sys_id: ``img_{shot_id}_storyboard``, scope ``shot:{shot_id}``.

Responsibility boundary (CLAUDE.md):
  * The materializer iterates ONLY ``ctx.typed_input`` + the agent's OWN output
    content (``asset_dict``). It NEVER touches resolved_artifacts.
  * It returns ``list[MediaAsset]`` and does NOT write files to disk — the
    Assistant persists them via ``MaterializeContext.persist_binary``.
  * It calls the injected ``image_service`` with the AUTHORED raw prompts the
    agent's LLM produced (storyboard_prompt) or this materializer composes for
    anchor cards — NO ``ImageSemanticContext`` (sub_agents authors full prompts;
    the service's semantic-context templating is the OLD ``agents/keyframe``
    path, deliberately not used here).

Identity-lock (i2i from a user upload) uses the same prompt prefix as
``sub_agents/keyframe``; cross-shot continuity uses the same
``[CROSS-SHOT CONTINUITY REFS]`` clause.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..base_agent import DEFAULT_ASSET_RETRIES
from ..descriptor import BaseMaterializer, MediaAsset
from inference.generation.image_generators.service import ImageService

if TYPE_CHECKING:
    from ..base_agent import MaterializeContext
    from inference.clients import LLMClient

logger = logging.getLogger(__name__)

# Parallel-batch bound for the non-seed storyboard sheets (mirrors
# sub_agents/keyframe's Semaphore(8) — safe concurrency for the image backends).
_SHEET_RENDER_CONCURRENCY = 8


# Multi-view anchor labels (ported from sub_agents/keyframe). Character cards
# stay UNLABELED (FACE / FRONT are self-evident by position); location cards are
# PIL-stamped because FRONT / BACK / OVERHEAD are less self-evident. Prop cards
# are unlabeled (HERO / FRONT self-evident).
_LOC_VIEW_LABELS = ["FRONT", "BACK", "OVERHEAD"]

# Per-kind anchor-card scaffolds — ported verbatim (trimmed of audit hooks)
# from sub_agents/keyframe/agent.py::_render_anchor. style_anchor is the medium
# governing clause; style_brief is the world/era context. Both come from the
# agent's OWN style_notes (no upstream traversal).
_IDENTITY_LOCK_PREFIX = (
    "IDENTITY LOCK: the attached reference image IS this exact subject. "
    "Reproduce its identity — shape, color, proportions, materials, "
    "logo / markings, facial identity — EXACTLY into the card layout below. "
    "Do NOT redesign, restyle, or invent features it lacks. Where the text "
    "description and the reference image disagree on identity, TRUST THE IMAGE.\n\n"
)

# Trailing twin of _IDENTITY_LOCK_PREFIX. The Subject/Product/Location look
# text sits at the very END of the composed prompt — closest to generation —
# and empirically outweighs a top-of-prompt "trust the image" when the two
# conflict (run_20260722_130538: brain hallucinated "East Asian male" for a
# photo-locked character and the render followed the TEXT, not the attached
# photo). With a reference attached, the look text must be explicitly demoted
# to styling notes, and the demotion must sit AFTER it.
_IDENTITY_LOCK_SUFFIX = (
    "\n\nIDENTITY OVERRIDE — a reference image is attached, so the subject "
    "text above is styling / wardrobe notes ONLY. The actual identity — "
    "face, ethnicity, age, build, hair; for places the real room layout, "
    "furniture and geometry; for products the real shape, colors and "
    "markings — comes EXCLUSIVELY from the attached reference image. Where "
    "any wording above contradicts the image (a different ethnicity, age, "
    "hairstyle, or room layout), IGNORE the wording and follow the image."
)


def _anchor_prompt(kind: str, look: str, style_anchor: str, style_brief: str) -> str:
    """Compose the raw anchor-card prompt for one entity (sub_agents craft)."""
    style_clause = (
        f"Rendered entirely in this visual style / medium (governs the whole "
        f"image):\n{style_anchor}\n\n"
        if style_anchor
        else ""
    )
    if kind == "prop":
        setting_clause = (
            f"\nWorld / market / usage context: {style_brief}" if style_brief else ""
        )
        return (
            style_clause
            + "A single-product reference card. The single 16:9 widescreen image is "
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
            "- Plain seamless neutral studio backdrop — no scene props, no "
            "environment, no human hands or body.\n"
            "- A clean reference plate: NO added text / captions / watermarks / extra "
            "logos beyond the product's own real markings.\n\n"
            f"Product: {look}"
            f"{setting_clause}"
        )
    if kind == "character":
        setting_clause = (
            f"\nWorld / era / cultural context (costume, materials, ethnicity): "
            f"{style_brief}"
            if style_brief
            else ""
        )
        return (
            style_clause
            + "A single-subject character reference card. The single 16:9 widescreen "
            "image is composed of TWO equal-width vertical sections, each showing the "
            "SAME single subject — same identity, costume, and the SAME visual medium "
            "— only framing differing:\n"
            "- SECTION 1 (leftmost): FACE — head-and-shoulders close-up, subject "
            "facing camera; face fills ~60% of section height, clearly readable.\n"
            "- SECTION 2 (rightmost): FRONT view — subject facing camera straight on, "
            "full body, centered.\n\n"
            "Strict rules:\n"
            "- Render both sections in the SAME visual style stated above — face, "
            "hair, fabric, metal all consistent to that style. A unified card, not a "
            "disjoint turnaround.\n"
            "- Both sections MUST be the EXACT same identity (face, age, build, hair, "
            "costume, accessories); only framing differs.\n"
            "- Both sections sharp and clearly readable; even, clear lighting that "
            "shows the design.\n"
            "- Neutral pose (standing relaxed, arms at sides), neutral expression.\n"
            "- Plain seamless backdrop in the medium's natural ground color (e.g. raw "
            "paper for ink-wash, neutral gray for photoreal), no scene props, no "
            "environmental context.\n"
            "- This is a clean reference plate: NO rendered text of any kind — no "
            "captions, view labels, watermarks, logos, or lettering anywhere on the "
            "card.\n\n"
            f"Subject: {look}"
            f"{setting_clause}"
        )
    if kind == "location":
        setting_clause = (
            f"\nWorld / era context (architecture, materials, atmospheric era): "
            f"{style_brief}"
            if style_brief
            else ""
        )
        return (
            style_clause
            + "A single physical place rendered as a location reference card. "
            "The single 16:9 widescreen image is composed of THREE equal-width "
            "vertical sections, each showing the SAME location from a different "
            "camera position, captured in one coherent pass:\n"
            "- LEFT section: FRONT view — the iconic / canonical / approach view of "
            "this location (camera at adult eye-level height, horizon roughly at "
            "lower-third), the angle a director would default to for establishing "
            "this place.\n"
            "- MIDDLE section: BACK view — 180-degree opposite of FRONT (same "
            "eye-level height, camera turned around to look back from where FRONT was "
            "facing toward).\n"
            "- RIGHT section: OVERHEAD view — aerial drone-altitude top-down view "
            "(~30-50m up) revealing spatial layout, dominant pathways, roof lines, "
            "arrangement of structures.\n\n"
            "Strict rules:\n"
            "- A single coherent place rendered in the brief's medium — consistent "
            "architecture and materials across all sections, not a disjoint collage.\n"
            "- All three sections depict the EXACT same physical location (same "
            "architecture, era, atmosphere, lighting, time of day).\n"
            "- NO people / characters / figures / animals in any section.\n"
            "- This is a clean reference plate: NO rendered text of any kind — no "
            "captions, view-name labels (no \"FRONT VIEW\" plates), watermarks, logos, "
            "or lettering; the section tags are stamped on programmatically AFTER "
            "rendering.\n\n"
            f"Location: {look}"
            f"{setting_clause}"
        )
    raise ValueError(f"unknown anchor kind: {kind!r}")


def _stamp_view_labels(image_bytes: bytes, labels: list[str]) -> bytes:
    """Overlay direction labels on a multi-section anchor sheet, IN MEMORY.

    Ported from sub_agents/keyframe._stamp_view_labels but operates on bytes
    (decode -> draw -> re-encode) instead of a file path, since this
    materializer never writes to disk. Column count derived from len(labels).
    """
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    col_w = w // max(len(labels), 1)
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
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _grid_dims(n: int) -> tuple[int, int]:
    """Map panel count to fixed (cols, rows) grid (ported from sub_agents)."""
    return {
        1: (1, 1), 2: (2, 1), 3: (3, 1),
        4: (2, 2), 5: (3, 2), 6: (3, 2),
    }.get(n, (3, 2))  # fallback for >6


def _aspect_grid_spec(n: int) -> str:
    """Deterministic [ASPECT & GRID] body for exactly ``n`` panels (ported from
    sub_agents/keyframe/agent.py). Code — not the LLM — owns grid geometry, and
    ``_grid_dims`` is the single source both this render text AND ``_panel_box``
    (crop) derive from, so render layout and crop layout can never disagree."""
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


def _inject_grid_spec(prompt: str, n: int) -> str:
    """Overwrite the LLM's grid-agnostic [ASPECT & GRID] body with the
    code-authoritative ``_aspect_grid_spec(n)`` so the rendered sheet matches the
    exact grid ``_panel_box`` crops against. The template guarantees verbatim
    [BRACKETED HEADERS], so we replace the block from [ASPECT & GRID] up to the
    next header; if the header is somehow absent, prepend the spec instead."""
    spec = _aspect_grid_spec(n)
    block = f"[ASPECT & GRID]\n{spec}\n"
    pattern = re.compile(r"\[ASPECT & GRID\].*?(?=\n\s*\[[A-Z])", re.DOTALL)
    if pattern.search(prompt):
        return pattern.sub(block.rstrip("\n"), prompt, count=1)
    return block + "\n" + prompt


def _continuity_clause(n_identity: int, n_prev: int) -> str:
    """Ported from sub_agents/keyframe._maybe_append_continuity_clause."""
    return (
        f"\n\n[CROSS-SHOT CONTINUITY REFS]\n"
        f"The LAST {n_prev} reference image(s) in this i2i call are the film's "
        f"palette/lighting SEED storyboard(s) from an earlier shot (NOT identity "
        f"anchors). DO NOT copy any panel content, character pose, or specific "
        f"composition from them. Their ONLY purpose is to keep THIS shot's color "
        f"palette, color temperature, lighting key direction and intensity, "
        f"atmospheric density / particle level, and overall world tonality "
        f"CONSISTENT with the rest of the film — so the final cut flows smoothly. "
        f"Identity (character / location) is still locked exclusively by the FIRST "
        f"{n_identity} refs (character / prop / location anchors)."
    )


# ─── Veo-comparison STANDALONE keyframe mode (opt-in, OFF by default) ────────
# When ON, Phase 2 renders ONE single-frame keyframe per shot (not a multi-panel
# storyboard sheet), with identity refs only (no continuity seed, no audit), so
# the downstream clip stage can feed it to Veo's single-image i2v — matching the
# paper baselines' mechanism. Flag OFF => the storyboard-sheet path is byte-
# identical. The SAME sys_id (img_<shot>_storyboard) is reused, so ClipAgent needs
# no change. Used only by the isolated FrameWorkers->Veo comparison run.


def _standalone_mode_enabled() -> bool:
    return os.getenv("FW_KEYFRAME_SHEET_STANDALONE_MODE", "0") == "1"


# ─── VLM audit-repair scaffolding (re-absorbed from sub_agents/keyframe) ─────
# Opt-in, off by default → render path byte-identical to pre-audit behavior.
# Mirrors sub_agents/keyframe/agent.py:35-37 (agents-namespaced env names).


def _audit_enabled() -> bool:
    return os.getenv("FW_KEYFRAME_SHEET_AUDIT", "0") == "1"


def _audit_storyboard_enabled() -> bool:
    return os.getenv("FW_KEYFRAME_SHEET_AUDIT_STORYBOARD", "1") == "1"


def _audit_max_attempts() -> int:
    try:
        return max(1, int(os.getenv("FW_KEYFRAME_SHEET_AUDIT_MAX_ATTEMPTS", "3")))
    except ValueError:
        return 3


# Duck-typed shims built from the agent's OWN re-emitted output (loose-in: the
# audit engine reads .setting / .style_anchor / .id / .look_description /
# .characters_present / .primary_location via getattr, so it never depends on
# the sub_agents Pydantic models — CLAUDE.md §7).


@dataclass
class _EntityShim:
    id: str
    look_description: str


@dataclass
class _StoryShim:
    setting: str
    style_anchor: str
    characters: list  # list[_EntityShim] — character ∪ prop (shared look lookup)
    locations: list   # list[_EntityShim]


@dataclass
class _PanelShim:
    characters_present: list


@dataclass
class _ShotShim:
    shot_id: str
    primary_location: str
    panels: list  # list[_PanelShim]


def _format_corrections(corrections: list[str]) -> str:
    """Render the running VLM corrections as appendable prompt text
    (ported from sub_agents/keyframe/agent.py::_format_accumulated_corrections)."""
    if not corrections:
        return ""
    body = "\n\n".join(
        f"CORRECTION (round {i + 1}): {c}" for i, c in enumerate(corrections)
    )
    return "\n\n" + body


def _parse_panel_idx(target: str) -> int | None:
    """'p3' -> 2 (0-based). None for non-panel targets (e.g. an anchor id).
    Ported from sub_agents/keyframe/agent.py::_parse_panel_idx."""
    m = re.search(r"p(\d+)", str(target).lower())
    return int(m.group(1)) - 1 if m else None


def _panel_box(
    size: tuple[int, int], n_panels: int, idx: int
) -> tuple[int, int, int, int]:
    """Pixel box of panel ``idx`` — SAME grid as the render (reuses the
    module ``_grid_dims`` so crop geometry == render geometry, single source of
    truth). Ported from sub_agents/keyframe/agent.py::_panel_box."""
    cols, rows = _grid_dims(n_panels)
    w, h = size
    pw, ph = w // cols, h // rows
    col, row = idx % cols, idx // cols
    return (col * pw, row * ph, (col + 1) * pw, (row + 1) * ph)


# The localized single-panel i2i repair prompt — ported from
# sub_agents/keyframe/agent.py::_edit_panel (the constraining instruction that
# keeps repair surgical: change ONLY the flagged defect, preserve everything
# else). Sheets no longer carry drawn panel-index numbers (the video model
# copied them into the finished film), so repair no longer preserves one.
_PANEL_REPAIR_PROMPT = (
    "This image is ONE storyboard panel (Image #1) that needs a SMALL, LOCALIZED "
    "fix. {repair} Change ONLY what that instruction requires; keep the "
    "composition, the other characters, the framing, and the visual style "
    "EXACTLY as they are, and do not add any panel number or other label. The "
    "attached anchor images are the ground-truth identities. Output the "
    "corrected single panel."
)


class KeyframeSheetMaterializer(BaseMaterializer):
    """Phase-1 anchor cards + Phase-2 hybrid-seed storyboard sheets.

    Constructor:
        image_service: an ``ImageService`` (real fal/Gemini/OpenAI or the
            framework ``MockImageService``) chosen by ``select_image_service``.
        vlm_client: OPTIONAL ``LLMClient`` for the post-render VLM audit
            (injected by the descriptor only when ``FW_KEYFRAME_SHEET_AUDIT=1``;
            ``None`` → audit skipped, render path unchanged).
        repair_image_service: OPTIONAL ``ImageService`` for single-panel i2i
            REPAIR — pinned to gpt-image-2 (the backend the audit rules were
            debugged against). Falls back to ``image_service`` if not injected.
    """

    def __init__(
        self,
        image_service: ImageService,
        *,
        vlm_client: "LLMClient | None" = None,
        repair_image_service: ImageService | None = None,
    ) -> None:
        self.image_svc = image_service
        self._vlm = vlm_client
        self._repair_svc = repair_image_service or image_service

    # ------------------------------------------------------------------
    # Main entry point (called by Assistant / BaseAgent.run)
    # ------------------------------------------------------------------

    async def materialize(
        self,
        ctx: "MaterializeContext",
        asset_dict: dict[str, Any],
    ) -> list[MediaAsset]:
        self._pending: list[MediaAsset] = []
        self._ctx: "MaterializeContext" = ctx

        content = asset_dict.get("content", {})
        anchors = content.get("anchors", {}) or {}
        shot_visuals = content.get("shot_visuals", {}) or {}

        style_notes = [
            str(x).strip()
            for x in content.get("style_notes", []) or []
            if isinstance(x, str) and str(x).strip()
        ]
        must_avoid = [
            str(x).strip()
            for x in content.get("must_avoid", []) or []
            if isinstance(x, str) and str(x).strip()
        ]
        # style_anchor governs medium; style_brief is world/era context. We
        # fold the agent's style mirror into both clauses (the sub_agents craft
        # kept them separate; here both derive from the agent's OWN output).
        style_anchor = "; ".join(style_notes)
        style_brief = ""
        avoid_clause = (
            ("\n\nDo NOT use: " + "; ".join(must_avoid) + ".") if must_avoid else ""
        )

        MAX_RETRIES = DEFAULT_ASSET_RETRIES

        # VLM audit setup (opt-in; OFF → the render path below is byte-identical
        # to pre-audit behavior). The shim grounds the audit in the agent's OWN
        # re-emitted output (loose-in), so no upstream traversal.
        audit_on = _audit_enabled() and self._vlm is not None
        if _audit_enabled() and self._vlm is None:
            logger.warning(
                "[kf-audit] FW_KEYFRAME_SHEET_AUDIT=1 but no vlm_client injected "
                "— audit skipped"
            )
        audit_storyboard = audit_on and _audit_storyboard_enabled()
        audit_max = _audit_max_attempts()
        story_shim = (
            self._build_story_shim(anchors, style_anchor, style_brief)
            if audit_on else None
        )

        # ══════════════════════════════════════════════════════════════
        # Phase 1: anchor cards — one per entity, i2i (ref) or t2i.
        # ══════════════════════════════════════════════════════════════
        # anchor_bytes[entity_id] = rendered card bytes (for Phase-2 i2i refs).
        anchor_bytes: dict[str, bytes] = {}

        # task tuple: (entity_id, kind, look, prompt, ref_uri_or_None, stamp_labels, sys_id)
        # ``look`` (the raw prompt_summary) is kept so the audit can build the
        # entity's spec shim + re-render a single failing anchor with the same look.
        anchor_tasks: list[
            tuple[str, str, str, str, str | None, list[str], str]
        ] = []
        for list_key, kind in (
            ("character_anchors", "character"),
            ("location_anchors", "location"),
            ("prop_anchors", "prop"),
        ):
            for a in anchors.get(list_key, []) or []:
                if not isinstance(a, dict):
                    continue
                eid = str(a.get("entity_id", "") or "").strip()
                look = str(a.get("prompt_summary", "") or "").strip()
                if not eid or not look:
                    continue
                ref_uri = str(a.get("reference_image_uri", "") or "").strip() or None
                prompt = _anchor_prompt(kind, look, style_anchor, style_brief) + avoid_clause
                if ref_uri:
                    prompt = _IDENTITY_LOCK_PREFIX + prompt + _IDENTITY_LOCK_SUFFIX
                stamp = _LOC_VIEW_LABELS if kind == "location" else []
                anchor_tasks.append(
                    (eid, kind, look, prompt, ref_uri, stamp, f"img_{eid}_anchor")
                )

        for attempt in range(1, MAX_RETRIES + 1):
            pending = [t for t in anchor_tasks if t[0] not in anchor_bytes]
            if not pending:
                break
            logger.info(
                "=== Phase 1: %d anchor cards (attempt %d/%d) ===",
                len(pending), attempt, MAX_RETRIES,
            )
            coros = [
                self._render_anchor(eid, prompt, ref_uri, stamp, sys_id)
                for eid, _kind, _look, prompt, ref_uri, stamp, sys_id in pending
            ]
            results = await asyncio.gather(*coros, return_exceptions=True)
            for (eid, *_), result in zip(pending, results):
                if isinstance(result, Exception):
                    logger.error("[anchor] error for %s: %s", eid, result)
                elif isinstance(result, bytes):
                    anchor_bytes[eid] = result
                else:
                    logger.warning("[anchor] no image for %s (attempt %d)", eid, attempt)

        failed_anchor = [t[0] for t in anchor_tasks if t[0] not in anchor_bytes]
        if failed_anchor:
            raise RuntimeError(
                f"Phase 1: failed to render anchor cards after {MAX_RETRIES} "
                f"attempts: {failed_anchor}"
            )
        logger.info("Phase 1 complete: %d/%d anchors", len(anchor_bytes), len(anchor_tasks))

        # Persist each anchor's EXACT t2i prompt as a sibling .txt artifact
        # (same channel ShotPromptAgent uses for video) — what was actually
        # sent to the image model, inspectable on disk.
        for eid, _kind, _look, prompt, _ref, _stamp, _sid in anchor_tasks:
            self._emit_prompt_txt(f"img_{eid}_anchor_prompt", prompt)

        # Anchor audit: a wrong anchor poisons every downstream sheet, so audit
        # (and single-anchor re-render repair) BEFORE Phase 2 (sub_agents craft).
        if audit_on:
            await self._audit_anchors(anchor_tasks, anchor_bytes, story_shim, audit_max)

        # ══════════════════════════════════════════════════════════════
        # Phase 2: storyboard sheets — hybrid seed.
        # ══════════════════════════════════════════════════════════════
        # Iterate shots in shot_id sort order so the SEED is deterministic
        # (the lowest sh_NNN = the film's first shot).
        shot_ids = sorted(
            (str(sid) for sid in shot_visuals.keys()),
            key=lambda s: s,
        )

        async def _render_one_sheet(
            shot_id: str, seed: bytes | None
        ) -> bytes | None:
            """Render (and audit) ONE shot's sheet; returns the HEALED bytes.

            ``seed`` is the film's palette/lighting seed sheet (None for the
            seed shot itself, or when the seed render failed — later shots
            then render without a continuity ref, mirroring sub_agents'
            seed-failure fallback)."""
            pack = shot_visuals.get(shot_id) or {}
            if not isinstance(pack, dict):
                return None
            sys_id = f"img_{shot_id}_storyboard"
            prompt = str(pack.get("storyboard_prompt", "") or "").strip()
            if not prompt:
                logger.warning("[sheet] skip %s: empty storyboard_prompt", shot_id)
                return None
            panels = pack.get("panels", []) or []
            primary_location = str(pack.get("primary_location", "") or "").strip()

            # Identity refs: in-frame subjects (character/prop anchors) + the
            # primary-location anchor. Order: subjects (in panel order, deduped),
            # then location — mirrors sub_agents._render_shot_visuals.
            subject_ids: list[str] = []
            seen: set[str] = set()
            for panel in panels:
                if not isinstance(panel, dict):
                    continue
                for cid in panel.get("characters_present", []) or []:
                    cid = str(cid).strip()
                    if cid and cid in anchor_bytes and cid not in seen:
                        seen.add(cid)
                        subject_ids.append(cid)
            identity_refs = [anchor_bytes[cid] for cid in subject_ids]
            if primary_location and primary_location in anchor_bytes:
                identity_refs.append(anchor_bytes[primary_location])
            n_identity = len(identity_refs)

            # ── STANDALONE (Veo-comparison) mode: render ONE single-frame keyframe
            # per shot (identity refs only, no continuity seed, no audit) instead of
            # the multi-panel sheet — matches the baselines' single-image i2v. Reuses
            # the SAME sys_id so ClipAgent is unchanged. Flag OFF => skipped entirely,
            # the storyboard-sheet path below runs byte-identical.
            if _standalone_mode_enabled():
                kf_prompt = self._get_standalone_keyframe_prompt(prompt)
                self._emit_prompt_txt(f"img_{shot_id}_storyboard_prompt", kf_prompt)
                await self._render_sheet_with_retry(
                    shot_id, kf_prompt, list(identity_refs), sys_id, MAX_RETRIES
                )
                return None

            # Pin the grid: overwrite the LLM's grid-agnostic [ASPECT & GRID]
            # with the code-authoritative spec for THIS shot's panel count, so
            # the rendered layout matches the grid _panel_box crops against
            # (single source = _grid_dims). Sheet path only — standalone mode
            # above renders a single frame and must NOT get a grid.
            prompt = _inject_grid_spec(prompt, len(panels))

            # The seed shot renders with identity refs only. Every later shot
            # appends the seed sheet as its single continuity ref.
            refs = list(identity_refs)
            final_prompt = prompt
            if seed is not None:
                refs.append(seed)
                final_prompt = prompt + _continuity_clause(n_identity, 1)

            # Persist the EXACT sheet prompt (incl. continuity clause) as a
            # sibling .txt artifact — what was actually sent to the image model.
            self._emit_prompt_txt(f"img_{shot_id}_storyboard_prompt", final_prompt)

            sheet_bytes = await self._render_sheet_with_retry(
                shot_id, final_prompt, refs, sys_id, MAX_RETRIES
            )
            # Storyboard audit: evaluate the whole sheet → SURGICAL per-panel
            # repair (flip / single-panel i2i) → re-evaluate, never re-rolling
            # the sheet. Overwrites the in-memory MediaAsset bytes in place.
            if audit_storyboard and sheet_bytes is not None:
                sheet_bytes = await self._audit_storyboard_sheet(
                    shot_id, pack, sheet_bytes, anchor_bytes, story_shim,
                    sys_id, audit_max,
                )
            return sheet_bytes

        # Seed shot (lowest sh_NNN) renders ALONE first — its HEALED bytes are
        # the film's continuity ref, so it must exist before any later shot
        # starts. The remaining shots then render in ONE parallel batch
        # (bounded semaphore), mirroring sub_agents' seed + asyncio.gather
        # craft; serial per-shot awaits made an N-shot film N wall-clock
        # renders instead of 2.
        seed_bytes: bytes | None = None
        if shot_ids:
            # The seed MUST be the HEALED sheet — else its defects propagate to
            # every later shot via the continuity ref (faithfulness risk: seed
            # propagation).
            seed_bytes = await _render_one_sheet(shot_ids[0], None)
            rest = shot_ids[1:]
            if rest:
                sem = asyncio.Semaphore(_SHEET_RENDER_CONCURRENCY)

                async def _bounded(sid: str) -> bytes | None:
                    async with sem:
                        return await _render_one_sheet(sid, seed_bytes)

                await asyncio.gather(*(_bounded(sid) for sid in rest))

        logger.info(
            "KeyframeSheet materialize complete (anchors=%d, sheets=%d)",
            len(anchor_tasks), len(shot_ids),
        )
        return self._pending

    # ------------------------------------------------------------------
    # Render helpers
    # ------------------------------------------------------------------

    def _emit_prompt_txt(self, sys_id: str, prompt: str) -> None:
        """Persist the EXACT prompt sent to the image model as a .txt artifact
        (sibling to the rendered image) — same FILE/PATH channel ShotPromptAgent
        uses for video. Dev/debug record; not consumed downstream."""
        if not prompt.strip():
            return
        self._pending.append(MediaAsset(
            sys_id=sys_id,
            data=prompt.encode("utf-8"),
            extension="txt",
            uri_holder={"asset_id": sys_id, "format": "txt"},
        ))

    async def _render_sheet_with_retry(
        self,
        shot_id: str,
        prompt: str,
        refs: list[bytes],
        sys_id: str,
        max_retries: int,
    ) -> bytes | None:
        for attempt in range(1, max_retries + 1):
            logger.info(
                "=== Phase 2: sheet %s (attempt %d/%d, %d refs) ===",
                shot_id, attempt, max_retries, len(refs),
            )
            result = await self._render_sheet(shot_id, prompt, refs, sys_id)
            if isinstance(result, bytes):
                return result
        raise RuntimeError(
            f"Phase 2: failed to render storyboard sheet for {shot_id} after "
            f"{max_retries} attempts"
        )

    async def _render_anchor(
        self,
        entity_id: str,
        prompt: str,
        ref_uri: str | None,
        stamp_labels: list[str],
        sys_id: str,
    ) -> bytes | None:
        """Render one multi-view anchor card (i2i from ref_uri else t2i)."""
        try:
            if ref_uri and os.path.isfile(ref_uri):
                with open(ref_uri, "rb") as fh:
                    ref_bytes = fh.read()
                result = await self._edit([ref_bytes], prompt, size="1536x1024")
            else:
                result = await self._generate(prompt, size="1536x1024")
            data = result.bytes
            if stamp_labels:
                data = _stamp_view_labels(data, stamp_labels)
            uri_holder: dict[str, Any] = {"asset_id": sys_id}
            self._pending.append(
                MediaAsset(sys_id=sys_id, data=data, extension="png", uri_holder=uri_holder)
            )
            logger.info("[anchor] rendered %s", sys_id)
            return data
        except Exception as exc:
            logger.error("[anchor] failed for %s: %s", sys_id, exc)
            self._report(f"keyframe_sheet_anchor", sys_id, exc)
            return None

    def _get_standalone_keyframe_prompt(self, storyboard_prompt: str) -> str:
        """Rewrite a multi-panel STORYBOARD-SHEET prompt into a SINGLE-frame keyframe
        prompt for Veo's single-image i2v (standalone mode). Keeps [STYLE FOUNDATION]
        + [IDENTITY LOCK] verbatim and uses [PANEL 1] (the shot's opening beat) as the
        frame content; drops grid geometry, shot rhythm, later panels, and the numeric
        panel labels. Falls back to a single-frame-gated whole-prompt if the template
        headers are absent (robustness — see feasibility risk #1)."""
        def _section(name: str) -> str:
            m = re.search(
                rf"^\[{re.escape(name)}\][ \t]*\n?(.*?)(?=^\[[A-Z][A-Z0-9 &]*\]|\Z)",
                storyboard_prompt, re.DOTALL | re.MULTILINE,
            )
            return m.group(1).strip() if m else ""

        gate = (
            "Render ONE single cinematic keyframe: a SINGLE coherent widescreen 16:9 "
            "frame, NOT a storyboard grid — NO panel borders, NO numbered panels, NO "
            "on-screen text / labels / subtitles / watermark. It depicts the OPENING "
            "beat of this shot."
        )
        panel1 = _section("PANEL 1")
        if not panel1:
            return gate + "\n\n" + storyboard_prompt.strip()
        parts = [gate]
        style = _section("STYLE FOUNDATION")
        identity = _section("IDENTITY LOCK")
        if style:
            parts.append("[STYLE FOUNDATION]\n" + style)
        if identity:
            parts.append("[IDENTITY LOCK]\n" + identity)
        parts.append("[FRAME CONTENT]\n" + panel1)
        return "\n\n".join(parts)

    async def _render_sheet(
        self,
        shot_id: str,
        prompt: str,
        refs: list[bytes],
        sys_id: str,
    ) -> bytes | None:
        """Render one multi-panel storyboard sheet (i2i if refs else t2i)."""
        try:
            if refs:
                result = await self._edit(refs, prompt, size="1536x1024")
            else:
                result = await self._generate(prompt, size="1536x1024")
            data = result.bytes
            uri_holder: dict[str, Any] = {"asset_id": sys_id}
            self._pending.append(
                MediaAsset(sys_id=sys_id, data=data, extension="png", uri_holder=uri_holder)
            )
            logger.info("[sheet] rendered %s", sys_id)
            return data
        except Exception as exc:
            logger.error("[sheet] failed for %s: %s", sys_id, exc)
            self._report("keyframe_sheet_storyboard", sys_id, exc)
            return None

    # ------------------------------------------------------------------
    # VLM audit-repair (re-absorbed from sub_agents/keyframe; opt-in)
    # ------------------------------------------------------------------

    def _build_story_shim(
        self, anchors: dict, style_anchor: str, style_brief: str
    ) -> "_StoryShim":
        """Duck-typed story spec from the agent's OWN re-emitted output.

        look_description ← each anchor's prompt_summary; style_anchor ← the
        joined style_notes; setting ← style_brief (currently empty — the
        producer does not carry the upstream world text, so world-conformance
        rules run degraded; we WARN rather than silently pass). Loose-in: no
        upstream payload traversal.
        """

        def _ents(key: str) -> list["_EntityShim"]:
            out: list[_EntityShim] = []
            for a in anchors.get(key, []) or []:
                if not isinstance(a, dict):
                    continue
                eid = str(a.get("entity_id", "") or "").strip()
                if not eid:
                    continue
                out.append(
                    _EntityShim(
                        id=eid,
                        look_description=str(a.get("prompt_summary", "") or ""),
                    )
                )
            return out

        # character ∪ prop share the engine's character look-lookup; locations
        # are separate. (Props are passed under the character lookup so a panel
        # that lists a prop in characters_present still resolves a look.)
        characters = _ents("character_anchors") + _ents("prop_anchors")
        locations = _ents("location_anchors")
        setting = style_brief or ""
        if not setting:
            logger.warning(
                "[kf-audit] producer output carries no setting/world text — audit "
                "runs against style only (world-conformance rules e.g. R10 degraded)"
            )
        return _StoryShim(
            setting=setting,
            style_anchor=style_anchor,
            characters=characters,
            locations=locations,
        )

    def _build_shot_shim(self, shot_id: str, pack: dict) -> "_ShotShim":
        panels: list[_PanelShim] = []
        for p in pack.get("panels", []) or []:
            if not isinstance(p, dict):
                continue
            panels.append(
                _PanelShim(
                    characters_present=[
                        str(c).strip()
                        for c in (p.get("characters_present", []) or [])
                        if str(c).strip()
                    ],
                )
            )
        return _ShotShim(
            shot_id=shot_id,
            primary_location=str(pack.get("primary_location", "") or "").strip(),
            panels=panels,
        )

    def _replace_pending(self, sys_id: str, new_bytes: bytes) -> None:
        """Overwrite the already-appended MediaAsset's bytes in place (so an
        audit re-render / repair replaces — never duplicates — the asset)."""
        for asset in self._pending:
            if asset.sys_id == sys_id:
                asset.data = new_bytes
                return

    async def _evaluate_anchor(
        self, audit_engine, entity_shim, eval_kind, story_shim, img_bytes, sys_id,
    ):
        """bytes → tempfile → engine.evaluate_anchor (engine is path-based)."""
        with tempfile.TemporaryDirectory(prefix="kf_audit_anchor_") as d:
            p = Path(d) / "anchor.png"
            p.write_bytes(img_bytes)
            return await audit_engine.evaluate_anchor(
                entity_shim, eval_kind, story_shim, str(p), llm=self._vlm,
            )

    async def _audit_anchors(
        self, anchor_tasks, anchor_bytes, story_shim, audit_max,
    ) -> None:
        """Audit each rendered anchor vs its spec; re-render a single FAILING
        anchor (corrections appended) up to ``audit_max`` rounds. An anchor has
        no panels to flip — repair == single-anchor re-render (sub_agents craft)."""
        from .audit import engine as audit_engine

        for (eid, kind, look, prompt, ref_uri, stamp, sys_id) in anchor_tasks:
            if eid not in anchor_bytes:
                continue
            # agents/ uses kind 'prop'; the engine's kind-drop set keys on
            # 'product' — map so a prop card is NOT checked for gender/ethnicity.
            eval_kind = "product" if kind == "prop" else kind
            entity_shim = _EntityShim(id=eid, look_description=look)
            try:
                res = await self._evaluate_anchor(
                    audit_engine, entity_shim, eval_kind, story_shim,
                    anchor_bytes[eid], sys_id,
                )
            except Exception as exc:
                self._report("keyframe_sheet_vlm_audit", sys_id, exc)
                continue
            if res.passed:
                continue
            corrections = [v.repair for v in res.blocking]
            for attempt in range(audit_max):
                try:
                    new_bytes = await self._rerender_anchor(
                        kind, prompt, ref_uri, stamp, corrections
                    )
                except Exception as exc:
                    self._report("keyframe_sheet_vlm_audit_repair", sys_id, exc)
                    break
                anchor_bytes[eid] = new_bytes
                self._replace_pending(sys_id, new_bytes)
                try:
                    res = await self._evaluate_anchor(
                        audit_engine, entity_shim, eval_kind, story_shim,
                        new_bytes, sys_id,
                    )
                except Exception as exc:
                    self._report("keyframe_sheet_vlm_audit", sys_id, exc)
                    break
                if res.passed:
                    logger.info(
                        "[kf-audit] anchor %s clean (round %d/%d)",
                        eid, attempt + 1, audit_max,
                    )
                    break
                corrections = [v.repair for v in res.blocking]
            else:
                logger.info(
                    "[kf-audit] anchor %s EXHAUSTED %d rounds; accepting last render",
                    eid, audit_max,
                )

    async def _rerender_anchor(
        self, kind, prompt, ref_uri, stamp, corrections,
    ) -> bytes:
        """Re-render ONE anchor with accumulated corrections appended (returns
        bytes; does NOT append a MediaAsset — the caller overwrites in place)."""
        full_prompt = prompt + _format_corrections(corrections)
        if ref_uri and os.path.isfile(ref_uri):
            with open(ref_uri, "rb") as fh:
                ref_bytes = fh.read()
            result = await self._edit([ref_bytes], full_prompt, size="1536x1024")
        else:
            result = await self._generate(full_prompt, size="1536x1024")
        data = result.bytes
        if not data:
            raise RuntimeError("anchor re-render returned empty bytes")
        if stamp:
            data = _stamp_view_labels(data, stamp)
        return data

    async def _audit_storyboard_sheet(
        self, shot_id, pack, sheet_bytes, anchor_bytes, story_shim, sys_id, audit_max,
    ) -> bytes:
        """Whole-sheet evaluate → SURGICAL per-panel repair → re-evaluate, up to
        ``audit_max`` rounds. NEVER re-rolls the sheet. Returns the healed bytes
        and overwrites the asset in place."""
        from .audit import engine as audit_engine

        shot_shim = self._build_shot_shim(shot_id, pack)
        present: list[str] = []
        for panel in shot_shim.panels:
            for cid in panel.characters_present:
                if cid in anchor_bytes and cid not in present:
                    present.append(cid)
        loc_id = shot_shim.primary_location

        for attempt in range(audit_max):
            with tempfile.TemporaryDirectory(prefix=f"kf_audit_sheet_{shot_id}_") as d:
                dpath = Path(d)
                sheet_path = dpath / "sheet.png"
                sheet_path.write_bytes(sheet_bytes)
                char_anchor_paths: dict[str, str] = {}
                for cid in present:
                    cp = dpath / f"char_{cid}.png"
                    cp.write_bytes(anchor_bytes[cid])
                    char_anchor_paths[cid] = str(cp)
                location_anchor_paths: dict[str, str] = {}
                if loc_id and loc_id in anchor_bytes:
                    lp = dpath / f"loc_{loc_id}.png"
                    lp.write_bytes(anchor_bytes[loc_id])
                    location_anchor_paths[loc_id] = str(lp)
                try:
                    res = await audit_engine.evaluate_storyboard(
                        shot_shim, story_shim, str(sheet_path),
                        character_anchors=char_anchor_paths,
                        location_anchors=location_anchor_paths,
                        llm=self._vlm,
                    )
                except Exception as exc:
                    self._report("keyframe_sheet_vlm_audit", sys_id, exc)
                    break
            if res.passed:
                logger.info(
                    "[kf-audit] sheet %s clean (round %d/%d)",
                    shot_id, attempt + 1, audit_max,
                )
                break
            logger.info(
                "[kf-audit] sheet %s round %d blocking: %s",
                shot_id, attempt + 1, [v.rule_id for v in res.blocking],
            )
            try:
                sheet_bytes, n_repaired = await self._repair_violations_bytes(
                    sheet_bytes, shot_shim, res.blocking, anchor_bytes, shot_id,
                )
            except Exception as exc:
                self._report("keyframe_sheet_vlm_audit_repair", sys_id, exc)
                break
            if n_repaired == 0:
                logger.info(
                    "[kf-audit] sheet %s no panel-localizable repairs left; accepting",
                    shot_id,
                )
                break
        else:
            logger.info(
                "[kf-audit] sheet %s EXHAUSTED %d rounds; accepting last render",
                shot_id, audit_max,
            )

        self._replace_pending(sys_id, sheet_bytes)
        return sheet_bytes

    async def _repair_violations_bytes(
        self, sheet_bytes, shot_shim, violations, anchor_bytes, shot_id,
    ) -> tuple[bytes, int]:
        """Apply localized repairs to the IN-MEMORY sheet: flip (PIL, zero model
        call) or single-panel i2i edit. Returns (new_bytes, n_repaired). A
        non-panel-localizable violation is skipped → drives the 0-repairs
        early-exit. Ported from sub_agents/keyframe/agent.py::_repair_violations."""
        from PIL import Image

        n_panels = len(shot_shim.panels)
        if n_panels == 0:
            return sheet_bytes, 0
        img = Image.open(BytesIO(sheet_bytes)).convert("RGB")
        n = 0
        for v in violations:
            idx = _parse_panel_idx(v.target)
            if idx is None or not (0 <= idx < n_panels):
                continue  # not panel-localizable (e.g. an anchor-level issue)
            box = _panel_box(img.size, n_panels, idx)
            if getattr(v, "flip_panel", False):
                img.paste(img.crop(box).transpose(Image.FLIP_LEFT_RIGHT), box)
                logger.info("[kf-audit] %s p%d FLIP (%s)", shot_id, idx + 1, v.rule_id)
            else:
                fixed = await self._edit_panel_bytes(
                    img, box, shot_shim, idx, v.repair, anchor_bytes
                )
                img.paste(fixed, box)
                logger.info("[kf-audit] %s p%d i2i edit (%s)", shot_id, idx + 1, v.rule_id)
            n += 1
        if n == 0:
            return sheet_bytes, 0
        buf = BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue(), n

    async def _edit_panel_bytes(self, img, box, shot_shim, idx, repair, anchor_bytes):
        """Crop ONE panel → i2i edit (panel + present anchors as identity refs)
        via the gpt-image-2 repair service → return the resized fixed panel.
        Ported from sub_agents/keyframe/agent.py::_edit_panel (bytes, not files)."""
        from PIL import Image

        panel = img.crop(box)
        pw, ph = panel.size
        edit_size = "1536x1024" if pw >= ph else "1024x1536"
        buf = BytesIO()
        panel.save(buf, format="PNG")
        panel_bytes = buf.getvalue()
        present = [
            c for c in shot_shim.panels[idx].characters_present if c in anchor_bytes
        ]
        refs = [panel_bytes] + [anchor_bytes[c] for c in present]
        loc = shot_shim.primary_location
        if loc and loc in anchor_bytes:
            refs.append(anchor_bytes[loc])
        prompt = _PANEL_REPAIR_PROMPT.format(repair=repair)
        result = await self._repair_svc.edit_image(refs, prompt, size=edit_size)
        if not result.bytes:
            raise RuntimeError("panel i2i repair returned empty bytes")
        return Image.open(BytesIO(result.bytes)).convert("RGB").resize((pw, ph))

    # --- image-service adapters (raw prompts; size via the base contract) ---
    # ``size`` is a first-class param on the base ImageService contract (Mock
    # accepts-and-ignores it), so these pass it unconditionally — no signature
    # probing.

    async def _generate(self, prompt: str, *, size: str):
        return await self.image_svc.generate_image(prompt, size=size)

    async def _edit(self, refs: list[bytes], prompt: str, *, size: str):
        return await self.image_svc.edit_image(refs, prompt, size=size)

    def _report(self, kind: str, sys_id: str, exc: Exception) -> None:
        mctx = getattr(self, "_ctx", None)
        if mctx is not None and mctx.report_failure is not None:
            mctx.report_failure(
                kind=kind, sys_id=sys_id, error=f"{type(exc).__name__}: {exc}"
            )
