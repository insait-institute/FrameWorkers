"""Evaluator for ClipAgent output (Clip Package).

Layer 1 only (L2 intentionally not overridden — ClipAgent output is entirely
structural: ids, durations, transitions, scene grouping). The video-gen prompt
text is NOT in ClipPlan — it rides the FILE/PATH channel and is read off disk
by ClipMaterializer (a missing prompt file is raised there, not here).

Layer 1 -- structural checks:
  - shot_id format ``^sh_\\d{3}$`` and global-sequential numbering
    (sh_001, sh_002, … across the whole package, no gaps). Owned by the LLM
    via the template + system prompt; enforced here so drift surfaces as
    rework rather than a silent Python-side patch-up (CLAUDE.md §7).
  - duration_sec must be in the SELECTED video backend's accepted set
    (BACKEND-AWARE — NOT a hardcoded {5,10}). The accepted set is derived
    from the same single decision point that picks the runtime backend
    (``FW_VIDEO_BACKEND`` env, mirrored by
    ``inference.generation.select_video_service``): ARK/Seedance accepts
    4–15s (integers), Kling v3 accepts {5,10,15}, Kling v2.6 accepts {5,10}.
    When the backend is mocked or unclear we accept the union {5,10,15} and
    note it in the error message.
  - assembly.transitions reference declared shot_ids; transition_type valid.

Layer 3 (post-materialization asset eval) is intentionally absent — per-clip
render failures are raised by ClipMaterializer after it exhausts its internal
partial-resume retry budget, so the outer run loop catches them directly
(mirrors VideoEvaluator / VideoMaterializer).
"""

from __future__ import annotations

import os
import re

from ..base_evaluator import BaseEvaluator
from .schema import ClipAgentOutput


_SHOT_ID_PATTERN = re.compile(r"^sh_\d{3}$")
_VALID_TRANSITIONS = {"cut", "dissolve", "fade", "soft"}

# Union fallback when media generation is mocked: accept what any backend
# might take, since no real service will see these numbers.
_FALLBACK_DURATIONS: set[int] = {5, 10, 15}


def _allowed_durations() -> tuple[set[int], str]:
    """Derive the accepted per-clip duration set from the SELECTED backend.

    Mirrors ``inference.generation.select_video_service``'s decision logic so
    the evaluator's accepted set matches what the runtime backend will
    actually honour — WITHOUT importing/instantiating the service (which would
    require live API keys). When real-media gen is off (mock) or the backend
    is unknown we return the union ``{5,10,15}`` and say so in the label.

    Returns ``(allowed_set, human_label)``.
    """
    real = os.getenv("FW_USE_REAL_MEDIA_GEN", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    if not real:
        return set(_FALLBACK_DURATIONS), "mock backend → union {5,10,15}"

    # Same default as select_video_service, and the same fall-through: anything
    # unrecognised lands on ARK. This used to default to "fal" and fall through
    # to a Kling branch, so on the DEFAULT configuration the evaluator accepted
    # 3s (ARK rejects it) and rejected 6s (ARK accepts it) — a valid shot was
    # failed as a structure error and sent back for rework.
    backend = os.getenv("FW_VIDEO_BACKEND", "ark").strip().lower()
    if backend in ("veo",):
        # Veo 3.1 fast clamps to _MAX_SECONDS = 8.
        return set(range(1, 9)), "Veo 3.1 (1–8s)"
    if backend in ("wavespeed", "wave_speed", "ws"):
        # WaveSpeed Seedance-style endpoints accept 5 or 10.
        return {5, 10}, "WaveSpeed (5 or 10s)"
    if backend in ("hunyuan", "hy"):
        # HunyuanVideo-I2V training distribution caps ≈5s.
        return {5}, "Hunyuan (≈5s)"
    # ark / seedance / volcano, and anything unrecognised: 4–15s, integer.
    return set(range(4, 16)), "ARK/Seedance (4–15s)"


class ClipEvaluator(BaseEvaluator[ClipAgentOutput]):

    # ------------------------------------------------------------------
    # Layer 1 -- Rule-based structural validation
    # ------------------------------------------------------------------

    def check_structure(self, output: ClipAgentOutput) -> list[str]:
        errors: list[str] = []
        c = output.content
        clips = c.clips

        # --- Required content ---
        if not clips:
            errors.append("clips list is empty")

        # --- shot_id format + global sequential numbering ---
        all_shot_ids: list[str] = []
        format_ok = True
        for clip in clips:
            sid = clip.shot_id or ""
            all_shot_ids.append(sid)
            if not _SHOT_ID_PATTERN.match(sid):
                errors.append(
                    f"shot_id {sid!r} does not match required format "
                    f"^sh_NNN$ (e.g. sh_001, sh_002, sh_012)"
                )
                format_ok = False
        if format_ok and all_shot_ids:
            expected = [f"sh_{i:03d}" for i in range(1, len(all_shot_ids) + 1)]
            if all_shot_ids != expected:
                errors.append(
                    "shot_ids must be globally sequential starting at sh_001 "
                    f"with no gaps or restarts; got {all_shot_ids!r}"
                )

        # --- duration_sec must be in the SELECTED backend's accepted set ---
        allowed, label = _allowed_durations()
        for clip in clips:
            d = clip.duration_sec
            # Accept int-valued floats (5.0 == 5); reject anything off-grid.
            if float(d) != int(d) or int(d) not in allowed:
                errors.append(
                    f"shot {clip.shot_id} duration_sec={d} is not in the "
                    f"selected backend's accepted set "
                    f"{sorted(allowed)} ({label})"
                )

        # --- Assembly: transitions reference declared shots; type valid ---
        declared = {clip.shot_id for clip in clips}
        for tr in c.assembly.transitions:
            if tr.from_shot_id and tr.from_shot_id not in declared:
                errors.append(
                    f"assembly transition references unknown from_shot_id "
                    f"{tr.from_shot_id!r}"
                )
            if tr.to_shot_id and tr.to_shot_id not in declared:
                errors.append(
                    f"assembly transition references unknown to_shot_id "
                    f"{tr.to_shot_id!r}"
                )
            if tr.transition_type and tr.transition_type not in _VALID_TRANSITIONS:
                errors.append(
                    f"assembly transition has unknown type "
                    f"{tr.transition_type!r} (allowed: {sorted(_VALID_TRANSITIONS)})"
                )

        # --- shot_order, when present, must cover exactly the declared shots ---
        order = c.assembly.shot_order
        if order and set(order) != declared:
            errors.append(
                "assembly.shot_order must list exactly the declared shot_ids; "
                f"got {order!r} vs clips {sorted(declared)}"
            )

        return errors

    # Note: evaluate_creative is intentionally NOT overridden.
    # ClipAgent output is entirely structural (ids, durations, transitions,
    # scene grouping). The video-gen prompt text is not part of this output —
    # it rides the file channel. All quality dimensions that matter are
    # checked in Layer 1.
