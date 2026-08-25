"""Clip materializer — generates per-shot video clips via VideoService.

Ports the ``sub_agents`` video-call CRAFT (``sub_agents/pipeline.py::
_call_video_volcano``: feed a per-shot AUTHORED text prompt + the shot's
storyboard SHEET bytes to ``video_service.generate_clip``) into the agents/
materializer FORM (parallel render under a Semaphore + ffmpeg assemble +
RuntimeError on unrecovered failure, mirroring
``agents/video/materializer.py``).

The video backend is PLUGGABLE: the descriptor wires
``select_video_service()`` (default ARK/Seedance when
``FW_USE_REAL_MEDIA_GEN=1`` + ``FW_VIDEO_BACKEND=ark``; swappable to fal/Kling,
Veo-via-fal, WaveSpeed, Hunyuan; ``MockVideoService`` for zero-spend
plumbing). The ``[Image N]`` → ``@图片N`` translation is INTERNAL to
ArkVideoService — this materializer passes the upstream prompt UNTOUCHED.

The per-shot video-gen text PROMPT also rides the FILE/PATH channel: the
shot_prompt stage writes each shot's authored prompt to a ``.txt`` artifact;
those land here as ``typed_input.shot_prompt_files`` (typed ImageReferenceEntry
list, paired by ``scope``). This materializer READS each prompt straight off
its file (byte-identical to what shot_prompt authored) and feeds it to the
video model — the ClipAgent LLM never touches the prompt text (no paraphrase /
drift risk; this is the same path/artifact channel the storyboard sheets use).

Responsibility boundary (CLAUDE.md):
  * Reads ONLY the agent's own output (``asset_dict``) + ``ctx.typed_input``
    (the storyboard_sheets + shot_prompt_files ImageReferenceEntry lists).
    NEVER touches resolved_artifacts or upstream payloads.
  * Returns ``list[MediaAsset]`` and does NOT write files to disk — Assistant
    persists them via ``MaterializeContext.persist_binary``.
  * Pairs each ClipPlan with its sheet AND its prompt file by
    ``scope == shot:{shot_id}``.

Per MEMORY:feedback_video_gen_must_parallel — all per-shot generate_clip calls
run concurrently under an asyncio.Semaphore (no sequential for-loop).
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING, Any

from ..base_agent import DEFAULT_ASSET_RETRIES
from ..descriptor import BaseMaterializer, MediaAsset
from inference.generation.video_generators.service import VideoService

if TYPE_CHECKING:
    from ..base_agent import MaterializeContext
    from .schema import ClipAgentInput

logger = logging.getLogger(__name__)

# fal/ARK safe concurrency ceiling (MEMORY:feedback_video_gen_must_parallel).
_VIDEO_CONCURRENCY = 8

# Render resolution — 480p default = cheapest Seedance gen, then the downstream
# upscale stage (FW_UPSCALE) super-resolves to HD. Mirrors sub_agents/
# pipeline.py::_VIDEO_RESOLUTION (FW_SUB_AGENTS_VIDEO_RES). Only the ARK/Seedance
# backend honors this (per-token billing → 480p is a real cost saving); fal/Kling
# is duration-priced and ignores the resolution kwarg (harmless no-op there).
_CLIP_VIDEO_RESOLUTION = os.getenv("FW_CLIP_VIDEO_RES", "480p").strip() or "480p"

# Per-shot clip duration is PINNED to 15s (FW_CLIP_DURATION_SEC override). The brain
# authors ShotIntent.duration_s (=15 here), but it does NOT propagate through the
# keyframe package to ClipAgent (keyframe content carries shot_visuals, no duration),
# so the LLM's clip-plan duration_sec drifted to a 5s guess. Hardcoding here =
# deterministic 15s clips (matches the sub_agents pipeline). Seedance 2.0 supports
# up to 15s/clip. (Proper fix = wire ShotIntent.duration_s through to ClipAgent; until
# then this pin is the source of truth.)
_CLIP_DURATION_SEC = float(os.getenv("FW_CLIP_DURATION_SEC", "15") or "15")


class ClipMaterializer(BaseMaterializer):
    """Generate one video clip per shot, then assemble the final film.

    Constructor:
        video_service: a ``VideoService`` instance chosen by
            ``select_video_service`` (real ARK/fal/… or ``MockVideoService``).
    """

    def __init__(self, video_service: VideoService) -> None:
        self.video_svc = video_service

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_local_path(uri: str) -> str:
        if not uri:
            return ""
        return uri[7:] if uri.startswith("file://") else uri

    def _build_sheet_index(
        self, typed_input: "ClipAgentInput"
    ) -> dict[str, str]:
        """Map shot_id → storyboard-sheet image path from ``storyboard_sheets``.

        Each ``ImageReferenceEntry`` carries a direct ``path`` + a ``scope``
        like ``"shot:sh_001"``; we parse the scope to pair a sheet with its
        shot. No upstream keyframes JSON unwrap is needed — InputResolver has
        already matched the sheets to the storyboard_sheets label by caption.
        """
        index: dict[str, str] = {}
        for img in typed_input.storyboard_sheets:
            scope = img.scope or ""
            if not scope.startswith("shot:"):
                continue
            shot_id = scope[5:]
            if not shot_id or shot_id in index:
                continue
            path = self._normalize_local_path(img.path)
            if path:
                index[shot_id] = path
        return index

    def _build_prompt_index(
        self, typed_input: "ClipAgentInput"
    ) -> dict[str, str]:
        """Map shot_id → per-shot prompt .txt path from ``shot_prompt_files``.

        Mirrors ``_build_sheet_index``: each prompt-file ``ImageReferenceEntry``
        carries a direct ``path`` + a ``scope`` like ``"shot:sh_001"`` (the
        shot_prompt stage's per-shot sys_id scope). We parse the scope to pair
        a prompt file with its shot — the SAME path/artifact channel the
        storyboard sheets ride, so the video-API prompt is read off disk
        verbatim rather than re-emitted by the consumer's LLM.
        """
        index: dict[str, str] = {}
        for ref in typed_input.shot_prompt_files:
            scope = ref.scope or ""
            if not scope.startswith("shot:"):
                continue
            shot_id = scope[5:]
            if not shot_id or shot_id in index:
                continue
            path = self._normalize_local_path(ref.path)
            if path:
                index[shot_id] = path
        return index

    @staticmethod
    def _load_image_bytes(path: str) -> bytes | None:
        if not path or not os.path.isfile(path):
            return None
        try:
            with open(path, "rb") as fh:
                return fh.read()
        except Exception:
            return None

    @staticmethod
    def _load_text(path: str) -> str | None:
        """Read a per-shot prompt file as UTF-8 text (the path/artifact channel).

        Mirrors ``_load_image_bytes`` but decodes utf-8 so the prompt fed to
        the video model is byte-identical to the bytes shot_prompt wrote.
        Returns ``None`` (not "") on a missing/unreadable file so the caller
        can distinguish "no prompt file" from "empty prompt".
        """
        if not path or not os.path.isfile(path):
            return None
        try:
            with open(path, "rb") as fh:
                return fh.read().decode("utf-8")
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def materialize(
        self,
        ctx: "MaterializeContext",
        asset_dict: dict[str, Any],
    ) -> list[MediaAsset]:
        """Generate per-shot clips + assemble the final film.

        System-generated asset ids (prefix included):
          Shot clip -- ``clip_{shot_id}``  e.g. ``clip_sh_001``  (scope shot:…)
          Final     -- ``clip_final``                            (scope global)
        """
        typed_input = ctx.typed_input  # type: ClipAgentInput
        step_id = ctx.step_id
        pending: list[MediaAsset] = []

        content = asset_dict.get("content", {}) or {}
        clips = content.get("clips", []) or []

        sheet_index = self._build_sheet_index(typed_input)
        prompt_index = self._build_prompt_index(typed_input)

        # ── Stage 1: collect per-shot render specs ────────────────────
        # The video-gen PROMPT rides the FILE/PATH channel: read it off the
        # per-shot .txt artifact (byte-identical to what shot_prompt authored)
        # — NOT from the ClipAgent LLM output. Mirrors how the storyboard sheet
        # bytes are read from disk just below.
        shot_specs: list[dict[str, Any]] = []
        for clip in clips:
            if not isinstance(clip, dict):
                continue
            shot_id = str(clip.get("shot_id", "") or "")
            duration_sec = _CLIP_DURATION_SEC  # PINNED 15s — see _CLIP_DURATION_SEC note (LLM value ignored)
            prompt_path = prompt_index.get(shot_id, "")
            text_prompt = self._load_text(prompt_path)
            if text_prompt is None:
                raise RuntimeError(
                    f"Clip {shot_id}: missing on-disk video-gen prompt file "
                    f"(shot_prompt_files scope=shot:{shot_id})"
                )
            sheet_path = sheet_index.get(shot_id, "")
            sheet_bytes = self._load_image_bytes(sheet_path)
            if sheet_bytes is None:
                raise RuntimeError(
                    f"Clip {shot_id}: missing on-disk storyboard sheet "
                    f"(storyboard_sheets scope=shot:{shot_id})"
                )
            shot_specs.append({
                "shot_id": shot_id,
                "text_prompt": text_prompt,
                "duration_sec": duration_sec,
                "sheet_bytes": sheet_bytes,
            })

        if not shot_specs:
            raise RuntimeError(
                "ClipMaterializer: no shots to render (content.clips empty or "
                "no clip carried a shot_id)"
            )

        # ── Stage 2: parallel render with partial-resume retry ────────
        # Gather all remaining specs each attempt, collect successes, retry
        # only failures next attempt. Semaphore caps backend concurrency.
        # Mirrors VideoMaterializer / feedback_video_gen_must_parallel.
        sem = asyncio.Semaphore(_VIDEO_CONCURRENCY)

        async def _gen_one(spec: dict) -> bytes | Exception:
            async with sem:
                try:
                    result = await self.video_svc.generate_clip(
                        shot_id=spec["shot_id"],
                        keyframe_images=[spec["sheet_bytes"]],
                        prompt=spec["text_prompt"],
                        duration_sec=spec["duration_sec"],
                        # generate_audio is the SOUND switch (foley + ambient +
                        # on-screen lip-synced dialogue), NOT a speech switch —
                        # caller-enforced ON because both registers need sound:
                        #   * dramatic shots → on-screen lip-synced dialogue;
                        #   * narrated/explainer shots → foley + ambient only
                        #     (human SPEECH is suppressed PER-SHOT by the
                        #     shot_prompt's [对白]/[音效] negative, and the
                        #     explanation VO is dubbed later by the narration
                        #     agent — so no double-voice).
                        # Without this the ARK/fal backends default audio OFF
                        # and even dramatic clips come out silent (the verified
                        # sub_agents foley + lip-sync craft, re-absorbed).
                        generate_audio=True,
                        # Cheap 480p gen → upscale stage lifts to HD (cost
                        # design from sub_agents). ARK honors it; fal/Kling
                        # ignores it (duration-priced).
                        resolution=_CLIP_VIDEO_RESOLUTION,
                    )
                    if result.bytes:
                        return result.bytes
                    return RuntimeError("generate_clip returned empty bytes")
                except Exception as exc:  # noqa: BLE001 — collected, re-raised below
                    return exc

        results_by_idx: dict[int, bytes] = {}
        last_excs: dict[int, Exception] = {}
        for attempt in range(1, DEFAULT_ASSET_RETRIES + 1):
            pending_idxs = [
                i for i in range(len(shot_specs)) if i not in results_by_idx
            ]
            if not pending_idxs:
                break
            pending_specs = [shot_specs[i] for i in pending_idxs]
            partial = await asyncio.gather(
                *(_gen_one(s) for s in pending_specs),
                return_exceptions=True,
            )
            for idx, outcome in zip(pending_idxs, partial):
                if isinstance(outcome, bytes) and outcome:
                    results_by_idx[idx] = outcome
                elif isinstance(outcome, Exception):
                    last_excs[idx] = outcome
                else:
                    last_excs[idx] = RuntimeError(
                        f"unexpected outcome: {outcome!r}"
                    )
            logger.info(
                "[attempt %d/%d] ClipMaterializer: %d/%d shots successful",
                attempt, DEFAULT_ASSET_RETRIES,
                len(results_by_idx), len(shot_specs),
            )

        if len(results_by_idx) < len(shot_specs):
            failed_idxs = [
                i for i in range(len(shot_specs)) if i not in results_by_idx
            ]
            failed_shot_ids = [shot_specs[i]["shot_id"] for i in failed_idxs]
            first_exc = last_excs.get(failed_idxs[0])
            raise RuntimeError(
                f"ClipMaterializer: generate_clip failed for "
                f"{len(failed_idxs)}/{len(shot_specs)} shots after "
                f"{DEFAULT_ASSET_RETRIES} attempts: {failed_shot_ids}; "
                f"first error: {first_exc}"
            )

        # ── Stage 3: emit per-shot MediaAsset (in shot order) ─────────
        clip_bytes_in_order: list[bytes] = []
        for spec_idx, spec in enumerate(shot_specs):
            shot_id = spec["shot_id"]
            sys_vid_id = f"clip_{shot_id}"
            clip_bytes = results_by_idx[spec_idx]
            clip_bytes_in_order.append(clip_bytes)
            pending.append(MediaAsset(
                sys_id=sys_vid_id, data=clip_bytes,
                extension="mp4", uri_holder={"asset_id": sys_vid_id, "format": "mp4"},
            ))

        # ── Stage 4: assemble the final film (sequential local ffmpeg) ─
        # VideoService.assemble_final concatenates the per-shot clips into one
        # mp4 (ffmpeg concat demuxer, byte-join fallback). Retry transient
        # failures, raise otherwise.
        final: dict[str, Any] = {"asset_id": "clip_final", "format": "mp4"}
        last_exc: Exception | None = None
        final_bytes: bytes | None = None
        for attempt in range(1, DEFAULT_ASSET_RETRIES + 1):
            try:
                final_bytes = await self.video_svc.assemble_final(
                    scene_bytes_list=clip_bytes_in_order
                )
                if final_bytes:
                    break
                last_exc = RuntimeError("assemble_final returned empty bytes")
            except Exception as exc:  # noqa: BLE001 — logged + retried
                last_exc = exc
            logger.warning(
                "[attempt %d/%d] Final film assembly failed: %s",
                attempt, DEFAULT_ASSET_RETRIES, last_exc,
            )

        if not final_bytes:
            raise RuntimeError(
                f"ClipMaterializer: assemble_final failed after "
                f"{DEFAULT_ASSET_RETRIES} attempts: {last_exc}"
            )

        pending.append(MediaAsset(
            sys_id="clip_final", data=final_bytes,
            extension="mp4", uri_holder=final,
        ))

        logger.info(
            "ClipMaterializer complete for %s (%d clips + final)",
            step_id, len(shot_specs),
        )
        return pending
