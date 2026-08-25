"""Illustration materializer — character-anchored multi-ref image generation.

Strategy: two-stage anchor + multi-reference edit.

  Stage 1 (Character anchors)
    For each entry in ``content.character_anchors``, t2i a portrait
    still using the identity-reference scaffold (KeyFrame-style: neutral
    studio backdrop, isolated subject) so the result is a clean i2i
    reference for downstream edits. Anchor bytes are kept in memory
    only — not registered as workspace artifacts.

  Stage 2 (Per-segment illustrations)
    Segment 1 → ``generate_image(prompt = overall_style + image_prompt)``.
        This image seeds the cross-segment art style (palette, brush
        stroke, mood, lighting) and IS the first page of the picture
        book.
    Segments 2..N → ``edit_image(reference_images=[seg1, *char_anchors],
                                  ref_kind="picture_book", ref_manifest=...)``
        in PARALLEL. Each segment attaches:
          - Reference 1 = segment 1 (STYLE anchor — palette / brush /
            mood / lighting; subjects in seg 1 are NOT carried over)
          - References 2..K = the portrait anchors of each character_id
            in this segment's ``characters_in_segment`` (CHARACTER
            anchors — face / hair / costume preserved)
        The MULTI-SUBJECT scaffold in ``ImageService`` already encodes
        the per-kind preservation rules; this materializer only wires
        up the bytes + manifest.

This trades a small amount of extra t2i calls (one per recurring
character) for picture-book–quality cross-segment character
consistency. Without anchors, the image model re-invents every
recurring character's face / hair / costume per segment, which
breaks the central illusion that the story is about ONE specific
protagonist.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, TYPE_CHECKING

from ..base_agent import DEFAULT_ASSET_RETRIES
from ..descriptor import BaseMaterializer, MediaAsset
from inference.generation.image_generators.service import ImageService
from inference.generation.image_generators.types import ImageSemanticContext

if TYPE_CHECKING:
    from ..base_agent import MaterializeContext

logger = logging.getLogger(__name__)


# Deterministic no-text clause appended to EVERY page prompt (t2i seed page
# and i2i tail pages alike). The illustrated chain had no such layer at all —
# the cine chain enforces wordless frames in four places (shot_prompt
# negative, storyboard prompt, keyframe evaluator, genre guidance) while a
# storytelling page went out with nothing, so any prompt whose wording implies
# a labelled plate ("anatomical illustration", "diagram", "infographic") came
# back with model-drawn labels: the topic-13 octopus page rendered "MAIN
# HEART / BRANCHIAL HEARTS / OXYGENATED BLOOD FLOW" callouts, one of them
# factually wrong, colliding with the burned key-point card. All of the film's
# words are burned in post (captions + key-point cards), where they are
# pixel-exact; words drawn inside an image are unverifiable and often garbled.
_NO_TEXT_CLAUSE = (
    " Render NO written words anywhere in the image: no labels, callouts, "
    "annotations, captions, titles, numbers, signatures or watermarks. "
    "Convey structure and relationships with shapes, arrows, color and "
    "highlighting alone — never with lettering. Any writing depicted as a "
    "physical object (a page, a sign) stays illegible texture, not readable "
    "text."
)


def _scene_prompt(image_prompt: str) -> str:
    """A page's scene text plus the deterministic no-text clause."""
    return f"{image_prompt.strip()}{_NO_TEXT_CLAUSE}"


def _as_index(raw_index: Any) -> int | None:
    """The declared index as an int, or None when none was declared."""
    if raw_index in (None, "", "null"):
        return None
    try:
        return int(raw_index)
    except (TypeError, ValueError):
        return None


def _index_offset(anchors: list[dict]) -> int:
    """+1 when the run's indices are 0-based, 0 when they are 1-based.

    The schema asks for 1-based, but nothing had ever READ this field — the
    cine chain writes it and then matches references by caption content
    instead — so the wording has never been enforced by a consumer, and heads
    do emit 0-based sets (topic 14's three bridge views came back 0, 1, 2).
    Guessing per-entry is impossible; across the whole run it is decidable: a
    genuine 1-based set never contains a 0.
    """
    declared = [
        i for i in (_as_index(a.get("reference_image_index"))
                    for a in anchors if isinstance(a, dict))
        if i is not None
    ]
    return 1 if declared and min(declared) == 0 else 0


def _reference_bytes(
    raw_index: Any, reference_paths: list[str], subject_id: str,
    offset: int = 0,
) -> bytes | None:
    """Bytes of the uploaded photo a subject is locked to, or None.

    An index the user's uploads cannot satisfy is reported loudly rather than
    silently ignored: it means the head believed a photo was locking this
    subject and the pages will not match it.
    """
    idx = _as_index(raw_index)
    if idx is None:
        if raw_index not in (None, "", "null"):
            logger.warning(
                "IllustrationMaterializer: %s has a non-numeric "
                "reference_image_index %r — anchoring from prose instead",
                subject_id, raw_index,
            )
        return None
    idx += offset
    if not 1 <= idx <= len(reference_paths):
        logger.error(
            "IllustrationMaterializer: %s is locked to reference image #%d "
            "but only %d were routed in — this subject will NOT match the "
            "user's photo",
            subject_id, idx, len(reference_paths),
        )
        return None
    path = reference_paths[idx - 1]
    try:
        return Path(path).read_bytes()
    except OSError as exc:
        logger.error(
            "IllustrationMaterializer: %s reference image %s unreadable "
            "(%s) — anchoring from prose instead", subject_id, path, exc,
        )
        return None


def _compose_anchor_generate_prompt(overall_style: str, image_prompt: str) -> str:
    """Text-to-image prompt for segment 1 (the style-anchor illustration).

    Style anchor lives up-front so the model weights it heavily when
    seeding the cross-segment visual identity.
    """
    style = overall_style.strip()
    scene = _scene_prompt(image_prompt)
    if not style:
        return scene
    return f"{style}. {scene}"


# Landscape picture-book canvas. Routed through the ImageService ``size=``
# contract (OpenAI pixel string → aspect_ratio 16:9 for fal/Gemini, ignored on
# Mock). Carries the sub_agents/illustration 1536x1024 craft (sub_agents/
# illustration/agent.py hardcoded this) so pages render wide instead of the
# gpt-image-2 default 1024x1024 square. Never injected into the prompt text.
_ILLUSTRATION_SIZE = "1536x1024"


class IllustrationMaterializer(BaseMaterializer):

    def __init__(self, image_service: ImageService) -> None:
        self.svc = image_service

    async def materialize(
        self,
        ctx: "MaterializeContext",
        asset_dict: dict[str, Any],
    ) -> list[MediaAsset]:
        content = asset_dict.get("content", {}) or {}
        overall_style = str(content.get("overall_style", "") or "").strip()
        illustrations = content.get("illustrations", []) or []
        anchors_raw = content.get("character_anchors", []) or []
        reference_paths = list(
            getattr(
                getattr(ctx, "typed_input", None), "reference_image_paths", None,
            ) or []
        )
        # Decided once for the whole run — see ``_index_offset``.
        ref_offset = _index_offset(
            [a for a in anchors_raw if isinstance(a, dict)]
        )

        if not illustrations:
            raise RuntimeError("IllustrationMaterializer: empty illustrations list")

        # ── Stage 1: t2i character anchors ───────────────────────────────
        # Identity-reference scaffold: neutral studio backdrop + portrait
        # framing, applied via ImageSemanticContext(is_identity_reference=True,
        # ref_kind="character"). Same path KeyFrame uses for character L1.
        # Anchor bytes are dict-stored for stage 2 i2i AND persisted to the
        # workspace under sys_id ``illustration_anchor_<char_id>`` for
        # debug / audit. No downstream agent declares this label in its
        # inputs, so it won't be surfaced into any consumer's
        # resolved_artifacts — purely a debug trail.
        anchor_bytes_by_char: dict[str, bytes] = {}
        # char_id -> ordered [(from_segment, bytes)] for declared states
        state_anchors_by_char: dict[str, list[tuple[str, bytes]]] = {}
        assets: list[MediaAsset] = []
        for entry in anchors_raw:
            if not isinstance(entry, dict):
                continue
            char_id = str(entry.get("character_id", "") or "").strip()
            appearance = str(entry.get("appearance_prompt", "") or "").strip()
            if not char_id or not appearance:
                logger.warning(
                    "IllustrationMaterializer: skipping anchor entry "
                    "(character_id=%r, appearance_prompt empty=%s)",
                    char_id, not appearance,
                )
                continue

            anchor_ctx = ImageSemanticContext(
                prompt_summary=appearance,
                is_identity_reference=True,
                # picture-book ref_kind makes anchor t2i use painterly
                # scaffold + lets overall_style pass through, so anchors
                # match the segments' folk-illustration aesthetic instead
                # of the cinematic photoreal default.
                ref_kind="character_picturebook",
                style_notes=[overall_style] if overall_style else [],
            )
            # A subject whose look is LOCKED to a photo the user uploaded is
            # anchored FROM that photo (i2i), not invented from prose (t2i).
            # Prose does not lock a look: topic 14's brief said "a single
            # segmental arch" and asked for the film to match three uploaded
            # bridge photos — described-only, the pages came back with five
            # arches. The edit re-renders the real subject in the book's own
            # medium while keeping its actual geometry and materials.
            locked_bytes = _reference_bytes(
                entry.get("reference_image_index"), reference_paths, char_id,
                offset=ref_offset,
            )
            last_exc: Exception | None = None
            anchor_bytes: bytes | None = None
            for attempt in range(1, DEFAULT_ASSET_RETRIES + 1):
                try:
                    if locked_bytes is not None:
                        result = await self.svc.edit_image(
                            reference_images=[locked_bytes],
                            semantic_context=anchor_ctx,
                            ref_kind="picture_book",
                            ref_manifest=[
                                "Reference 1: a REAL PHOTOGRAPH of this exact "
                                "subject, supplied by the user. Reproduce it "
                                "faithfully — same structure, proportions, "
                                "materials, distinguishing features and count "
                                "of parts (arches, wheels, windows, storeys). "
                                "Re-render it in the piece's art style; do NOT "
                                "redesign it, and do NOT substitute a "
                                "generic example of the same kind of thing."
                            ],
                            size=_ILLUSTRATION_SIZE,
                        )
                    else:
                        result = await self.svc.generate_image(
                            semantic_context=anchor_ctx,
                            size=_ILLUSTRATION_SIZE,
                        )
                    anchor_bytes = result.bytes
                    if anchor_bytes:
                        break
                    last_exc = RuntimeError("image call returned empty bytes")
                except Exception as exc:
                    last_exc = exc
                logger.warning(
                    "[attempt %d/%d] IllustrationMaterializer: anchor "
                    "generation failed for %s: %s",
                    attempt, DEFAULT_ASSET_RETRIES, char_id, last_exc,
                )

            if not anchor_bytes:
                # A missing anchor degrades but does not break the run:
                # downstream segments that reference this char will fall
                # back to seg-1-as-only-reference (style only). Log loudly.
                logger.error(
                    "IllustrationMaterializer: failed to generate anchor "
                    "for %s after %d attempts; segments referencing %s "
                    "will lack character identity consistency: %s",
                    char_id, DEFAULT_ASSET_RETRIES, char_id, last_exc,
                )
                continue
            anchor_bytes_by_char[char_id] = anchor_bytes
            # Audit-only persistence; sys_id distinct from page assets
            # so caption resolution against `illustration_<seg_id>` is
            # unaffected.
            assets.append(
                MediaAsset(
                    sys_id=f"illustration_anchor_{char_id}",
                    data=anchor_bytes,
                    extension="png",
                    uri_holder={},
                )
            )

            # ── Per-STATE anchors (story-driven appearance changes) ──
            # One extra anchor per declared appearance state, i2i-edited
            # from the PREVIOUS state's anchor so identity stays locked
            # while the changed feature (hair, costume, injury) updates.
            # Appearance lives in the reference channel: pages after the
            # state boundary attach this anchor instead of the base one
            # (selection in _anchor_for), so no scene-prose restatement
            # is needed — the per-page-prose approach measured 2/8 LLM
            # compliance on the Magi haircut.
            prev_bytes = anchor_bytes
            for st in entry.get("appearance_states", []) or []:
                if not isinstance(st, dict):
                    continue
                st_id = str(st.get("state_id", "") or "").strip()
                st_from = str(st.get("from_segment", "") or "").strip()
                st_look = str(st.get("appearance_prompt", "") or "").strip()
                if not st_id or not st_from or not st_look:
                    logger.warning(
                        "IllustrationMaterializer: skipping malformed "
                        "appearance_state %r for %s", st_id or st, char_id,
                    )
                    continue
                st_bytes: bytes | None = None
                last_exc = None
                for attempt in range(1, DEFAULT_ASSET_RETRIES + 1):
                    try:
                        result = await self.svc.edit_image(
                            reference_images=[prev_bytes],
                            semantic_context=ImageSemanticContext(
                                prompt_summary=st_look,
                                is_identity_reference=True,
                                ref_kind="character_picturebook",
                                style_notes=(
                                    [overall_style] if overall_style else []
                                ),
                            ),
                            ref_kind="picture_book",
                            ref_manifest=[
                                "Reference 1: CHARACTER anchor — render the "
                                "EXACT same person (face, age, body type, "
                                "wardrobe identical) with ONLY this change: "
                                f"{st_look}"
                            ],
                            size=_ILLUSTRATION_SIZE,
                        )
                        st_bytes = result.bytes
                        if st_bytes:
                            break
                        last_exc = RuntimeError("edit_image returned empty bytes")
                    except Exception as exc:
                        last_exc = exc
                    logger.warning(
                        "[attempt %d/%d] IllustrationMaterializer: state "
                        "anchor %s/%s failed: %s",
                        attempt, DEFAULT_ASSET_RETRIES, char_id, st_id, last_exc,
                    )
                if not st_bytes:
                    logger.error(
                        "IllustrationMaterializer: state anchor %s/%s failed "
                        "after %d attempts; pages from %s will fall back to "
                        "the previous state's look: %s",
                        char_id, st_id, DEFAULT_ASSET_RETRIES, st_from, last_exc,
                    )
                    continue
                state_anchors_by_char.setdefault(char_id, []).append(
                    (st_from, st_bytes)
                )
                prev_bytes = st_bytes
                assets.append(
                    MediaAsset(
                        sys_id=f"illustration_anchor_{char_id}_{st_id}",
                        data=st_bytes,
                        extension="png",
                        uri_holder={},
                    )
                )

        logger.info(
            "IllustrationMaterializer: %d/%d character anchors generated "
            "(+%d state anchors)",
            len(anchor_bytes_by_char), len(anchors_raw),
            sum(len(v) for v in state_anchors_by_char.values()),
        )

        def _anchor_for(char_id: str, seg_id: str) -> bytes | None:
            """Anchor bytes for this character AT this segment: the latest
            declared state whose from_segment <= seg_id (seg ids are
            zero-padded so string order == story order), else the base
            anchor."""
            chosen = anchor_bytes_by_char.get(char_id)
            for st_from, st_bytes in state_anchors_by_char.get(char_id, []):
                if st_from <= seg_id:
                    chosen = st_bytes
            return chosen

        # ── Stage 2 / Seg 1: style anchor (also a delivered page) ──
        # When seg-1 features cast members it MUST render through the same
        # character-anchored edit path as the tail: a bare t2i here invents
        # a fresh look for any page-1 character (a host opening the show, a
        # protagonist's first appearance), which then disagrees with every
        # anchored later page — live drift on the topic-13 podcast (page-1
        # host ≠ anchored page-8 host). Castless seg-1 keeps the t2i path
        # (nothing to anchor; the page seeds style alone). Style coherence
        # holds on both paths: anchors are generated WITH overall_style, so
        # an anchored seg-1 inherits the same aesthetic it seeds downstream.
        first = illustrations[0]
        first_chars = [
            str(c).strip()
            for c in first.get("characters_in_segment", []) or []
            if isinstance(c, str) and str(c).strip()
        ]
        first_refs: list[bytes] = []
        first_manifest: list[str] = []
        for char_id in first_chars:
            anchor = _anchor_for(char_id, str(first.get("segment_id", "seg_001") or "seg_001"))
            if anchor is None:
                logger.warning(
                    "IllustrationMaterializer: seg-1 lists character %s "
                    "but no anchor available; skipping that ref", char_id,
                )
                continue
            first_refs.append(anchor)
            first_manifest.append(
                f"Reference {len(first_refs)}: CHARACTER anchor for "
                f"{char_id} (preserve identity — face, body type, and default look — but any appearance state the scene prompt explicitly changes, e.g. hair cut short, a new costume, an injury, OVERRIDES the anchor)"
            )
        first_prompt = _compose_anchor_generate_prompt(
            overall_style, first.get("image_prompt", ""),
        )
        last_exc = None
        seg1_bytes: bytes | None = None
        for attempt in range(1, DEFAULT_ASSET_RETRIES + 1):
            try:
                if first_refs:
                    first_result = await self.svc.edit_image(
                        reference_images=first_refs,
                        semantic_context=ImageSemanticContext(
                            prompt_summary=_scene_prompt(
                                str(first.get("image_prompt", "") or "")),
                            style_notes=[overall_style] if overall_style else [],
                        ),
                        ref_kind="picture_book",
                        ref_manifest=first_manifest,
                        size=_ILLUSTRATION_SIZE,
                    )
                else:
                    first_result = await self.svc.generate_image(
                        prompt=first_prompt, size=_ILLUSTRATION_SIZE,
                    )
                seg1_bytes = first_result.bytes
                if seg1_bytes:
                    break
                last_exc = RuntimeError("image call returned empty bytes")
            except Exception as exc:
                last_exc = exc
            logger.warning(
                "[attempt %d/%d] IllustrationMaterializer: seg-1 style "
                "anchor generation failed: %s",
                attempt, DEFAULT_ASSET_RETRIES, last_exc,
            )

        if not seg1_bytes:
            raise RuntimeError(
                f"IllustrationMaterializer: seg-1 style anchor failed after "
                f"{DEFAULT_ASSET_RETRIES} attempts: {last_exc}"
            )

        # Local uri_holder dicts — Pattern B. ArtifactWriter still needs
        # a dict per asset to stamp uri into for ArtifactRef bookkeeping,
        # but it is NOT shared with the persisted entry: the entry JSON
        # carries no uri / image block, downstream finds the PNG by
        # caption-based resolution against sys_id ``illustration_<seg_id>``.
        anchor_uri_holder: dict[str, Any] = {}
        assets.append(
            MediaAsset(
                sys_id=f"illustration_{first.get('segment_id', 'seg_001')}",
                data=seg1_bytes,
                extension="png",
                uri_holder=anchor_uri_holder,
            )
        )

        # ── Stage 2 / Seg 2..N: parallel multi-ref edit ─────────────────
        # Each tail segment attaches:
        #   Reference 1: seg-1 (STYLE anchor)
        #   References 2..K: character anchors for chars in this segment
        # The service-layer multi-subject scaffold (`_EDIT_PREFIX_MULTI_SUBJECT`)
        # tells the model to preserve STYLE refs for palette/brush/mood
        # only and CHARACTER refs for face/hair/costume identity.
        async def _edit_one(entry: dict) -> bytes | Exception:
            seg_id = str(entry.get("segment_id", "") or "")
            scene = str(entry.get("image_prompt", "") or "")
            chars_in_seg = [
                str(c).strip()
                for c in entry.get("characters_in_segment", []) or []
                if isinstance(c, str) and str(c).strip()
            ]

            refs: list[bytes] = [seg1_bytes]
            ref_manifest: list[str] = [
                "Reference 1: STYLE anchor (the picture-book art-style — "
                "preserve palette, brush stroke, mood, lighting only)"
            ]
            ref_n = 2
            for char_id in chars_in_seg:
                anchor = _anchor_for(char_id, seg_id)
                if anchor is None:
                    logger.warning(
                        "IllustrationMaterializer: segment %s lists "
                        "character %s but no anchor available; "
                        "skipping that ref",
                        seg_id, char_id,
                    )
                    continue
                refs.append(anchor)
                ref_manifest.append(
                    f"Reference {ref_n}: CHARACTER anchor for {char_id} "
                    f"(preserve identity — face, body type, and default look — but any appearance state the scene prompt explicitly changes, e.g. hair cut short, a new costume, an injury, OVERRIDES the anchor)"
                )
                ref_n += 1

            edit_ctx = ImageSemanticContext(
                prompt_summary=_scene_prompt(scene),
                style_notes=[overall_style] if overall_style else [],
            )
            try:
                result = await self.svc.edit_image(
                    reference_images=refs,
                    semantic_context=edit_ctx,
                    ref_kind="picture_book",
                    ref_manifest=ref_manifest,
                    size=_ILLUSTRATION_SIZE,
                )
                if result.bytes:
                    return result.bytes
                return RuntimeError("edit_image returned empty bytes")
            except Exception as exc:
                return exc

        tail = illustrations[1:]
        if tail:
            results: dict[int, bytes] = {}
            last_excs: dict[int, Exception] = {}
            for attempt in range(1, DEFAULT_ASSET_RETRIES + 1):
                pending_idxs = [i for i in range(len(tail)) if i not in results]
                if not pending_idxs:
                    break
                pending_entries = [tail[i] for i in pending_idxs]
                partial = await asyncio.gather(
                    *(_edit_one(e) for e in pending_entries),
                    return_exceptions=True,
                )
                for idx, outcome in zip(pending_idxs, partial):
                    if isinstance(outcome, bytes) and outcome:
                        results[idx] = outcome
                    elif isinstance(outcome, Exception):
                        last_excs[idx] = outcome
                    else:
                        last_excs[idx] = RuntimeError(f"unexpected outcome: {outcome!r}")
                logger.info(
                    "[attempt %d/%d] IllustrationMaterializer: %d/%d tail "
                    "edits successful",
                    attempt, DEFAULT_ASSET_RETRIES, len(results), len(tail),
                )

            if len(results) < len(tail):
                failed_idxs = [i for i in range(len(tail)) if i not in results]
                failed_seg_ids = [
                    tail[i].get("segment_id", f"#{i+1}") for i in failed_idxs
                ]
                first_exc = last_excs.get(failed_idxs[0])
                raise RuntimeError(
                    f"IllustrationMaterializer: edit_image failed for "
                    f"{len(failed_idxs)}/{len(tail)} tail segments after "
                    f"{DEFAULT_ASSET_RETRIES} attempts: {failed_seg_ids}; "
                    f"first error: {first_exc}"
                )

            for idx, entry in enumerate(tail):
                # Per-entry local uri_holder — see anchor for rationale.
                tail_uri_holder: dict[str, Any] = {}
                assets.append(
                    MediaAsset(
                        sys_id=f"illustration_{entry.get('segment_id', 'seg_xxx')}",
                        data=results[idx],
                        extension="png",
                        uri_holder=tail_uri_holder,
                    )
                )

        logger.info(
            "IllustrationMaterializer: produced %d/%d page images "
            "(%d in-memory character anchors used)",
            len(assets), len(illustrations), len(anchor_bytes_by_char),
        )
        return assets
