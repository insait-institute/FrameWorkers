"""Compositor materializer — executes composition plan via FFmpeg.

Reads the LLM-planned composition spec (color grade, subtitle burn-in)
and muxes video + audio + subtitles into a final deliverable MP4 using
FFmpeg.
"""

from __future__ import annotations

from .. import output_language as _OUT_LANG
from ..output_language import primary_subtag as _primary_subtag

import logging
import re
from typing import Any, TYPE_CHECKING

from ..descriptor import BaseMaterializer, MediaAsset
from inference.generation._srt import segments_to_srt
from inference.generation.compositor_service import CompositorService

if TYPE_CHECKING:
    from ..base_agent import MaterializeContext
    from .schema import CompositorAgentInput

logger = logging.getLogger(__name__)


def _extract_srt_texts(sub_data: Any) -> list[tuple[str, str]]:
    """Return ``(language, srt_text)`` pairs from any shape routed to
    ``subtitle_tracks``. The language tag lets the compositor burn ONLY the
    requested ``subtitle_language`` (so a source-language narrator SRT is not
    burned alongside its translation → no double / wrong-language subtitles).

    The ``subtitle_tracks`` collection label is the single rendezvous
    point for every producer of burnable captions. This extractor
    accepts all the shapes that can legitimately show up there, in
    priority order:

      1. ``TranslationAgent`` output — tracks live at
         ``content.translated_payload.content.tracks[*].srt_text``.
         Translation preserves the upstream shape under a
         ``translated_payload`` wrapper so a translated SRT remains an
         SRT; the inner tracks keep the SOURCE's language tag, so we
         re-stamp them with the OUTER ``target_language`` (the
         translation IS the target-language track).
      2. ``NarratorAgent`` SRT envelope OR legacy ``SubtitleAgent``
         output — tracks live at ``content.tracks[*].srt_text``; each
         track carries its own ``language``.
      3. ``TranscriptionAgent`` output — ``content.segments`` carries
         raw per-line timestamps + text; render to SRT here via the
         shared ``segments_to_srt`` helper (pure Python, no LLM — this
         is why SubtitleAgent is no longer a separate step: once
         dialogue is baked into the rendered clips, the ASR segments
         ARE the source of truth for what the viewer hears).
      4. A raw ``srt_text`` field at the top of ``content`` (plain-
         SRT producers).
    """
    if not isinstance(sub_data, dict):
        return []
    content = sub_data.get("content", sub_data) or {}
    if not isinstance(content, dict):
        return []

    def _lang() -> str:
        return str(content.get("language") or "").strip()

    # 1. Translated wrapper — peel, recurse, and re-stamp with target_language.
    translated = content.get("translated_payload")
    if isinstance(translated, dict):
        inner = _extract_srt_texts(translated)
        if inner:
            target = str(content.get("target_language") or "").strip()
            return [(target or lang, srt) for (lang, srt) in inner]

    # 2. tracks[].srt_text — each track carries its own language.
    tracks = content.get("tracks")
    if isinstance(tracks, list):
        out: list[tuple[str, str]] = []
        for track in tracks:
            if isinstance(track, dict):
                srt = str(track.get("srt_text") or "").strip()
                if srt:
                    out.append((str(track.get("language") or "").strip(), srt))
        if out:
            return out

    # 3. TranscriptionAgent shape — segments[{start_time, end_time, text}].
    segments = content.get("segments")
    if isinstance(segments, list) and segments:
        rendered = segments_to_srt(segments).strip()
        if rendered:
            return [(_lang(), rendered)]

    # 4. Raw srt_text at top of content.
    raw_srt = str(content.get("srt_text") or "").strip()
    if raw_srt:
        return [(_lang(), raw_srt)]

    return []


def _authored_cues_to_srt(raw_cues: Any) -> str:
    """Render ``plan.authored_cues`` as one SRT block ('' if none usable).

    Cues arrive schema-validated (AuthoredCue: text/start_sec/end_sec) but
    this reads the persisted plan dict, so it re-checks shapes defensively.
    ``segments_to_srt`` natively accepts the start_sec/end_sec key pair and
    skips empty-text segments."""
    if not isinstance(raw_cues, list):
        return ""
    cues = [c for c in raw_cues
            if isinstance(c, dict) and str(c.get("text") or "").strip()]
    if not cues:
        return ""
    return segments_to_srt(cues).strip()


def _srt_text_fingerprint(srt: str) -> str:
    """Normalized cue TEXT of an SRT (indices + timestamps dropped).

    Two tracks with the same fingerprint are the same subtitle content, so
    burning both stacks identical words on top of each other. Seen live on
    the topic-43 restoration: the planner inserted an English→English
    TranslationAgent, whose output was byte-identical to the transcript and
    carried the SAME language tag, so the language filter could not tell
    them apart and both were burned.
    """
    lines: list[str] = []
    for raw in (srt or "").splitlines():
        line = raw.strip()
        if not line or line.isdigit() or "-->" in line:
            continue
        lines.append(line.lower())
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def _dedupe_by_content(
    subtitle_pairs: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Drop tracks whose cue text duplicates an earlier track's.

    Content-based, NOT language-based: two DIFFERENT texts sharing a
    language tag (a narrator track plus a dialogue track, say) are a
    legitimate stack and survive.
    """
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for lang, srt in subtitle_pairs:
        fp = _srt_text_fingerprint(srt)
        if fp and fp in seen:
            logger.warning(
                "CompositorMaterializer: dropping subtitle track (lang=%r) "
                "whose text duplicates an earlier track — burning both would "
                "double the subtitles", lang,
            )
            continue
        if fp:
            seen.add(fp)
        out.append((lang, srt))
    return out


def _select_burn_srts(
    subtitle_pairs: list[tuple[str, str]], want_lang: str,
) -> list[str]:
    """Pick which SRT bodies to burn, given the requested subtitle language.

    ``want_lang`` is ``plan.subtitle_language`` — the LLM-inferred burn-in
    language (copied from the story's ``subtitle_language``, itself inferred
    from the user goal, NOT hardcoded). When set, keep ONLY tracks whose
    language tag matches — this is what stops a source-language narrator SRT
    (e.g. ``zh``, often tagged ``und``) from being burned alongside its ``en``
    translation → no double subtitles.

    The sentinel ``'none'`` means the author EXPLICITLY declined spoken-line
    subtitles (e.g. an ad brief saying 旁白不要烧字幕) — burn zero tracks,
    bypassing both fallbacks below. Authored cues (``plan.authored_cues``,
    e.g. the closing slogan) are a separate channel and are unaffected.

    Two fallbacks BOTH burn EVERY track on purpose:
      * ``want_lang`` empty — the story never specified a subtitle language.
      * ``want_lang`` set but matches NO track — burn all rather than ship a
        subtitle-less film.
    NOTE (double-subtitle risk): both fallbacks re-introduce double subtitles
    when MORE THAN ONE track is present (e.g. an ``und`` narrator track + an
    ``en`` translation, with want_lang empty or unmatched). Single-track inputs
    are always safe. Kept as a pure function so this selection — the no-double-
    subtitle guarantee and its risky fallbacks — is unit-testable in isolation.
    """
    # Compare PRIMARY SUBTAGS: the cine narrator tags its track 'en' and the
    # illustrated narrator tags the same language 'en-US', so exact equality
    # matched neither against a pinned value and every track got burned.
    norm = _primary_subtag(want_lang)
    if norm == "none":
        return []
    if norm:
        # An untagged track counts as a match: VoiceoverAgent and the slideshow
        # narrator both emit ``lang or "und"``, and a raw SRT body arrives with
        # "". Excluding those sent every such film down the burn-everything
        # fallback below.
        kept = [srt for (lang, srt) in subtitle_pairs
                if _primary_subtag(lang) in (norm, "", "und")]
        if kept:
            # At most ONE spoken-line track. Since rule 7 appends a
            # TranscriptionAgent pass to every film, a narrated plan now carries
            # BOTH the authored VO SRT and an ASR transcript of that same VO —
            # same words, same language, so the old language filter could not
            # separate them and the viewer got two stacked caption rows. The ASR
            # pass is preferred by construction: it is the last one appended, and
            # it describes the delivered cut rather than the intended script.
            if len(kept) > 1:
                logger.warning(
                    "compositor: %d caption tracks matched %r; burning only the "
                    "last (the transcript of the delivered cut) to avoid stacked "
                    "subtitles", len(kept), norm,
                )
            return kept[-1:]
        logger.warning(
            "compositor: no caption track matches %r (tracks: %s) — burning none "
            "rather than every language",
            norm, [lang or "und" for (lang, _) in subtitle_pairs],
        )
        return []
    return [srt for (_, srt) in subtitle_pairs]


def _resolve_overlays(plan: dict, overlay_paths: list[str]) -> list[dict]:
    """plan.image_overlays (1-based indices) -> [{path, ...}] for the service.

    An index the routed uploads cannot satisfy is reported loudly rather than
    dropped in silence: it means the planner believed an image was going on
    screen, and the finished film will not carry it.
    """
    out: list[dict] = []
    for spec in (plan.get("image_overlays") or []):
        if not isinstance(spec, dict):
            continue
        try:
            idx = int(spec.get("image_index", 0))
        except (TypeError, ValueError):
            idx = 0
        if not 1 <= idx <= len(overlay_paths):
            logger.error(
                "CompositorMaterializer: image_overlays entry points at "
                "image #%s but %d overlay image(s) were routed in — it will "
                "NOT appear in the film", spec.get("image_index"),
                len(overlay_paths),
            )
            continue
        entry = {"path": overlay_paths[idx - 1],
                 "position": spec.get("position", "bottom_right"),
                 "scale": spec.get("scale", 0.15)}
        # 0/0 means "hold for the whole film" — leave the window off entirely
        # so the service does not emit an enable= expression.
        try:
            start, end = float(spec.get("start_sec", 0)), float(spec.get("end_sec", 0))
        except (TypeError, ValueError):
            start = end = 0.0
        if end > start:
            entry["start_sec"], entry["end_sec"] = start, end
        out.append(entry)
    return out


class CompositorMaterializer(BaseMaterializer):
    """Compose final video from video + audio + subtitle inputs."""

    def __init__(self, compositor_service: CompositorService) -> None:
        self.svc = compositor_service

    async def materialize(
        self,
        ctx: "MaterializeContext",
        asset_dict: dict[str, Any],
    ) -> list[MediaAsset]:
        typed_input: CompositorAgentInput = ctx.typed_input
        content = asset_dict.get("content", {})
        plan = content.get("plan", {})

        # Local uri_holder — the persisted content JSON has no asset block;
        # ArtifactWriter still needs a dict to stamp uri into for ArtifactRef.
        uri_holder: dict[str, Any] = {}

        # Flatten each subtitle artifact (each artifact may itself carry
        # one or more tracks under content.tracks[*].srt_text) into the
        # list of SRT blobs ffmpeg will stack. Bilingual / multilingual
        # flows pass one artifact per language via the collection label.
        import json

        subtitle_pairs: list[tuple[str, str]] = []
        for raw_sub in typed_input.subtitle_json_texts:
            if not raw_sub:
                continue
            try:
                sub_data = json.loads(raw_sub)
            except (json.JSONDecodeError, TypeError):
                # Raw SRT body passed as plain text (fallback, unknown language).
                text = raw_sub.strip()
                if text:
                    subtitle_pairs.append(("", text))
                continue
            subtitle_pairs.extend(_extract_srt_texts(sub_data))

        # Burn ONLY the requested subtitle language (no double subtitles);
        # see ``_select_burn_srts`` for the match-and-fallback semantics.
        want_lang = str(plan.get("subtitle_language", "") or "")
        if _OUT_LANG.FORCED and _primary_subtag(want_lang) != "none":
            # The burn language is a deployment policy, so read it from the
            # policy rather than from the compositor LLM's copy of an OPTIONAL,
            # semantically-recalled story field: two chains never set it at all
            # and an empty value here burns EVERY track, which is how a pinned
            # language could still deliver Mandarin captions. 'none' survives —
            # it is a user intent (an ad that must show no captions), not a
            # language, and destroying it would burn text the brief rejected.
            want_lang = _OUT_LANG.TAG
        subtitle_srts = _select_burn_srts(
            _dedupe_by_content(subtitle_pairs), want_lang,
        )

        # Authored on-screen text cues (plan.authored_cues — a cine plan's
        # SUBTITLE-marked slogan / end-card lines, or an illustrated plan's
        # per-segment key-point cards; no audio counterpart). These bypass
        # the language filter on purpose: authored text is already in the
        # language the author chose to show. Passed as a ROLE-TAGGED track so
        # the service renders it as a card (own size / bold / own screen
        # edge) instead of one more caption row — a card that looks exactly
        # like the caption below it is not a card.
        subtitle_tracks: list[str | dict[str, Any]] = list(subtitle_srts)
        authored_srt = _authored_cues_to_srt(plan.get("authored_cues"))
        if authored_srt:
            subtitle_tracks.append({
                "srt": authored_srt,
                "role": "card",
                "style": plan.get("card_style") or {},
            })

        # --- Slideshow-mode branch ---
        # Route decision: illustration_image_paths populated ⇒ we are in
        # illustrated-storytelling mode, build the video track by ffmpeg
        # concat'ing images with per-segment durations. The LLM prompt
        # already rejects mutually-ambiguous inputs (both video_file_path
        # AND illustration_image_paths present), so reaching here with a
        # populated list means this is the intended branch.
        if typed_input.illustration_image_paths:
            images_with_durations = _pair_images_with_durations(
                typed_input.illustration_image_paths,
                typed_input.segment_timing_json_text,
            )
            if not images_with_durations:
                raise RuntimeError(
                    "CompositorMaterializer: slideshow mode but no "
                    "(image, duration) pairs could be built from "
                    "segment_timing — illustration_image_paths and "
                    "segment_timing_json_text are inconsistent or empty"
                )
            result_bytes = await self.svc.compose_slideshow(
                images_with_durations=images_with_durations,
                audio_path=typed_input.audio_file_path,
                subtitle_srts=subtitle_tracks,
                plan=plan,
            )
        else:
            overlays = _resolve_overlays(
                plan, list(typed_input.overlay_image_paths or []),
            )
            if overlays:
                logger.info(
                    "CompositorMaterializer: burning %d image overlay(s)",
                    len(overlays),
                )
            result_bytes = await self.svc.compose(
                video_path=typed_input.video_file_path,
                audio_path=typed_input.audio_file_path,
                subtitle_srts=subtitle_tracks,
                plan=plan,
                overlays=overlays,
            )

        if not result_bytes:
            # Composition failure with valid inputs is structural, not
            # transient — raise so the outer run loop sees the failure.
            raise RuntimeError(
                "CompositorMaterializer: compose returned empty bytes"
            )

        return [MediaAsset(
            sys_id="compositor_final",
            data=result_bytes,
            extension="mp4",
            uri_holder=uri_holder,
        )]


def _pair_images_with_durations(
    image_paths: list[str], segment_timing_json_text: str,
) -> list[tuple[str, float]]:
    """Zip illustration paths (ordered by segment) with per-segment durations.

    ``segment_timing_json_text`` is the JSON payload NarratorAgent
    emits — ``content.segment_timings = [{segment_id, duration_sec,
    ...}]`` in segment order. We match by ordinal index (path 0 ↔
    segment_timings[0]), not by segment_id text, because descriptor-side
    ``_sort_image_paths_by_segment`` already put the paths in seg_NNN
    order and NarratorAgent emits segment_timings in the same order.
    Length mismatch is tolerated: extra paths fall back to a 3-second
    default, extra timings are ignored.
    """
    import json
    DEFAULT_DUR_SEC = 3.0

    try:
        timing = json.loads(segment_timing_json_text or "{}")
    except Exception:
        timing = {}
    content = timing.get("content", timing) if isinstance(timing, dict) else {}
    segment_timings = (
        content.get("segment_timings", [])
        if isinstance(content, dict) else []
    )

    durations: list[float] = []
    for st in segment_timings:
        if not isinstance(st, dict):
            continue
        dur = float(st.get("duration_sec", 0.0) or 0.0)
        durations.append(dur if dur > 0 else DEFAULT_DUR_SEC)

    pairs: list[tuple[str, float]] = []
    for i, path in enumerate(image_paths):
        dur = durations[i] if i < len(durations) else DEFAULT_DUR_SEC
        pairs.append((path, dur))
    return pairs
