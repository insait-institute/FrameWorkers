"""SubtitleAgent — Whisper word-level ASR + LLM cleanup + ffmpeg subtitle burn-in.

For post-Seedance video (per-shot mp4 or concat'd main.mp4) that has
Seedance-baked lip-synced speech audio. The caption must track where Seedance
ACTUALLY speaks — it does NOT follow story.json ``panel.time_range`` — so timing
comes from ASR of the rendered audio, not the story plan.

Two hard lessons baked into this module (both measured, sh_003 / sherlock_03):

  1. TIMING — use ``audio.transcriptions`` with ``timestamp_granularities=
     ["word","segment"]``. This is the ONLY combo that yields audio-accurate
     timestamps. The ``audio.translations`` endpoint AND segment-only granularity
     both anchor the first cue near 0s regardless of real speech onset (observed
     ~3.8s early on sherlock_03 — the dialogue starts at 3.78s but the cue
     claimed 0.00). So we transcribe with WORD timestamps and build cues from the
     word onsets; we never trust ``translations`` timing nor ``response_format=
     "srt"`` (which can't carry word granularity).

  2. TEXT — whisper-1 returns ALL-CAPS, under-punctuated, sometimes-misheard text
     for this kind of synthetic speech, and its ``translations`` task degrades
     timestamps to fake round numbers. So we transcribe in the SPOKEN language
     (good timing) and run a single LLM pass to (a) fix capitalization /
     punctuation / proper nouns and (b) translate to English when requested. The
     LLM rewrites each cue 1:1 — it never re-times, merges, or drops cues, so the
     audio-accurate timing is preserved.

Word-level cues are GROUPED into short on-screen lines (pause-gap / max-duration /
max-chars) so the caption reveals roughly as it is spoken instead of dumping a
whole 6-second sentence at once.

Entry points:
  * ``transcribe_segments`` → ``[{start, end, text}]`` cues (timing + cleaned
    text). NarrationAgent uses these both to locate real silent gaps (complement
    of the speech spans) and as the dialogue subtitle cues.
  * ``transcribe_video`` → an SRT file built from those cues.
  * ``run`` → transcribe + burn-in.

Burn-in mirrors ``agents/compositor/materializer.py``: ffmpeg
``subtitles={srt}:force_style='FontName=Noto Sans CJK SC,...'`` (libass, CJK
font, white fill + black outline). We use OpenAI Whisper-1 directly (not
``select_audio_service``) to stay consistent with the rest of sub_agents.
"""
from __future__ import annotations

import asyncio
import json
import re
import subprocess
from pathlib import Path
from typing import Optional

from inference.clients import LLMClient
from inference.generation.audio_generators.service import AudioService

from .. import DEFAULT_LLM_MODEL


DEFAULT_SUBTITLE_STYLE = (
    # Alignment=2 = bottom-center; MarginV = px above the bottom edge. Keep it
    # low (~30 on 720p) so the caption hugs the bottom and doesn't ride up into
    # the picture; a 2-line cue then still sits in the lower strip.
    "Fontname=Noto Sans CJK SC,FontSize=28,Alignment=2,MarginV=30,"
    "PrimaryColour=&Hffffff&,OutlineColour=&H000000&,Outline=2,Shadow=1"
)

# Word grouping → on-screen cue. Flush the current cue when adding the next word
# would cross any of these, so a long sentence becomes several short, tightly
# timed cues instead of one block shown all at once.
_CUE_MAX_DUR_S = 4.0     # fallback word-grouper: a cue never spans more than this
_CUE_MAX_GAP_S = 0.7     # fallback word-grouper: a pause this long starts a new cue
_CUE_MAX_CHARS = 80      # ~2 lines of subtitle
# The LLM re-segmenter (`_segment_and_clean`) can't see word timing, so it may
# group words that straddle a long silent gap into one cue (text then lingers for
# 10s+). Cap each cue's on-screen duration so such a straddle disappears on time;
# normal short cues are well under this and unaffected.
_CUE_HARD_MAX_S = 7.5


async def _extract_audio(video_path: Path, out_audio: Path) -> None:
    """Extract mono 16kHz wav from video — small enough for Whisper's 25 MB
    upload limit (60s × 32 KB/s ≈ 2 MB)."""
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000",
        str(out_audio),
    ]
    result = await asyncio.to_thread(
        subprocess.run, cmd, check=False, capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"audio extract failed: "
            f"{result.stderr.decode('utf-8', errors='replace')[:400]}"
        )


def _field(obj, key: str):
    """verbose_json items come back as pydantic objects (SDK) or plain dicts."""
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


async def _transcribe_words(
    video_path: Path, *, language: Optional[str] = None,
) -> list[dict]:
    """Word-level ASR via ``transcriptions`` + word granularity →
    ``[{start, end, word}]`` (seconds).

    This is the only path with audio-accurate timestamps (see module docstring).
    ``language=None`` auto-detects the spoken language; pass an ISO code to hint.
    Requesting ``["word","segment"]`` (not ``["segment"]`` alone) is what makes
    even the segment timestamps word-aligned.
    """
    audio_path = video_path.with_suffix(".words.wav")
    await _extract_audio(video_path, audio_path)
    dur = await _ffprobe_duration(video_path)
    tts = AudioService()
    try:
        with open(audio_path, "rb") as af:
            lang_kwarg = {"language": language} if language else {}
            resp = await tts.client.audio.transcriptions.create(
                file=af,
                model="whisper-1",
                response_format="verbose_json",
                timestamp_granularities=["word", "segment"],
                **lang_kwarg,
            )
    finally:
        audio_path.unlink(missing_ok=True)

    words = (resp.get("words") if isinstance(resp, dict)
             else getattr(resp, "words", None)) or []
    out: list[dict] = []
    for w in words:
        start = _field(w, "start")
        end = _field(w, "end")
        word = (_field(w, "word") or "").strip()
        if start is None or end is None or not word:
            continue
        start = float(start); end = float(end)
        # Whisper sometimes hallucinates timestamps PAST the real audio end
        # (on trailing music / silence), which would push narration VO into
        # windows the video doesn't have (observed: a 90s clip got cues out to
        # 147s). Drop words starting past the clip; clamp an overshooting end.
        if dur and start >= dur - 0.05:
            continue
        if dur:
            end = min(end, dur)
        out.append({"start": start, "end": end, "word": word})
    out.sort(key=lambda x: x["start"])
    return out


async def _ffprobe_duration(path: Path) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=nw=1:nk=1", str(path)]
    res = await asyncio.to_thread(subprocess.run, cmd, check=False, capture_output=True)
    try:
        return float(res.stdout.decode("utf-8", errors="replace").strip())
    except (ValueError, AttributeError):
        return 0.0


# Whisper's full-file transcription sometimes drops a whole speech span (observed
# ~11s on sherlock_03 — both words and segments empty there, while a focused
# re-transcription of just that slice decodes it fine). Re-transcribe any
# inter-word gap longer than this; genuinely silent gaps just return nothing.
_RECALL_GAP_S = 3.0
_RECALL_PAD_S = 0.3  # pad each slice so its boundary words aren't clipped


async def _transcribe_slice(
    video_path: Path, start: float, end: float, *, language: Optional[str],
) -> list[dict]:
    """Word-level ASR of just ``[start, end]`` of the video (with small padding),
    returned as absolute-time ``[{start, end, word}]``. Only words landing INSIDE
    the gap are kept (padding may re-detect the boundary words already known)."""
    a = max(0.0, start - _RECALL_PAD_S)
    slice_wav = video_path.with_suffix(f".slice_{int(start * 1000)}.wav")
    cmd = ["ffmpeg", "-y", "-ss", f"{a:.3f}", "-i", str(video_path),
           "-t", f"{(end + _RECALL_PAD_S) - a:.3f}",
           "-vn", "-ac", "1", "-ar", "16000", str(slice_wav)]
    res = await asyncio.to_thread(subprocess.run, cmd, check=False, capture_output=True)
    if res.returncode != 0:
        return []
    tts = AudioService()
    try:
        with open(slice_wav, "rb") as af:
            lang_kwarg = {"language": language} if language else {}
            resp = await tts.client.audio.transcriptions.create(
                file=af, model="whisper-1", response_format="verbose_json",
                timestamp_granularities=["word", "segment"], **lang_kwarg,
            )
    except Exception:
        return []
    finally:
        slice_wav.unlink(missing_ok=True)
    words = (resp.get("words") if isinstance(resp, dict)
             else getattr(resp, "words", None)) or []
    out: list[dict] = []
    for w in words:
        ws = _field(w, "start"); we = _field(w, "end"); word = (_field(w, "word") or "").strip()
        if ws is None or we is None or not word:
            continue
        ws = float(ws) + a; we = float(we) + a
        if start - 0.05 <= ws < end + 0.05:  # inside the gap → not a dup boundary word
            out.append({"start": ws, "end": we, "word": word})
    return out


async def _recover_dropped_spans(
    video_path: Path, words: list[dict], *, language: Optional[str],
) -> list[dict]:
    """Re-transcribe each large inter-word (or leading/trailing) gap in isolation
    and splice any recovered words back in, so a span the full pass dropped still
    gets captioned. Silent gaps recover nothing and are left alone."""
    if not words:
        return words
    dur = await _ffprobe_duration(video_path)
    gaps: list[tuple[float, float]] = []
    if words[0]["start"] > _RECALL_GAP_S:
        gaps.append((0.0, words[0]["start"]))
    for a, b in zip(words, words[1:]):
        if b["start"] - a["end"] > _RECALL_GAP_S:
            gaps.append((a["end"], b["start"]))
    if dur and dur - words[-1]["end"] > _RECALL_GAP_S:
        gaps.append((words[-1]["end"], dur))
    if not gaps:
        return words
    recovered_lists = await asyncio.gather(
        *[_transcribe_slice(video_path, g0, g1, language=language) for g0, g1 in gaps]
    )
    recovered = [w for lst in recovered_lists for w in lst]
    if not recovered:
        return words
    merged = sorted(words + recovered, key=lambda w: w["start"])
    print(f"[subtitle] recall repair: re-transcribed {len(gaps)} gap(s), recovered "
          f"{len(recovered)} word(s) the full pass dropped")
    return merged


def _group_words_into_cues(words: list[dict]) -> list[dict]:
    """Greedily group word timings into short on-screen cues → ``[{start, end,
    text}]``. Flush at a ``_CUE_MAX_GAP_S`` pause, or before exceeding
    ``_CUE_MAX_DUR_S`` / ``_CUE_MAX_CHARS``. ``text`` is the raw (ASR-cased)
    word run; the LLM pass cleans it afterwards."""
    cues: list[dict] = []
    cur: Optional[dict] = None
    for w in words:
        if cur is None:
            cur = {"start": w["start"], "end": w["end"], "words": [w["word"]]}
            continue
        gap = w["start"] - cur["end"]
        dur = w["end"] - cur["start"]
        chars = len(" ".join(cur["words"])) + 1 + len(w["word"])
        if gap >= _CUE_MAX_GAP_S or dur > _CUE_MAX_DUR_S or chars > _CUE_MAX_CHARS:
            cues.append(cur)
            cur = {"start": w["start"], "end": w["end"], "words": [w["word"]]}
        else:
            cur["end"] = w["end"]
            cur["words"].append(w["word"])
    if cur is not None:
        cues.append(cur)
    return [
        {"start": c["start"], "end": c["end"], "text": " ".join(c["words"])}
        for c in cues
    ]


_SEG_SYSTEM = (
    "You are a subtitle editor. The input is an ASR word list — each item is "
    '{{"i": index, "w": word}} in spoken order — and the words are ALL-CAPS, '
    "unpunctuated, and occasionally mis-heard. Re-segment ALL of the words, in "
    "order, into on-screen subtitle cues. For each cue return three fields: "
    '"w0" = index of its first word, "w1" = index of its last word, and "text" = '
    "those words rewritten as a clean subtitle line — correct capitalization, "
    "punctuation and proper nouns, fixing an obvious mis-hearing only when context "
    "makes it unambiguous.{glossary} {lang} Break ONLY at natural phrase or sentence "
    "boundaries so each cue is at most ~80 characters (~12 words); never split a "
    "word across cues. Cover every index from 0 to the last with no gaps and no "
    "overlaps — each cue's w0 must equal the previous cue's w1 + 1. Return JSON "
    'EXACTLY as {{"cues":[{{"w0":<int>,"w1":<int>,"text":"<clean text>"}}]}}.'
)


# Story-grounded ASR correction. The spoken audio was GENERATED to say the film's
# authored script, so the correct spelling of every name/term lives in that script
# — ASR homophone slips (山籍→仙籍) are fixed TOWARD this vocabulary. Guardrails are
# explicit so the glossary stays a spelling reference, never a paste-over: cue count
# / order / spans are owned by the word indices, and a cue with no glossary
# counterpart keeps its ASR text. ``_glossary_block`` returns "" when no story
# context is given, so the prompt is byte-identical to the prior behaviour for
# plain callers (the bare ``subtitle.run`` path that has no story to draw on).
def _glossary_block(glossary: str) -> str:
    g = (glossary or "").strip()
    if not g:
        return ""
    return (
        " The audio was generated from this authored film script, so it is the "
        "AUTHORITATIVE spelling of every name and term below — when a cue is an "
        "obvious mis-hearing of one of these (homophone / near-homophone / split "
        "or merged characters), correct it TO the script's spelling. It is a "
        "spelling reference, NOT a transcript to paste: keep each cue matched to "
        "what its own audio span actually says, never swap in a script line a cue "
        "doesn't correspond to, never add or drop cues, and if a cue clearly says "
        "something absent from the script keep the ASR text unchanged."
        f"\n--- FILM SCRIPT ---\n{g}\n--- END SCRIPT ---"
    )


async def _segment_and_clean(
    words: list[dict], *, target_lang: Optional[str] = None,
    llm: Optional[LLMClient] = None, glossary: str = "",
) -> list[dict]:
    """Single LLM pass that re-segments the ASR word stream into clean, subtitle-
    sized cues. The LLM picks cue boundaries (at natural phrase ends, within a
    char budget) and rewrites each cue's text (casing/punctuation; rendered in
    ``target_lang`` when given); WE take each cue's timing from the word indices it
    returns, so the text is clean AND the timing stays audio-accurate. Returns
    ``[]`` on any LLM/parse failure so the caller can fall back to raw word-grouped
    cues.

    ``target_lang`` (short code, e.g. 'en' / 'zh' / 'ja'): the OUTPUT subtitle
    language. None (default) = keep the spoken language verbatim (transcribe). When
    set, render every cue in that language — translating from the spoken language
    only if it actually differs (so target='en' on English audio just cleans, while
    target='en' on Chinese audio translates). This decouples subtitle language from
    spoken language without pinning it to English."""
    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)
    _tl = (target_lang or "").strip()
    lang = (
        f"Render every cue's text in the subtitle language '{_tl}' "
        "(language code: en=English, zh=Simplified Chinese, ja=Japanese, etc.): "
        "if the spoken words are ALREADY in that language, just clean them "
        "(casing/punctuation); if they are in a DIFFERENT language, TRANSLATE them "
        "naturally and idiomatically into it. The cue boundaries / word-index spans "
        "stay tied to the spoken audio regardless."
        if _tl else
        "Keep the text in its original spoken language."
    )
    numbered = [{"i": i, "w": w["word"]} for i, w in enumerate(words)]
    try:
        raw = await llm.chat_json(
            system_prompt=_SEG_SYSTEM.format(lang=lang, glossary=_glossary_block(glossary)),
            user_prompt=json.dumps({"words": numbered}, ensure_ascii=False),
        )
        items = raw.get("cues", [])
    except Exception as exc:  # network / refusal / malformed JSON
        print(f"[subtitle] LLM segmentation failed "
              f"({type(exc).__name__}: {str(exc)[:120]}) — raw word-grouped cues")
        return []

    n = len(words)
    out: list[dict] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            w0 = int(it["w0"]); w1 = int(it["w1"]); text = str(it["text"]).strip()
        except (KeyError, ValueError, TypeError):
            continue
        if not text or w0 < 0 or w1 >= n or w0 > w1:
            continue  # drop a malformed cue; its words just go uncaptioned
        start = words[w0]["start"]
        end = min(words[w1]["end"], start + _CUE_HARD_MAX_S)
        out.append({"start": start, "end": end, "text": text})
    out.sort(key=lambda c: c["start"])
    return out


def _sentence_case(text: str) -> str:
    """Crude readability fix for raw ASR fallback text (which is ALL-CAPS): lower
    everything, then capitalize the first letter of each sentence. Loses proper-
    noun casing, but only used to fill the rare span the LLM skipped."""
    out: list[str] = []
    cap = True
    for ch in text.lower():
        if cap and ch.isalpha():
            out.append(ch.upper())
            cap = False
        else:
            out.append(ch)
        if ch in ".!?":
            cap = True
    return "".join(out)


def _uncovered_runs(cues: list[dict], words: list[dict]) -> list[tuple[int, int]]:
    """Word-index runs (inclusive) whose midpoint falls in no cue's time span —
    i.e. words the LLM segmentation dropped, which would show no subtitle."""
    spans = [(c["start"], c["end"]) for c in cues]
    runs: list[tuple[int, int]] = []
    run_start: Optional[int] = None
    for i, w in enumerate(words):
        mid = (w["start"] + w["end"]) / 2
        covered = any(s - 0.05 <= mid <= e + 0.05 for s, e in spans)
        if covered and run_start is not None:
            runs.append((run_start, i - 1))
            run_start = None
        elif not covered and run_start is None:
            run_start = i
    if run_start is not None:
        runs.append((run_start, len(words) - 1))
    return runs


def _max_gap_seconds(cues: list[dict], words: list[dict]) -> float:
    return max(
        (words[i1]["end"] - words[i0]["start"] for i0, i1 in _uncovered_runs(cues, words)),
        default=0.0,
    )


def _fill_coverage_gaps(cues: list[dict], words: list[dict]) -> list[dict]:
    """Fill any word run no cue covers with raw, sentence-cased word-grouped cues,
    so a span the LLM skipped is never left silently uncaptioned."""
    runs = _uncovered_runs(cues, words)
    if not runs:
        return cues
    filled = list(cues)
    n_added = 0
    for i0, i1 in runs:
        for c in _group_words_into_cues(words[i0:i1 + 1]):
            c["text"] = _sentence_case(c["text"])
            filled.append(c)
            n_added += 1
    filled.sort(key=lambda c: c["start"])
    print(f"[subtitle] coverage repair: LLM skipped {len(runs)} span(s); "
          f"filled {n_added} cue(s) with raw text so nothing is left uncaptioned")
    return filled


# Retry the LLM segmentation once if it leaves an uncovered run at least this long
# (a fresh sampling usually covers the whole stream); residual gaps then get the
# raw fallback above.
_COVERAGE_RETRY_GAP_S = 2.5


async def transcribe_segments(
    video_path: Path,
    *,
    language: Optional[str] = None,
    target_lang: Optional[str] = None,
    llm: Optional[LLMClient] = None,
    glossary: str = "",
) -> list[dict]:
    """ASR a video → ``[{start, end, text}]`` cleaned, audio-accurate speech cues.

    Word-level transcription (accurate timing) → one LLM pass that re-segments the
    words into short, clean cues (casing/punctuation; ``target_lang`` renders the
    cues in that subtitle language — translating from the spoken language only when
    they differ — so subtitle language is decoupled from spoken; audio stays as
    generated). ``language`` is the spoken-language hint for Whisper ASR;
    ``target_lang`` is the desired OUTPUT subtitle language — orthogonal.
    Robustness: the LLM occasionally skips a span of words (index slip) → retry
    once if a sizeable run is uncovered, then fill any residual run with raw
    sentence-cased text, so no speech is ever left without a subtitle. Falls back
    to raw word-grouped cues entirely if the LLM pass returns nothing.

    This is the timing primitive: NarrationAgent feeds the cue spans to derive the
    real silent gaps (their complement) and reuses the cues as dialogue subtitles.
    Pass ``llm`` to override the default client (sub_agents defaults to gpt-5.5).

    ``glossary`` (optional): the film's authored script text (names, terms, the
    exact dialogue lines the audio was generated from). When given, the cleanup
    pass corrects ASR homophone slips toward this vocabulary (山籍→仙籍) — text only;
    cue count / order / timing are unchanged. Empty (default) → no correction.
    """
    words = await _transcribe_words(video_path, language=language)
    if not words:
        return []
    words = await _recover_dropped_spans(video_path, words, language=language)
    cues = await _segment_and_clean(words, target_lang=target_lang, llm=llm, glossary=glossary)
    if cues and _max_gap_seconds(cues, words) >= _COVERAGE_RETRY_GAP_S:
        retry = await _segment_and_clean(words, target_lang=target_lang, llm=llm, glossary=glossary)
        if retry and _max_gap_seconds(retry, words) < _max_gap_seconds(cues, words):
            cues = retry
    if not cues:
        return _group_words_into_cues(words)
    return _fill_coverage_gaps(cues, words)


# ── Story-grounded correction of an ALREADY-FINAL cue list (re-burn path) ──
# transcribe_segments folds correction into the ASR pass. But when we re-burn an
# existing subtitle at higher resolution WITHOUT re-running ASR (and without
# disturbing the approved narration VO), the cues already exist — only their text
# needs the same homophone fix. correct_cues is that text-only pass.
_CORRECT_SYSTEM = (
    "You are a subtitle proofreader. Each input cue is ALREADY correctly segmented "
    "and timed — never change segmentation. Using the authoritative film script, "
    "fix ONLY obvious ASR mis-hearings in each cue's text (homophones, "
    "near-homophones, wrong proper nouns, split / merged words), correcting them TO "
    "the script's spelling.{glossary} Return the SAME cues in the SAME order as JSON, "
    'one output per input, EXACTLY as {{"cues":[{{"i":<int>,"text":"<corrected text>"}}]}} '
    'where "i" echoes the input index. Keep a cue\'s text identical when it needs no fix. '
    "NEVER merge, split, reorder, add or drop cues. If a cue says something with no "
    "counterpart in the script, keep its text unchanged."
)


async def correct_cues(
    cues: list[dict], *, glossary: str, llm: Optional[LLMClient] = None,
    protected_texts: frozenset = frozenset(),
) -> list[dict]:
    """Story-grounded TEXT correction of an already-final cue list — for re-burning
    a subtitle at higher resolution without re-running ASR (so the approved
    narration VO + timing stay untouched). One LLM pass fixes homophone slips
    toward ``glossary`` (the film script); cue count / order / timing are never
    changed (this does NOT re-segment). Cues whose text is in ``protected_texts``
    (exact match — e.g. narration VO lines, already-correct authored text) bypass
    the LLM. Returns a NEW list (same length / order) with only ``text`` possibly
    edited; on any LLM/parse miss the original text is kept."""
    out = [dict(c) for c in cues]
    if not (glossary or "").strip():
        return out
    editable = [i for i, c in enumerate(cues)
                if str(c.get("text", "")).strip() not in protected_texts]
    if not editable:
        return out
    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)
    payload = [{"i": i, "text": str(cues[i].get("text", ""))} for i in editable]
    try:
        raw = await llm.chat_json(
            system_prompt=_CORRECT_SYSTEM.format(glossary=_glossary_block(glossary)),
            user_prompt=json.dumps({"cues": payload}, ensure_ascii=False),
        )
        items = raw.get("cues", [])
    except Exception as exc:  # network / refusal / malformed JSON
        print(f"[subtitle] cue correction failed "
              f"({type(exc).__name__}: {str(exc)[:120]}) — keeping ASR text")
        return out
    editable_set = set(editable)
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            i = int(it["i"]); text = str(it["text"]).strip()
        except (KeyError, ValueError, TypeError):
            continue
        if text and i in editable_set:   # only touch cues we offered for edit
            out[i]["text"] = text
    return out


def _format_srt_time(t: float) -> str:
    if t < 0:
        t = 0.0
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    if ms == 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _srt_time_to_sec(t: str) -> float:
    """``HH:MM:SS,mmm`` → seconds (inverse of ``_format_srt_time``)."""
    hms, _, ms = t.strip().partition(",")
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s) + (int(ms) if ms else 0) / 1000.0


def _parse_srt(text: str) -> list[dict]:
    """Parse an SRT string → ``[{start, end, text}]`` (inverse of ``_cues_to_srt``).
    Tolerant of CRLF and multi-line cue bodies; malformed blocks are skipped."""
    cues: list[dict] = []
    for blk in re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip()):
        lines = [l for l in blk.split("\n") if l.strip() != ""]
        ts_idx = next((k for k, l in enumerate(lines) if "-->" in l), None)
        if ts_idx is None:
            continue
        a, _, b = lines[ts_idx].partition("-->")
        try:
            start, end = _srt_time_to_sec(a), _srt_time_to_sec(b)
        except (ValueError, IndexError):
            continue
        body = "\n".join(lines[ts_idx + 1:]).strip()
        if body:
            cues.append({"start": start, "end": end, "text": body})
    return cues


def _cues_to_srt(cues: list[dict]) -> str:
    lines: list[str] = []
    for i, c in enumerate(cues, start=1):
        lines.append(str(i))
        lines.append(f"{_format_srt_time(c['start'])} --> {_format_srt_time(c['end'])}")
        lines.append(c["text"])
        lines.append("")
    return "\n".join(lines)


async def transcribe_video(
    video_path: Path,
    *,
    language: Optional[str] = None,
    srt_path: Optional[Path] = None,
    target_lang: Optional[str] = None,
    llm: Optional[LLMClient] = None,
) -> Path:
    """ASR a video → SRT next to it (or at ``srt_path``). Built from word-aligned,
    LLM-cleaned cues (see ``transcribe_segments``). ``target_lang`` (e.g. 'en' /
    'zh' / 'ja') renders the captions in that subtitle language, translating from
    the spoken language only when they differ; None = keep spoken (audio kept as
    generated either way)."""
    srt_path = srt_path or video_path.with_suffix(".srt")
    cues = await transcribe_segments(
        video_path, language=language, target_lang=target_lang, llm=llm,
    )
    srt_path.write_text(_cues_to_srt(cues), encoding="utf-8")
    return srt_path


def _srt_has_cues(srt_path: Path) -> bool:
    """An SRT carries at least one cue iff it has a timestamp line (``-->``).
    A clip with no detectable speech makes Whisper emit an empty/whitespace SRT,
    which libass then rejects with "Unable to open" — so callers must detect
    this and skip the burn instead of crashing."""
    try:
        return "-->" in Path(srt_path).read_text(encoding="utf-8")
    except OSError:
        return False


async def burn_subtitle(
    video_path: Path,
    srt_path: Path,
    *,
    out_path: Optional[Path] = None,
    style: str = DEFAULT_SUBTITLE_STYLE,
) -> Path:
    """ffmpeg burn-in SRT into video → new mp4 (re-encodes video; audio copy).

    If the SRT has no cues (e.g. the clip had no speech → empty Whisper output),
    there is nothing to burn and libass would fail with "Unable to open", so we
    skip the burn and return ``video_path`` unchanged. NOTE: in that case the
    returned path is the ORIGINAL video, not ``out_path`` — callers use the
    return value (not a fixed ``out_path``), so this stays safe; out_path is
    simply not written when there are no cues."""
    if not _srt_has_cues(srt_path):
        print(f"[subtitle] no speech cues in {Path(srt_path).name} — "
              f"skipping burn-in, returning original {Path(video_path).name}")
        return video_path
    out_path = out_path or video_path.with_stem(f"{video_path.stem}_subbed")
    # Escape colons in path for libass subtitles filter (Windows-like
    # drive prefixes break the parser otherwise; Linux paths usually fine
    # but absolute paths with timestamps in their names can also bite).
    srt_escaped = str(srt_path).replace(":", r"\:")
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vf", f"subtitles={srt_escaped}:force_style='{style}'",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        str(out_path),
    ]
    result = await asyncio.to_thread(
        subprocess.run, cmd, check=False, capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"burn-in failed: "
            f"{result.stderr.decode('utf-8', errors='replace')[:400]}"
        )
    return out_path


async def run(
    video_path: Path,
    *,
    out_path: Optional[Path] = None,
    language: Optional[str] = None,
    style: str = DEFAULT_SUBTITLE_STYLE,
    target_lang: Optional[str] = None,
    llm: Optional[LLMClient] = None,
) -> dict:
    """End-to-end: transcribe + burn-in. Returns paths to SRT + subtitled mp4.

    ``language=None`` (default) lets Whisper auto-detect the spoken language.
    ``target_lang`` (e.g. 'en') renders captions in that subtitle language,
    translating from the spoken language only when they differ; None = keep spoken.
    ``llm`` overrides the cleanup client (default ``DEFAULT_LLM_MODEL``)."""
    mode = f"→{target_lang}" if target_lang else f"(language={language or 'auto'})"
    print(f"[subtitle] transcribing {video_path.name} {mode} via Whisper (word-level)...")
    srt_path = await transcribe_video(
        video_path, language=language, target_lang=target_lang, llm=llm,
    )
    print(f"[subtitle] SRT generated: {srt_path}")

    print(f"[subtitle] burning in subtitle to {video_path.name}...")
    subbed_path = await burn_subtitle(video_path, srt_path, out_path=out_path, style=style)
    print(f"[subtitle] OK  · {subbed_path}")

    return {
        "srt_path": str(srt_path),
        "subtitled_video_path": str(subbed_path),
    }
