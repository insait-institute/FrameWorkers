"""NarrationAgent — add narrator voice-over to the SILENT stretches of an
already-rendered video, plus a burned-in subtitle covering narration + dialogue.

Operates on the FINISHED main video (the concat'd Seedance shots), NOT on the
storyboards — so it can place VO into the exact wordless windows and duck the
baked Seedance audio under it.

Pipeline inside ``run()``:
  1. ASR the FINISHED main video (Whisper verbose_json) → the spoken segments
     with their REAL timestamps. The silent gaps to narrate are the COMPLEMENT
     of those segments on the timeline (each >= _MIN_STRETCH_S). This places VO
     into the windows where dialogue ACTUALLY isn't — so narration can never
     collide with the baked speech the way story.json ``panel.time_range``
     (planned, NOT followed by Seedance lip-sync) would.
  2. Cumulative shot offsets from the ACTUAL rendered durations (ffprobe each
     shot mp4) — only to map a gap back to the shots it overlaps, for VO context
     (on-screen action). Timing of both narration AND dialogue comes from ASR.
  3. LLM JSON call → one narrator line per gap sized to its char budget, OR
     null to skip (SELECTIVE: let pure-SFX climaxes breathe). Plus one shared
     voice + voice_instructions (free-form Gemini-TTS voice direction).
  4. CONCURRENT Gemini TTS per line → wav; ffprobe duration; if a clip
     overflows its gap, ``atempo`` it to fit so it never steps on the next
     spoken segment.
  5. Build ONE combined SRT: narration cues (our exact TTS timing) + dialogue
     cues (the ASR segments — real-audio timing + text), both on the rendered
     timeline, so subtitle and speech never desync.
  6. ffmpeg: place each VO clip (adelay) into the main audio, DUCK the original
     under it (sidechaincompress), mux over the original video; then burn the SRT.

Backend-neutral: takes a finished video path, returns a finished video path.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path
from typing import Optional

from inference.clients import LLMClient
from inference.generation.audio_generators.gemini_tts import GeminiTTSService

from .. import DEFAULT_LLM_MODEL
from ..story.schema import StoryOutput
from ..subtitle.agent import burn_subtitle, transcribe_segments
from .schema import NarrationCue, NarrationOutput


# CJK narrated speech runs ~5-6 chars/sec at a NEUTRAL pace, but emotional /
# deliberate delivery is slower — budget at 4.0 so lines fit their window WITHOUT
# being sped up (atempo rushes the delivery and flattens the emotion). This is a
# CJK characters/sec figure; for alphabetic-language stories the LLM fits by the
# window seconds instead (passed alongside max_chars). Lower = slower / more
# dramatic; raise via env for denser narration.
_CHARS_PER_SEC = float(os.environ.get("FW_NARRATION_CHARS_PER_SEC", "4.0"))
# Stretches shorter than this can't hold a meaningful line — never narrated.
_MIN_STRETCH_S = float(os.environ.get("FW_NARRATION_MIN_STRETCH_S", "1.5"))
# Overflow tolerance before we time-compress a clip to fit its window.
_OVERFLOW_TOL_S = 0.4
_MAX_ATEMPO = 1.6  # beyond this speech gets chipmunky; trust the char budget instead
# Floor on VO playback tempo. 1.0 = natural pace (default, no change). Raise it
# (e.g. FW_NARRATION_MIN_TEMPO=1.2) to snap up shots whose VO is short for the
# window — otherwise they read slow (natural pace + trailing silence).
_MIN_ATEMPO = float(os.environ.get("FW_NARRATION_MIN_TEMPO", "1.0"))

# Burned-subtitle font size — smaller than subtitle/agent.py's default (28)
# because English subtitle lines run longer; override via run(font_size=) or env.
_SUBTITLE_FONT_SIZE = int(os.environ.get("FW_NARRATION_FONT_SIZE", "20"))
# Vertical margin from the bottom edge (libass, Alignment=2). Smaller = lower on
# screen, sitting in the storyboard's reserved bottom subtitle band. Was 50 (too
# high); env-tunable.
_SUBTITLE_MARGIN_V = int(os.environ.get("FW_NARRATION_MARGINV", "28"))


def _subtitle_style(font_size: int) -> str:
    """ffmpeg libass force_style with a tunable font size (white fill, black
    outline, bottom-center)."""
    return (
        f"Fontname=Noto Sans CJK SC,FontSize={font_size},Alignment=2,MarginV={_SUBTITLE_MARGIN_V},"
        "PrimaryColour=&Hffffff&,OutlineColour=&H000000&,Outline=2,Shadow=1"
    )


_PLAN_SYSTEM_BASE = """You are a film NARRATOR scriptwriter. The film is already shot; some moments have spoken dialogue and some are wordless. Your job: write an emotionally charged, literary voice-over — in the STORY'S OWN spoken language (see LANGUAGE below) — for the WORDLESS stretches so the audience follows the story during the silence — connective tissue between the spoken lines, NOT a redundant readout of what is obviously on screen.

LANGUAGE: the film's SPOKEN language is given explicitly in the user message as **SPOKEN LANGUAGE** — write EVERY narrator line in THAT language (it equals the characters' baked dialogue audio, which derives from the story's `dialogue_language`). ONLY if that block is absent, infer the language from the story's SETTING (1930s China → Chinese; Edo-period Japan → Japanese; Western / Norse / Anglophone fantasy → English; etc.). Match the "voice" + "voice_instructions" to that language's delivery. (On-screen SUBTITLES may be a DIFFERENT language — that is handled in the output contract below.)

You are given a list of silent stretches, each with a DURATION and a CHARACTER BUDGET (calibrated for CJK: max characters that fit when spoken aloud in that window). For EACH stretch output either:
  - a narrator line in the story's language, fitting that stretch's spoken window, OR
  - null  — leave it silent.

SELECTIVE narration (important): do NOT narrate every stretch. Stay silent (null) when:
  - the beat is a pure sound-design climax (explosion, combat, an impact) where a voice would trample the moment, or
  - the image already speaks for itself and words would be noise.
Narrate the connective / interior / stakes-bearing beats — the ones that carry comprehension forward through the silence.

Writing rules:
  - Each line MUST fit the stretch's spoken WINDOW (seconds). For CJK languages max_chars is the character budget; for alphabetic languages, judge by the seconds and keep the line comfortably speakable within them. Shorter is fine; never overflow the window.
  - Do NOT restate or paraphrase the adjacent dialogue you are given for context.
  - Tone follows the story's setting + style_anchor (era, genre, mood) AND carries its EMOTION — derive the register from THE STORY ITSELF (a tragedy reads with grief and gravity; a dark fantasy with dread; a fable with wry warmth; a mystery with taut curiosity); do NOT write detached, neutral, or report-like copy. Keep ONE consistent narratorial register across all lines.
  - Third-person narration; avoid character names verbatim unless it reads naturally.
  - No on-screen-text references, no "we see", no stage directions — just the spoken narration.

Also choose, ONCE for the whole film:
  - "voice": "" (leave empty — the Gemini TTS backend derives the voice from voice_instructions), OR an explicit Gemini prebuilt voice name (Capitalized, e.g. "Charon" deep male / "Vindemiatrix" gentle female) if the persona demands a specific one. Never use OpenAI voice names (alloy/echo/fable/nova/onyx/shimmer) — the backend silently discards them.
  - "voice_instructions": 50-120 words of English direction for Gemini TTS. MUST state the narrator's GENDER (and age) in the first sentence — the backend selects the voice from it. This is the PRIMARY emotion lever — the narration MUST sound emotionally invested, NOT flat / even / detached / newsreel-neutral. Demand: an emotional through-line tracking the story's arc (e.g. for a wartime tragedy: grief, mounting dread, aching reverence), DYNAMIC intensity (the voice tightens, swells, then drops near a whisper on the heaviest beats), weighted pauses before key words, and audible feeling held under a dignified surface. State register / timbre / accent too, but LEAD with gender + emotion. Example: "A weathered older male voice thick with grief he can barely hold back — slow and heavy, trembling on the cruelest turns, swelling with bitter reverence, falling to a hush at the end; every line sounds like it costs him something."

"""


# Informational register — for PSA / education / explainer videos (ExplainerAgent).
# Opposite stance to the dramatic base: the narrator IS the spine, narrate
# EVERY beat, plainly, and DO track the on-screen step (it's a how-to, not a
# story whose images speak for themselves).
_PLAN_SYSTEM_INFORMATIONAL = """You are the NARRATOR scriptwriter for a PUBLIC-SERVICE / EDUCATION video (公益科普 / 安全教育 / 宣传片). The video is already rendered; it is carried by YOUR voice-over. Your job: write a calm, clear, trustworthy narration that walks the viewer through the message so they understand exactly what to do.

LANGUAGE: the spoken language is given in the user message as **SPOKEN LANGUAGE** — write EVERY line in THAT language. If absent, infer from the SETTING. (On-screen SUBTITLES may differ — see the output contract.)

You are given a list of stretches, each with a DURATION and a CHARACTER BUDGET (max characters speakable in that window). For EACH stretch output a narrator line — unless the brief's shot notes for that beat genuinely call for a silent pause.

Each shot's intended narration may be provided to you in its NOTES (lines prefixed ``VO:``). When present, FOLLOW THEM CLOSELY — keep the meaning faithful, only adjust wording to fit the spoken window. Do not invent facts beyond what the notes / on-screen action convey.

Writing rules (DIFFERENT from a dramatic film narrator):
  - Narrate EVERY beat — this is a how-to; do not stay artfully silent.
  - It is CORRECT to describe / name the on-screen step ("先用流动清水冲洗伤口") — comprehension, not subtext, is the goal.
  - Plain, simple, trustworthy language. NO literary flourish, NO heightened drama, NO grief/dread. Calm and clear.
  - Tone arc: a touch of concern at the very start (the risk) → calm, professional, credible middle → clear, warm, actionable ending.
  - Each line MUST fit the stretch's spoken WINDOW (max_chars for CJK). Shorter is fine; never overflow.
  - No on-screen-text references, no "we see", no stage directions — just the spoken narration.

Use this PINNED persona shape for the whole video (do NOT vary the persona; adapt only the language wording):
  - "voice": "" (the Gemini TTS backend derives the voice from voice_instructions; never use OpenAI names like "nova" — they are silently discarded)
  - "voice_instructions": a warm, caring FEMALE public-service narrator speaking the film's SPOKEN LANGUAGE — like a trusted community doctor speaking gently to families. Clear, unhurried, with soft maternal authority; reassuring rather than clinical. A light note of concern at the opening risk, settling into steady, matter-of-fact guidance through each step, ending warm and encouraging. Natural, approachable delivery in that language — never cold, dramatic, or newsreel-stiff. (State "female" explicitly — the backend selects the voice from it.)

"""


# The SPOKEN narration ("text") is in the STORY'S OWN language (inferred from the
# setting), matching the baked dialogue audio. Only the burned SUBTITLE language
# varies — here it equals the audio language.
_OUTPUT_ZH = """
Output ONE JSON object, no prose, no code fences:
{
  "voice": "...",
  "voice_instructions": "...",
  "lines": [ {"stretch_id": "<echoed id>", "text": "<line in the story's language, or null>"}, ... ]
}
Include EXACTLY one entry per stretch, echoing each stretch_id."""

_OUTPUT_EN = """
The on-screen SUBTITLES are ENGLISH, but the SPOKEN voice-over stays in the STORY'S OWN
language. So per line:
  - "text"     = the line that will be SPOKEN aloud, IN THE STORY'S LANGUAGE (fit the window), or null.
  - "subtitle" = a natural, idiomatic ENGLISH translation of that line for the screen
                 (no length limit), or null when text is null.
(The DIALOGUE subtitles are produced separately by ASR of the rendered audio — you do NOT
translate dialogue here, ONLY your own narrator lines.)

Output ONE JSON object, no prose, no code fences:
{
  "voice": "...",
  "voice_instructions": "...",
  "lines": [ {"stretch_id": "<echoed id>", "text": "<line in story's language, or null>", "subtitle": "<English or null>"}, ... ]
}
Include EXACTLY one "lines" entry per stretch, echoing each stretch_id."""


def _plan_system(subtitle_lang: str, register: str = "dramatic") -> str:
    base = _PLAN_SYSTEM_INFORMATIONAL if register == "informational" else _PLAN_SYSTEM_BASE
    return base + (_OUTPUT_EN if subtitle_lang == "en" else _OUTPUT_ZH)


def _find_shot(story: StoryOutput, shot_id: str):
    return next((s for s in story.shots if s.shot_id == shot_id), None)


def _story_glossary(story: StoryOutput) -> str:
    """The film's authored vocabulary, for story-grounded ASR correction of the
    dialogue subtitle (see ``subtitle._glossary_block``). The baked speech audio
    was generated to say the panels' authored ``dialogue`` lines, so those lines
    ARE the ground truth the ASR is trying to recover — homophone slips (仙籍 heard
    as 山籍) get corrected back toward them. Title + setting ride along because they
    carry the same proper nouns / coined terms that the ASR also mangles."""
    parts: list[str] = []
    if (story.title or "").strip():
        parts.append(f"TITLE: {story.title.strip()}")
    setting = (getattr(story, "setting", "") or "").strip()
    if setting:
        parts.append(f"SETTING: {setting}")
    lines = [
        p.dialogue.strip()
        for shot in story.shots
        for p in shot.panels
        if p.dialogue and p.dialogue.strip()
    ]
    if lines:
        parts.append("DIALOGUE LINES (exact words the audio speaks):\n" + "\n".join(lines))
    return "\n\n".join(parts)


def _shot_at(shot_spans: list[tuple[str, float, float]], t: float) -> str:
    """shot_id whose [start, end) span contains global time ``t`` (label only)."""
    for sid, s0, s1 in shot_spans:
        if s0 <= t < s1:
            return sid
    return shot_spans[-1][0] if shot_spans else ""


def _merge_spoken(segments: list[dict]) -> list[tuple[float, float]]:
    """Merge overlapping / near-adjacent ASR speech segments into spans.

    ``segments`` are the Whisper ``[{start, end, text}]`` (already sorted). Two
    segments < 0.25s apart are treated as one continuous spoken span so a brief
    inter-word pause doesn't masquerade as a narratable gap.
    """
    if not segments:
        return []
    spans: list[list[float]] = [[segments[0]["start"], segments[0]["end"]]]
    for seg in segments[1:]:
        if seg["start"] <= spans[-1][1] + 0.25:
            spans[-1][1] = max(spans[-1][1], seg["end"])
        else:
            spans.append([seg["start"], seg["end"]])
    return [(a, b) for a, b in spans]


def _silent_gaps(segments: list[dict], main_dur: float, min_len: float) -> list[tuple[float, float]]:
    """Real silent gaps = the COMPLEMENT of merged speech spans on
    ``[0, main_dur]``, kept only when >= ``min_len``.

    This is the whole point of the ASR-driven design: VO is placed strictly
    BETWEEN where dialogue actually lands, so it can never collide with speech.
    """
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for s0, s1 in _merge_spoken(segments):
        if s0 - cursor >= min_len:
            gaps.append((cursor, s0))
        cursor = max(cursor, s1)
    if main_dur - cursor >= min_len:
        gaps.append((cursor, main_dur))
    return gaps


def _gaps_to_stretches(
    gaps: list[tuple[float, float]],
    segments: list[dict],
    shot_spans: list[tuple[str, float, float]],
    story: StoryOutput,
) -> list[dict]:
    """Turn each real silent gap into a narratable stretch dict.

    Carries GLOBAL window (gap start/end), a duration-derived char budget, the
    nearest spoken lines around the gap (ASR text — context for connective VO),
    and the on-screen action (``moment_description`` of the panels in the shots
    the gap overlaps, mapped via actual-duration offsets).
    """
    stretches: list[dict] = []
    for i, (g0, g1) in enumerate(gaps):
        duration = g1 - g0
        prev_dialogue = next(
            (s["text"] for s in reversed(segments) if s["end"] <= g0 + 0.25), None
        )
        next_dialogue = next(
            (s["text"] for s in segments if s["start"] >= g1 - 0.25), None
        )
        moments: list[str] = []
        notes: list[str] = []
        for sid, s0, s1 in shot_spans:
            if s1 > g0 and s0 < g1:  # shot overlaps the gap
                shot = _find_shot(story, sid)
                if shot:
                    moments.extend(p.moment_description for p in shot.panels)
                    if (shot.notes or "").strip():
                        notes.append(shot.notes.strip())
        stretches.append({
            "stretch_id": f"gap_{i:02d}",
            "global_start_s": round(g0, 3),
            "global_end_s": round(g1, 3),
            "duration_s": round(duration, 2),
            "max_chars": int(duration * _CHARS_PER_SEC),
            "moment_text": " / ".join(moments) if moments else "(wordless transition)",
            # Authored narration intent (ExplainerAgent writes `VO:` lines into shot.notes);
            # informational register follows these closely.
            "vo_notes": "  ".join(notes) if notes else "",
            "prev_dialogue": prev_dialogue,
            "next_dialogue": next_dialogue,
        })
    return stretches


def _user_prompt(
    story: StoryOutput,
    stretches: list[dict],
    subtitle_lang: str,
    register: str = "dramatic",
) -> str:
    blocks = []
    for st in stretches:
        block = (
            f"- stretch_id: {st['stretch_id']}\n"
            f"  seconds: {st['duration_s']}   max_chars: {st['max_chars']}\n"
            f"  preceding_dialogue: {st['prev_dialogue'] or '(none)'}\n"
            f"  following_dialogue: {st['next_dialogue'] or '(none)'}\n"
            f"  on_screen_action: {st['moment_text']}"
        )
        # Authored narration intent (only meaningful in informational register).
        if register == "informational" and st.get("vo_notes"):
            block += f"\n  intended_narration (follow closely): {st['vo_notes']}"
        blocks.append(block)
    # Spoken VO language comes from the story's extracted `dialogue_language`
    # (same feature that drives the [对白] language) — NOT hardcoded, NOT re-inferred
    # here. Empty (legacy story.json) → omit the block so the system prompt falls
    # back to setting inference.
    spoken_lang = (getattr(story, "dialogue_language", "") or "").strip()
    spoken_block = (
        f"\n\n=== SPOKEN LANGUAGE (write EVERY narrator line in THIS language) ===\n{spoken_lang}"
        if spoken_lang else ""
    )
    prompt = f"""Story being narrated:

=== TITLE ===
{story.title}

=== LOGLINE ===
{story.logline}

=== SETTING ===
{story.setting}

=== STYLE ANCHOR (tone reference) ===
{story.style_anchor}{spoken_block}

=== SILENT STRETCHES (write a fitting narrator line or null for each) ===
{chr(10).join(blocks)}"""

    if register == "informational":
        prompt += ("\n\nWrite the narration now. Respect every stretch's max_chars. "
                   "Narrate EVERY beat — this is a how-to; follow the intended_narration when given.\n")
    else:
        prompt += "\n\nWrite the narration now. Respect every stretch's max_chars. Be selective — silence is allowed.\n"
    return prompt


# ─── ffmpeg helpers ─────────────────────────────────────────────────────


async def _ffprobe_duration(path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = await asyncio.to_thread(subprocess.run, cmd, check=True, capture_output=True)
    return float(result.stdout.decode().strip())


def _format_srt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:
        ms = 0
        s += 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


async def _atempo_fit(in_path: Path, out_path: Path, tempo: float) -> None:
    """Speed up a wav by ``tempo`` (atempo handles 0.5-2.0 in one stage)."""
    cmd = [
        "ffmpeg", "-y", "-i", str(in_path),
        "-filter:a", f"atempo={tempo:.4f}",
        str(out_path),
    ]
    result = await asyncio.to_thread(subprocess.run, cmd, check=False, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"atempo failed: {result.stderr.decode('utf-8', errors='replace')[:300]}"
        )


def _build_combined_srt(
    voiced_cues: list[NarrationCue],
    dialogue_segments: list[dict],
) -> str:
    """One SRT on the rendered timeline: narration cues (our exact TTS timing,
    burning each cue's ``subtitle_text``) + dialogue cues (the ASR segments —
    real-audio start/end + text), sorted. Both sources are ASR/TTS-true, so the
    burned subtitle tracks the actual audio and the two never overlap (VO sits in
    the silent gaps between the dialogue segments by construction)."""
    cues: list[tuple[float, float, str]] = []

    for cue in voiced_cues:
        cues.append((
            cue.global_start_s,
            cue.global_start_s + cue.audio_duration_sec,
            cue.subtitle_text or cue.text or "",
        ))

    for seg in dialogue_segments:
        cues.append((seg["start"], seg["end"], seg["text"]))

    cues.sort(key=lambda c: c[0])
    lines: list[str] = []
    for i, (start, end, text) in enumerate(cues, start=1):
        lines.append(str(i))
        lines.append(f"{_format_srt_time(start)} --> {_format_srt_time(end)}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


async def _mix_narration_over_video(
    main_video: Path, voiced_cues: list[NarrationCue], out_path: Path,
) -> None:
    """Place each VO clip at its global offset, duck the original audio under
    the narration (sidechaincompress), mux over the original video.

    The silent stretches never overlap, so the per-clip ``adelay`` tracks sum
    cleanly via ``amix`` (``normalize=0`` keeps levels); the summed narration is
    both the sidechain KEY (to duck the Seedance bed) and a mix input.

    The narration is padded to span the WHOLE original audio first: otherwise
    ``sidechaincompress`` + ``amix=duration=first`` clamp the output to where the
    narration ENDS, so when the last narrated stretch is mid-film (later stretches
    skipped) the original audio after it is dropped entirely — a silent tail. Past
    the last line the sidechain is silence, so the bed simply un-ducks to full.
    """
    n = len(voiced_cues)
    main_dur = await _ffprobe_duration(main_video)
    cmd = ["ffmpeg", "-y", "-i", str(main_video)]
    for c in voiced_cues:
        cmd += ["-i", c.audio_path]

    chains = ["[0:a]aresample=48000,aformat=channel_layouts=stereo[ma]"]
    nd_labels = []
    for i, c in enumerate(voiced_cues, start=1):
        delay_ms = int(round(c.global_start_s * 1000))
        chains.append(
            f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,"
            f"adelay={delay_ms}:all=1[nd{i}]"
        )
        nd_labels.append(f"[nd{i}]")
    if n > 1:
        chains.append("".join(nd_labels) + f"amix=inputs={n}:duration=longest:normalize=0[narr]")
    else:
        chains.append(f"{nd_labels[0]}anull[narr]")
    # Pad narration to >= the full original-audio length BEFORE it feeds the
    # sidechain. sidechaincompress's output length follows the SIDECHAIN (2nd
    # input): an un-padded key that ends mid-film truncates [ducked] — and thus
    # the whole mix — to the last line's end, dropping the original audio tail to
    # silence. Padding the key keeps the bed full-length (sidechain is silence
    # past the last line → no ducking there, bed plays at full volume).
    chains.append(f"[narr]apad=whole_dur={main_dur + 2.0:.3f},asplit=2[nk][nm]")
    # Duck the Seedance bed whenever narration is present; release slowly so the
    # bed swells back between lines rather than pumping.
    chains.append("[ma][nk]sidechaincompress=threshold=0.05:ratio=8:attack=20:release=350[ducked]")
    chains.append("[ducked][nm]amix=inputs=2:duration=first:normalize=0[aout]")
    filter_complex = ";".join(chains)

    cmd += [
        "-filter_complex", filter_complex,
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(out_path),
    ]
    result = await asyncio.to_thread(subprocess.run, cmd, check=False, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"narration mix failed: {result.stderr.decode('utf-8', errors='replace')[:500]}"
        )


# ─── main entrypoint ────────────────────────────────────────────────────


async def run(
    story: StoryOutput,
    *,
    main_video: str,
    shot_ids_in_order: list[str],
    output_dir: Path,
    shot_videos: Optional[dict[str, str]] = None,
    subtitle_lang: str = "zh",
    font_size: int = _SUBTITLE_FONT_SIZE,
    register: str = "dramatic",
    llm: Optional[LLMClient] = None,
) -> NarrationOutput:
    """Add narrator VO to silent stretches of ``main_video`` + burn combined SRT.

    ``shot_videos`` (shot_id → mp4 path) supplies ACTUAL rendered durations for
    the cumulative timeline; omit it to fall back to story.json ``duration_s``
    (less accurate placement).

    ``subtitle_lang``: 'zh' (default) burns Chinese; 'en' burns English subtitles
    for BOTH narration and dialogue (the LLM translates). The SPOKEN audio stays
    in the story's own language (dialogue_language / inferred from the setting) —
    subtitle language never changes the audio language.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)

    main_path = Path(main_video)

    # ── Step 1: ASR the rendered main → real spoken segments (the timing source) ──
    # Dialogue subtitles render in subtitle_lang (translated from the spoken language
    # only when they differ); empty subtitle_lang → keep the spoken language. Either
    # way these segments are where speech ACTUALLY lands (timing is language-agnostic).
    print(f"[narration] ASR {main_path.name} via Whisper (subtitles={subtitle_lang})...")
    dialogue_segments = await transcribe_segments(
        main_path, target_lang=(subtitle_lang or None), llm=llm,
        glossary=_story_glossary(story),
    )
    main_dur = await _ffprobe_duration(main_path)
    print(f"[narration]   {len(dialogue_segments)} spoken segments over {main_dur:.1f}s")

    # ── Step 2: shot spans from ACTUAL rendered durations (gap → shot context only) ──
    shot_spans: list[tuple[str, float, float]] = []
    acc = 0.0
    for sid in shot_ids_in_order:
        if shot_videos and sid in shot_videos:
            d = await _ffprobe_duration(Path(shot_videos[sid]))
        else:
            shot = _find_shot(story, sid)
            d = shot.duration_s if shot else 0.0
        shot_spans.append((sid, acc, acc + d))
        acc += d

    # ── Step 3: real silent gaps = complement of speech → narratable stretches ──
    gaps = _silent_gaps(dialogue_segments, main_dur, _MIN_STRETCH_S)
    stretches = _gaps_to_stretches(gaps, dialogue_segments, shot_spans, story)
    print(f"[narration] {len(stretches)} real silent gaps (>= {_MIN_STRETCH_S}s) "
          f"between {len(dialogue_segments)} spoken segments")
    if not stretches:
        raise RuntimeError("no silent gaps found in the rendered audio — nothing to narrate")

    # ── Step 4: LLM narration plan (+ per-line EN subtitle when subtitle_lang='en') ──
    print(f"[narration] planning narrator lines (selective) + voice (subtitles={subtitle_lang})...")
    raw = await llm.chat_json(
        system_prompt=_plan_system(subtitle_lang, register),
        user_prompt=_user_prompt(story, stretches, subtitle_lang, register),
    )
    voice = raw.get("voice", "")  # "" → GeminiTTSService derives from voice_instructions
    voice_instructions = raw["voice_instructions"]
    text_by_id = {
        item["stretch_id"]: item.get("text")
        for item in raw.get("lines", [])
        if isinstance(item, dict) and "stretch_id" in item
    }
    sub_by_id = {
        item["stretch_id"]: item.get("subtitle")
        for item in raw.get("lines", [])
        if isinstance(item, dict) and "stretch_id" in item
    } if subtitle_lang == "en" else {}

    cues: list[NarrationCue] = []
    for st in stretches:
        text = text_by_id.get(st["stretch_id"])
        if isinstance(text, str):
            text = text.strip() or None
        if not text:
            subtitle_text = ""
        elif subtitle_lang == "en":
            sub = sub_by_id.get(st["stretch_id"])
            subtitle_text = sub.strip() if isinstance(sub, str) and sub.strip() else text
        else:
            subtitle_text = text
        cues.append(NarrationCue(
            stretch_id=st["stretch_id"],
            shot_id=_shot_at(shot_spans, st["global_start_s"]),
            window_start_s=st["global_start_s"],
            window_end_s=st["global_end_s"],
            text=text,
            subtitle_text=subtitle_text,
            global_start_s=st["global_start_s"],
        ))
    voiced = [c for c in cues if c.text]
    print(f"[narration]   narrating {len(voiced)}/{len(cues)} gaps "
          f"(voice={voice}); skipped {len(cues) - len(voiced)} for sound design")
    if not voiced:
        raise RuntimeError("LLM chose to narrate 0 gaps — check the plan/prompt")

    # ── Step 5: TTS per line (concurrent) + atempo-fit to its gap ──
    print(f"[narration] TTS {len(voiced)} lines (Gemini TTS + instructions)...")
    tts = GeminiTTSService()  # Gemini TTS — natural Mandarin (see inference/generation/audio_generators/gemini_tts.py)
    seg_dir = output_dir / "lines"
    seg_dir.mkdir(exist_ok=True)

    async def _tts_one(cue: NarrationCue) -> None:
        wav = seg_dir / f"{cue.stretch_id.replace('#', '_')}.wav"
        result = await tts.generate_speech(
            text=cue.text, voice=voice, instructions=voice_instructions, response_format="wav",
        )
        wav.write_bytes(result.bytes)
        dur = await _ffprobe_duration(wav)
        window = cue.window_end_s - cue.window_start_s
        if dur > window + _OVERFLOW_TOL_S:
            tempo = min(_MAX_ATEMPO, dur / window)
            fitted = seg_dir / f"{cue.stretch_id.replace('#', '_')}_fit.wav"
            await _atempo_fit(wav, fitted, tempo)
            wav = fitted
            cue.atempo = round(tempo, 4)
            dur = await _ffprobe_duration(wav)
            print(f"[narration]   {cue.stretch_id}: {window:.1f}s window, "
                  f"sped x{tempo:.2f} → {dur:.1f}s")
        cue.audio_path = str(wav)
        cue.audio_duration_sec = dur

    await asyncio.gather(*[_tts_one(c) for c in voiced])

    # ── Step 6: combined SRT (narration TTS timing + ASR dialogue) ──
    print("[narration] building combined SRT (narration + ASR dialogue)...")
    srt_path = output_dir / "narration.srt"
    srt_path.write_text(
        _build_combined_srt(voiced, dialogue_segments),
        encoding="utf-8",
    )

    # ── Step 7: mix VO over the bed (ducked), then burn the SRT ──
    print("[narration] mixing VO over main audio (ducked) + burning subtitle...")
    narrated = output_dir / "main_narrated.mp4"
    await _mix_narration_over_video(Path(main_video), voiced, narrated)
    # The burned-in subtitle is the SubtitleAgent's product → the subbed film goes in
    # the run's subtitle/ dir (sibling of narration/), not under narration/.
    subtitle_dir = output_dir.parent / "subtitle"
    subtitle_dir.mkdir(parents=True, exist_ok=True)
    final = await burn_subtitle(
        narrated, srt_path,
        out_path=subtitle_dir / "main_narrated_subbed.mp4",
        style=_subtitle_style(font_size),
    )

    print(f"[narration] OK  · {final}")
    out = NarrationOutput(
        voice=voice,
        voice_instructions=voice_instructions,
        subtitle_lang=subtitle_lang,
        cues=cues,
        srt_path=str(srt_path),
        narrated_video_path=str(final),
    )
    (output_dir / "narration.json").write_text(out.model_dump_json(indent=2), encoding="utf-8")
    return out


# ─── script-driven narration (PSA / explainer, narration-only) ──────────────

# Pinned PSA narrator persona — warm female community-doctor, Mandarin.
# NOTE: this persona is currently LANGUAGE- and GENRE-pinned (Mandarin community
# doctor) and is applied to all of explainer/news/ad — wrong for a non-Chinese
# explainer or a news anchor. Making it story-language + genre aware is a known
# pending fix (audit Q7). voice="" → GeminiTTSService derives the voice from the
# instructions (an OpenAI name like "nova" is silently discarded by that backend).
_PSA_VOICE = ""
_PSA_VOICE_INSTRUCTIONS = (
    "A very gentle, tender, soft-spoken (温柔) female Mandarin narrator — like a "
    "trusted community doctor speaking warmly and patiently to families. Clear and "
    "unhurried, with soft maternal warmth; reassuring rather than clinical; a soft, "
    "caring tone with gentle falling intonation. A light note of concern at the "
    "opening risk, settling into gentle, matter-of-fact guidance through each step, "
    "ending warm and encouraging. Natural, approachable, soft Mandarin delivery — "
    "never cold, dramatic, rushed, or newsreel-stiff."
)


def _vo_lines_from_notes(notes: str) -> list[str]:
    """Extract the authored VO lines ('VO: ...' per line) from a shot's notes."""
    out: list[str] = []
    for ln in (notes or "").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln[:3].upper() == "VO:":
            ln = ln[3:].strip()
        if ln:
            out.append(ln)
    return out


async def _condense_vo(lines: list[str], budget_chars: int, llm) -> list[str]:
    """Tighten one shot's authored VO to ~``budget_chars`` total so it can be read
    at a GENTLE pace within the shot (PSA scripts tend to over-write for the time
    the picture allows). Keeps every essential instruction, cuts filler/repetition;
    may return fewer (1-3) lines. Falls back to the originals on any failure."""
    try:
        raw = await llm.chat_json(
            system_prompt=(
                "You tighten a video's narrator VO so it can be read UNHURRIED within its "
                "time window. Rewrite the given narration lines: KEEP every key point / "
                "instruction, cut repetition and filler, and keep the SAME language as the "
                f"input (do NOT translate). Total length at most ~{budget_chars} characters, "
                'in 1-3 short sentences. Return ONLY JSON: {"lines":["..."]}.'
            ),
            user_prompt=" / ".join(lines),
        )
        out = [x.strip() for x in raw.get("lines", []) if isinstance(x, str) and x.strip()]
        return out or lines
    except Exception as exc:  # network / refusal / malformed → keep originals
        print(f"[narration] VO condense failed ({type(exc).__name__}: {str(exc)[:100]}) — keeping original lines")
        return lines


async def _infer_voice_instructions(story: StoryOutput, llm: LLMClient) -> str:
    """Infer a narrator TTS voice-direction that fits THIS video's genre + tone +
    SPOKEN LANGUAGE, instead of the pinned Mandarin community-doctor persona. Same
    de-hardcode principle as style_anchor / dialogue_language: the persona is inferred
    from the brief, not fixed — so an English explainer gets an English narrator and a
    news bulletin gets a professional anchor, not a Mandarin community doctor. Falls
    back to the pinned default on any failure."""
    lang = (getattr(story, "dialogue_language", "") or "").strip()
    try:
        raw = await llm.chat_json(
            system_prompt=(
                "You write a TTS voice-direction for a video's NARRATOR. Output ONE JSON object "
                '{"voice_instructions": "..."}. The value is 40-100 words of free-form English '
                "directing the narrator's voice: it MUST state the narrator's GENDER (and age feel) "
                "in the first sentence (the TTS backend selects the voice from it), then timbre, pace, "
                "accent, and emotional register. CRITICAL: the narrator SPEAKS in the video's spoken "
                "language — name that language and a natural NATIVE accent for it. Match genre + tone: "
                "news → clear, measured, professional broadcast; explainer → calm, clear, friendly "
                "teacher; ad → the brand mood (energetic / warm / premium-restrained). Do NOT name an "
                "OpenAI voice; describe the persona, not a preset."
            ),
            user_prompt=(
                f"SPOKEN LANGUAGE: {lang or '(infer from SETTING)'}\n\n"
                f"SETTING: {story.setting}\n\n"
                f"STYLE / TONE (style_anchor): {getattr(story, 'style_anchor', '')}\n\n"
                f"TITLE: {story.title}\nLOGLINE: {story.logline}\n\n"
                "Write the narrator voice_instructions now."
            ),
        )
        vi = (raw.get("voice_instructions") or "").strip()
        return vi or _PSA_VOICE_INSTRUCTIONS
    except Exception as exc:  # network / refusal / malformed → pinned fallback
        print(f"[narration] voice-instruction inference failed ({type(exc).__name__}: {str(exc)[:80]}) — using default persona")
        return _PSA_VOICE_INSTRUCTIONS


async def run_scripted(
    story: StoryOutput,
    *,
    main_video: str,
    shot_ids_in_order: list[str],
    output_dir: Path,
    shot_videos: Optional[dict[str, str]] = None,
    subtitle_lang: str = "zh",
    font_size: int = _SUBTITLE_FONT_SIZE,
    voice: str = _PSA_VOICE,
    voice_instructions: Optional[str] = None,
    llm: Optional[LLMClient] = None,
) -> NarrationOutput:
    """Script-driven narration for narration-ONLY PSA / explainer videos.

    Unlike ``run()`` (ASR the rendered speech → fill the silent gaps → LLM writes
    connective VO), this lays the AUTHORED per-shot VO (``shot.notes`` ``VO:``
    lines) across the timeline: EVERY line is voiced (nothing dropped), the
    burned subtitle is the authored text verbatim (no ASR → no gibberish), and
    the Seedance foley/ambient bed is kept (ducked) under the VO. Lines play
    sequentially, anchored to each shot's start. Use when the video has NO
    character dialogue. Subtitle burn-in is delegated to the SubtitleAgent
    (``burn_subtitle``), same as ``run()``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    llm = llm or LLMClient(model=DEFAULT_LLM_MODEL)
    # De-hardcoded narrator persona: infer it from the story (genre + tone + spoken
    # language) unless the caller pinned one explicitly — so a non-Chinese explainer
    # / a news anchor doesn't inherit the Mandarin community-doctor persona.
    if voice_instructions is None:
        voice_instructions = await _infer_voice_instructions(story, llm)
    main_path = Path(main_video)
    main_dur = await _ffprobe_duration(main_path)

    # Shot spans from ACTUAL rendered durations.
    shot_spans: list[tuple[str, float, float]] = []
    acc = 0.0
    for sid in shot_ids_in_order:
        if shot_videos and sid in shot_videos:
            d = await _ffprobe_duration(Path(shot_videos[sid]))
        else:
            shot = _find_shot(story, sid)
            d = shot.duration_s if shot else 0.0
        shot_spans.append((sid, acc, acc + d))
        acc += d

    # One cue per authored VO line, grouped by shot. When an ``llm`` is given,
    # first condense each shot's VO to its window's GENTLE-pace char budget so the
    # narration fits the shot at a 温柔 pace (no heavy atempo) instead of overrunning
    # the video (a 90s clip otherwise grew to ~100-147s of speech).
    cues: list[NarrationCue] = []
    for sid, s0, s1 in shot_spans:
        shot = _find_shot(story, sid)
        lines = _vo_lines_from_notes(shot.notes if shot else "")
        if llm is not None and lines:
            budget = int((s1 - s0) * _CHARS_PER_SEC * 0.9)  # chars a gentle read fits
            if sum(len(x) for x in lines) > budget:
                lines = await _condense_vo(lines, budget, llm)
        for i, line in enumerate(lines):
            cues.append(NarrationCue(
                stretch_id=f"{sid}_vo{i}", shot_id=sid,
                window_start_s=s0, window_end_s=s1,  # placeholder; set after TTS
                text=line, subtitle_text=line, global_start_s=s0,
            ))
    if not cues:
        raise RuntimeError("no VO lines in any shot.notes — nothing to narrate")
    print(f"[narration] scripted: {len(cues)} VO lines across {len(shot_spans)} shots (voice={voice})")

    # TTS each line at natural pace (sequential placement, so no per-line atempo).
    tts = GeminiTTSService()  # Gemini TTS — natural Mandarin (see inference/generation/audio_generators/gemini_tts.py)
    seg_dir = output_dir / "lines"
    seg_dir.mkdir(exist_ok=True)

    async def _tts_one(cue: NarrationCue) -> None:
        wav = seg_dir / f"{cue.stretch_id}.wav"
        result = await tts.generate_speech(
            text=cue.text, voice=voice, instructions=voice_instructions, response_format="wav",
        )
        wav.write_bytes(result.bytes)
        cue.audio_path = str(wav)
        cue.audio_duration_sec = await _ffprobe_duration(wav)

    await asyncio.gather(*[_tts_one(c) for c in cues])

    # Sequential placement, anchored to each shot's start: line i starts when the
    # previous line ends (small gap), but never before its shot begins. Lines may
    # spill slightly past a shot's visual cut — narration is continuous.
    _GAP = 0.25
    prev_end = 0.0
    for sid, s0, s1 in shot_spans:
        shot_cues = [c for c in cues if c.shot_id == sid]
        if not shot_cues:
            continue
        # Fit this shot's VO into ITS OWN window [s0, s1] so shot N's narration
        # plays DURING shot N (content stays aligned to the picture) and the VO
        # never drifts across shots into a 140s overrun. Compress (atempo, capped
        # at _MAX_ATEMPO) only when the lines genuinely overflow the window.
        window = max(0.1, s1 - s0)
        raw = sum((c.audio_duration_sec or 0.0) for c in shot_cues) + _GAP * (len(shot_cues) - 1)
        tempo = min(_MAX_ATEMPO, max(_MIN_ATEMPO, raw / window))
        t = max(s0, prev_end)  # anchor to the shot's start; never overlap a prior spill
        for c in shot_cues:
            if tempo > 1.0:
                fitted = seg_dir / f"{c.stretch_id}_fit.wav"
                await _atempo_fit(Path(c.audio_path), fitted, tempo)
                c.audio_path = str(fitted)
                c.atempo = round(tempo, 4)
                c.audio_duration_sec = await _ffprobe_duration(fitted)
            c.window_start_s = round(t, 3)
            c.global_start_s = round(t, 3)
            c.window_end_s = round(t + (c.audio_duration_sec or 0.0), 3)
            t = c.window_end_s + _GAP
        prev_end = t
    if prev_end > main_dur + 0.5:
        print(f"[narration] note: VO runs to {prev_end:.1f}s vs video {main_dur:.1f}s "
              f"(a shot's lines exceed even {_MAX_ATEMPO}x compression — trim its VO notes)")

    # Narration-only SRT (no dialogue), mix over the foley bed (ducked), burn via
    # SubtitleAgent.burn_subtitle (subtitle style owns position/font).
    srt_path = output_dir / "narration.srt"
    srt_path.write_text(_build_combined_srt(cues, []), encoding="utf-8")
    narrated = output_dir / "main_narrated.mp4"
    await _mix_narration_over_video(main_path, cues, narrated)
    subtitle_dir = output_dir.parent / "subtitle"   # SubtitleAgent's product → subtitle/ dir
    subtitle_dir.mkdir(parents=True, exist_ok=True)
    final = await burn_subtitle(
        narrated, srt_path,
        out_path=subtitle_dir / "main_narrated_subbed.mp4",
        style=_subtitle_style(font_size),
    )
    print(f"[narration] scripted OK · {final}")
    out = NarrationOutput(
        voice=voice, voice_instructions=voice_instructions, subtitle_lang=subtitle_lang,
        cues=cues, srt_path=str(srt_path), narrated_video_path=str(final),
    )
    (output_dir / "narration.json").write_text(out.model_dump_json(indent=2), encoding="utf-8")
    return out
