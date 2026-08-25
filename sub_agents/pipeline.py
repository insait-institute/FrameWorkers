"""End-to-end driver: StoryAgent → KeyframeAgent → ShotPromptAgent → (video model).

Standalone — does NOT touch Director / Assistant / Workspace. The specific
video backend is owned by ``_call_video()`` in this file; sub_agents themselves
are backend-agnostic.

Run from project root (after `source ~/.bashrc && conda activate frameworkers`):

    python -m sub_agents.pipeline \\
        --user-goal "A failed kamen-rider candidate makes a final transformation
                     attempt at dawn on a wasteland; the suit rejects him violently." \\
        --reference-image /path/to/protagonist.png \\
        --output-dir _trace/sub_agents_run_001

Outputs land in <output-dir>:
  story.json                    — StoryOutput
  keyframes/anchors/*.png       — per-variant identity anchors
  keyframes/shots/*.png         — per-shot storyboard + blocking
  keyframes.json                — KeyframeOutput
  video_prompts/<shot_id>.txt   — assembled video-gen prompt per shot
  image_prompts/{anchors,shots}/*.txt — every gpt-image-2 prompt (anchor / storyboard / repair)
  (videos/*.mp4 — only if --render-video and backend wired)
"""
from __future__ import annotations

import argparse
import asyncio
import os
import shutil
from pathlib import Path
from typing import Optional

from inference.clients import LLMClient

from . import DEFAULT_LLM_MODEL
from .keyframe import agent as keyframe_agent
from .narration import agent as narration_agent
from .shot_prompt import agent as shot_prompt_agent
from .shot_prompt.schema import ShotPromptOutput
from .story import agent as story_agent
from .subtitle import agent as subtitle_agent
from .travelogue import agent as travelogue_agent
from .explainer import agent as explainer_agent
from .adaptation import agent as adaptation_agent
from .news_broadcast import agent as news_broadcast_agent
from .advertisement import agent as advertisement_agent
from .storybook import agent as storybook_agent
from .illustration import agent as illustration_agent
from .voiceover import agent as voiceover_agent
from ._picture_book import compose_picture_book
from .upscale import agent as upscale_agent
from .video_evaluator import engine as video_eval


async def run(
    user_goal: str,
    *,
    reference_images: Optional[list[str]] = None,
    output_dir: Path,
    stop_after: Optional[str] = None,  # "story" | "keyframe" | "shot_prompt" | None
    render_video: bool = False,
    narration: bool = False,
    narration_subtitle_lang: str = "en",
    mode: str = "story",  # story|travelogue|explainer|adaptation|news_broadcast|advertisement|storybook(有声绘本,非Seedance)
) -> Optional[list[ShotPromptOutput]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    # Persist the raw user goal alongside outputs so reruns / audits can see
    # what brief produced this run (story.json doesn't capture the original goal).
    (output_dir / "user_goal.txt").write_text(user_goal, encoding="utf-8")
    llm = LLMClient(model=DEFAULT_LLM_MODEL)

    # explainer / news / ad are NARRATION-DRIVEN: every panel.dialogue is null, so
    # Seedance generates no speech, and their words live ONLY in the shot.notes VO.
    # Without narration the render would be a silent, word-less film (foley only) —
    # so narration is REQUIRED, not optional, for these modes. Force it on when
    # rendering rather than silently producing a contentless video.
    if mode in ("explainer", "news_broadcast", "advertisement") and render_video and not narration:
        print(f"[pipeline] mode={mode} is narration-driven (words live only in the VO) → forcing narration ON.")
        narration = True

    # Storybook (有声绘本 / 故事读物) is a SEPARATE assembly path: still
    # illustrations switched on the narration timeline, NOT Seedance video. It
    # delegates entirely to the storybook agent and skips keyframe / shot_prompt
    # / Seedance. render_video gates the paid render (else plan-only).
    if mode == "storybook":
        # Decoupled storybook chain — mirrors agents/'s
        # Narration→Illustration∥Narrator→Compositor (the eventual Director
        # integration target): PLAN (storybook) → render ILLUSTRATIONS ∥ VOICEOVER
        # audio (independent, concurrent over the same plan) → compose the
        # picture-book (compose_picture_book = the slideshow compositor recipe).
        # render_video gates the paid render (illustrations + TTS); else plan-only.
        plan = await storybook_agent.run(
            user_goal,
            output_dir=output_dir,
            reference_images=reference_images,
            llm=llm,
        )
        print(f"[storybook] plan · {len(plan.pages)} pages / voice={plan.voice or '(derived)'}")
        if not render_video:
            print("[storybook] plan-only (no --render-video) — skipping illustration / voiceover / compose")
            return None
        img_paths, (full_audio, srt_path) = await asyncio.gather(
            illustration_agent.run(
                plan, output_dir=output_dir, reference_images=reference_images,
            ),
            voiceover_agent.run(plan, output_dir=output_dir),
        )
        video_path = output_dir / "storybook.mp4"
        await compose_picture_book(plan.pages, full_audio, srt_path, video_path)
        plan.narrator_srt_path = str(srt_path)
        plan.storybook_video_path = str(video_path)
        (output_dir / "storybook.json").write_text(
            plan.model_dump_json(indent=2), encoding="utf-8",
        )
        print(f"[storybook] done · {len(img_paths)} pages · {video_path}")
        return None

    # 1. Story / Tour — load existing if present (preserves audit-enriched
    # descriptions across reruns), otherwise generate fresh via the agent
    # matching the requested mode.
    story_path = output_dir / "story.json"
    if story_path.exists():
        print(f"[story] reusing existing {story_path} (skip {mode} agent; preserves audit enrichments)")
        from .story.schema import StoryOutput
        story_out = StoryOutput.model_validate_json(story_path.read_text(encoding="utf-8"))
    else:
        if mode == "travelogue":
            print("[travelogue] generating observational vignette plan...")
            story_out = await travelogue_agent.run(
                user_goal, reference_images=reference_images, llm=llm,
            )
        elif mode == "explainer":
            print("[explainer] generating grounded explainer plan...")
            story_out = await explainer_agent.run(
                user_goal, reference_images=reference_images, llm=llm,
            )
        elif mode == "adaptation":
            print("[adaptation] generating faithful source-text adaptation plan...")
            story_out = await adaptation_agent.run(
                user_goal, reference_images=reference_images, llm=llm,
            )
        elif mode == "news_broadcast":
            print("[news_broadcast] generating grounded news-broadcast plan...")
            story_out = await news_broadcast_agent.run(
                user_goal, reference_images=reference_images, llm=llm,
            )
        elif mode == "advertisement":
            print("[advertisement] generating advertisement / promo plan...")
            story_out = await advertisement_agent.run(
                user_goal, reference_images=reference_images, llm=llm,
            )
        elif mode == "story":
            print("[story] generating narrative plan...")
            story_out = await story_agent.run(
                user_goal, reference_images=reference_images, llm=llm,
            )
        else:
            raise ValueError(f"unknown mode={mode!r} (expected 'story', 'travelogue', 'explainer', 'adaptation', 'news_broadcast' or 'advertisement')")
        story_path.write_text(
            story_out.model_dump_json(indent=2), encoding="utf-8",
        )
    print(
        f"[story] OK  · {len(story_out.shots)} shots · "
        f"{len(story_out.characters)} characters · {len(story_out.locations)} locations"
    )
    if stop_after == "story":
        print(f"[pipeline] stopped after story (--stop-after story)")
        return None

    # 2. Keyframes — RESUME a completed render if present (same principle as the
    # story.json reuse above): a finished keyframes.json whose storyboard sheets
    # are all on disk is reused as-is, so re-entering a run to render video does
    # NOT re-pay for (and re-sample, possibly regressing) the approved storyboards.
    # Re-render only when the cache is absent or incomplete.
    from .keyframe.schema import KeyframeOutput
    keyframes_json = output_dir / "keyframes.json"
    keyframes = None
    if keyframes_json.exists():
        try:
            _kf = KeyframeOutput.model_validate_json(keyframes_json.read_text(encoding="utf-8"))
            if _kf.shot_visuals and all(
                Path(v.storyboard_image_path).is_file() for v in _kf.shot_visuals.values()
            ):
                keyframes = _kf
                print(f"[keyframe] reusing existing keyframes.json ({len(_kf.shot_visuals)} shots) — skip re-render")
        except Exception as exc:
            print(f"[keyframe] existing keyframes.json unusable ({type(exc).__name__}: {exc}); re-rendering")
    if keyframes is None:
        print("[keyframe] rendering anchors + per-shot storyboards...")
        keyframes = await keyframe_agent.run(
            story_out, output_dir=output_dir / "keyframes",
            reference_images=reference_images, llm=llm,
        )
        keyframes_json.write_text(
            keyframes.model_dump_json(indent=2), encoding="utf-8",
        )
    print(
        f"[keyframe] OK  · {len(keyframes.character_anchors)} char + "
        f"{len(keyframes.location_anchors)} loc anchors · "
        f"{len(keyframes.shot_visuals)} shot visual packs"
    )
    if stop_after == "keyframe":
        print(f"[pipeline] stopped after keyframe (--stop-after keyframe)")
        return None

    # 3. Shot prompts (parallel across shots). Skip any shot whose keyframe
    # storyboard failed (e.g. gpt-image-2 safety filter) — it has no visual_pack,
    # so one bad shot must not sink the whole batch via KeyError.
    shots_ready = [s for s in story_out.shots if s.shot_id in keyframes.shot_visuals]
    dropped = [s.shot_id for s in story_out.shots if s.shot_id not in keyframes.shot_visuals]
    if dropped:
        print(f"[shot_prompt] WARNING: skipping {dropped} — no keyframe visual pack (storyboard gen failed)")
    # news_broadcast/advertisement show an on-camera presenter whose voice is the
    # downstream VO (dialogue is null) — let shot_prompt allow natural lip motion
    # while suppressing audible speech, instead of forcing a frozen closed mouth
    # under the dubbed VO.
    _presenter_dubbed = mode in ("news_broadcast", "advertisement")
    print(f"[shot_prompt] composing video-gen prompts for {len(shots_ready)} shots...")
    prompts = await asyncio.gather(*[
        shot_prompt_agent.run(shot, story_out, keyframes, presenter_dubbed=_presenter_dubbed, llm=llm)
        for shot in shots_ready
    ])
    prompts_dir = output_dir / "video_prompts"
    prompts_dir.mkdir(exist_ok=True)
    for p in prompts:
        (prompts_dir / f"{p.shot_id}.txt").write_text(p.text_prompt, encoding="utf-8")
    print(f"[shot_prompt] OK  · {len(prompts)} prompts written to {prompts_dir}")
    if stop_after == "shot_prompt":
        print(f"[pipeline] stopped after shot_prompt (--stop-after shot_prompt)")
        return prompts

    # 4. Optional video render + assembly:
    #
    #   shots → Seedance → sh_001..N.mp4          (parallel)
    #   main.mp4        = concat(shots)            [copy; shots share one format]
    #   [opt] main_hd   = upscale(main) → HD       [FW_UPSCALE=1; SeedVR2 self-host;
    #                     runs BEFORE subtitle so captions burn HD-native; main_path
    #                     rebinds to the HD file for everything downstream]
    #   main_subbed.mp4 = the subtitled main — TWO mutually exclusive paths:
    #     • narration OFF (default): transcribe_video(main) → burn — Whisper ASR
    #       of the RENDERED audio, so the caption tracks where Seedance ACTUALLY
    #       speaks (story.json panel.time_range is the PLANNED beat layout, NOT
    #       followed by the lip-sync, so it would desync ~1-2s). Subtitle is in
    #       the spoken (story) language.
    #     • narration ON (--narration): NarrationAgent adds narrator VO over the
    #       ASR-derived silent gaps (ducking the Seedance bed) AND burns its OWN
    #       COMBINED narration+dialogue SRT (dialogue cues also from ASR) — so it
    #       STANDS IN FOR the default subtitle path (don't run both, else double
    #       dialogue subs). Subtitle language = narration_subtitle_lang ('en'
    #       default; spoken audio stays the story's language). Costs Whisper +
    #       1 LLM + N TTS calls.
    #   final.mp4       = main_subbed  (the subtitled main IS the final film)
    if narration and not render_video:
        print("[narration] note: --narration needs --render-video (no rendered main.mp4 to narrate) — skipping narration.")
    if render_video:
        print(f"[video] generating videos...")
        videos_dir = output_dir / "videos"
        videos_dir.mkdir(exist_ok=True)
        await asyncio.gather(*[_call_video(p, videos_dir) for p in prompts])
        print(f"[video] OK  · videos in {videos_dir}")

        # Per-shot review + repair BEFORE concat (so repaired clips keep their
        # duration and downstream audio/subtitle stay in sync). Best-effort: a
        # review failure for one shot never blocks assembly. Gated by FW_VIDEO_REVIEW.
        if _VIDEO_REVIEW_ENABLED:
            print("[video-review] reviewing + repairing shots (N=1, FW_VIDEO_REVIEW=1)...")
            _shots_by_id = {s.shot_id: s for s in story_out.shots}
            _rr = await asyncio.gather(*[
                _review_and_repair_shot(p, _shots_by_id[p.shot_id], story_out, videos_dir)
                for p in prompts if p.shot_id in _shots_by_id
            ], return_exceptions=True)
            for p, r in zip([p for p in prompts if p.shot_id in _shots_by_id], _rr):
                if isinstance(r, Exception):
                    print(f"[video-review] {p.shot_id} review errored (kept original): {r}")

        try:
            shot_ids = [p.shot_id for p in prompts]
            shot_paths = [str(videos_dir / f"{sid}.mp4") for sid in shot_ids]
            main_path = videos_dir / "main.mp4"
            _concat_copy(shot_paths, main_path)

            # Optional super-res: upscale the 480p concat → HD BEFORE
            # narration/subtitle so captions burn natively at HD (never
            # upscaled-blurry). main_path rebinds to the HD file; the downstream
            # narration/subtitle steps then operate on HD. The per-shot mp4s
            # handed to narration stay 480p — narration only ffprobes them for
            # durations, it never re-encodes them.
            if _UPSCALE_ENABLED:
                print(f"[upscale] super-resolving main.mp4 → {_UPSCALE_TARGET}...")
                main_path = await upscale_agent.run(
                    main_path,
                    out_path=videos_dir / "main_hd.mp4",
                    target_resolution=_UPSCALE_TARGET,
                )

            # Subtitle language comes from the STORY (inferred from the user goal,
            # e.g. '中文字幕' → 'zh') when present; the CLI flag is only the fallback
            # default. This de-hardcodes subtitle language the same way dialogue_language
            # de-hardcodes spoken language — the goal's stated intent must propagate, not
            # be silently overridden by a code default.
            effective_subtitle_lang = (
                (getattr(story_out, "subtitle_language", "") or "").strip()
                or narration_subtitle_lang
            )

            if narration:
                # NarrationAgent owns the subtitle burn; it replaces the default
                # ASR-subtitle path above. TWO narration modes — genres differ in
                # whether characters actually speak, so the VO must be TIMED
                # differently:
                #   • narration-driven (explainer / news / ad): NO character
                #     dialogue — the authored per-shot VO (shot.notes 'VO:' lines,
                #     written by the explainer/news/ad agent) IS the whole voice.
                #     run_scripted lays it DETERMINISTICALLY per shot (anchored to
                #     each shot's start) → narration tracks the picture, subtitle is
                #     verbatim (no ASR gibberish), foley kept (ducked). run()'s
                #     ASR-gap fill mis-times it here: Seedance's stray sounds get
                #     ASR'd as "speech", collapsing the silent gaps the VO needs.
                #   • drama (story / adapt, e.g. 京剧 / Sherlock): characters
                #     actually speak (Seedance native dialogue); narration only
                #     fills the SILENT gaps between speech → run() (ASR-driven) is
                #     the correct, picture-aware choice.
                _narr_kwargs = dict(
                    main_video=str(main_path),
                    shot_ids_in_order=shot_ids,
                    output_dir=output_dir / "narration",
                    shot_videos={sid: str(videos_dir / f"{sid}.mp4") for sid in shot_ids},
                    subtitle_lang=effective_subtitle_lang,
                    llm=llm,
                )
                if mode in ("explainer", "news_broadcast", "advertisement"):
                    print(f"[narration] scripted per-shot VO (mode={mode}, lang={effective_subtitle_lang})...")
                    narr_out = await narration_agent.run_scripted(story_out, **_narr_kwargs)
                else:
                    print(f"[narration] ASR-gap VO over silent stretches (mode={mode}, lang={effective_subtitle_lang})...")
                    narr_out = await narration_agent.run(story_out, register="dramatic", **_narr_kwargs)
                main_subbed = Path(narr_out.narrated_video_path)
            else:
                # ASR the rendered main (real-audio timing) instead of the
                # planned story.json beat times — Seedance lip-sync ignores them.
                # Subtitle language: when the story/brief STATED a subtitle_language,
                # render the captions in it (translated from the spoken language only
                # if they differ — e.g. 中文配音 + subtitle_language='en' → English
                # subs); when it is unset, keep the spoken language (Whisper
                # auto-detect, no translation). The CLI --narration-subtitle-lang
                # default is a NARRATION setting and deliberately does NOT force a
                # language onto this ASR path.
                # SubtitleAgent's products (srt + subbed film) go in the run's
                # subtitle/ dir, not videos/ — subtitle is its own sub-agent.
                explicit_subtitle_lang = (
                    getattr(story_out, "subtitle_language", "") or ""
                ).strip() or None
                subtitle_dir = output_dir / "subtitle"
                subtitle_dir.mkdir(exist_ok=True)
                main_srt = await subtitle_agent.transcribe_video(
                    main_path, srt_path=subtitle_dir / "main.srt",
                    target_lang=explicit_subtitle_lang, llm=llm,
                )
                main_subbed = await subtitle_agent.burn_subtitle(
                    main_path, main_srt, out_path=subtitle_dir / "main_subbed.mp4",
                )

            final_path = videos_dir / "final.mp4"
            if narration:
                import shutil
                shutil.copy(str(main_subbed), str(final_path))  # keep narration/ artifact intact
            else:
                os.replace(str(main_subbed), str(final_path))  # subbed main IS final
            print(f"[video] OK  · final → {final_path}")
        except Exception as exc:
            print(f"[assemble] FAILED (kept individual shot mp4s): {exc}")

    return prompts


def _concat_copy(inputs: list[str], out_path: Path) -> None:
    """Concat same-format mp4s (e.g. the N Seedance shots, all 720p 16:9) via
    the ffmpeg concat demuxer in copy mode — fast, lossless. Falls back to a
    plain concat-filter re-encode if copy mode rejects the streams. Writes a
    sibling ``<stem>_concat.txt`` list for parity / debugging.
    """
    import subprocess

    concat_list = out_path.with_name(f"{out_path.stem}_concat.txt")
    concat_list.write_text(
        "\n".join(f"file '{Path(p).resolve()}'" for p in inputs) + "\n",
        encoding="utf-8",
    )
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-c", "copy",
        str(out_path),
    ]
    result = subprocess.run(cmd, check=False, capture_output=True)
    if result.returncode != 0:
        print(f"[concat] {out_path.name} copy mode failed; re-encoding with concat filter...")
        n = len(inputs)
        filter_complex = "".join(f"[{i}:v][{i}:a]" for i in range(n)) + \
            f"concat=n={n}:v=1:a=1[v][a]"
        cmd = ["ffmpeg", "-y"]
        for p in inputs:
            cmd.extend(["-i", str(p)])
        cmd.extend(["-filter_complex", filter_complex, "-map", "[v]", "-map", "[a]", str(out_path)])
        result = subprocess.run(cmd, check=False, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"concat re-encode failed for {out_path.name}: "
                f"{result.stderr.decode('utf-8', errors='replace')[:500]}"
            )
    print(f"[concat] OK  · {out_path}")


_VEO_MODEL = "veo-3.1-generate-preview"  # standard ($0.40/s); fast: -fast- ($0.15/s); lite has no refs/extend.
_VIDEO_BACKEND = os.environ.get("FW_SUB_AGENTS_VIDEO_BACKEND", "volcano")
# Backends: "volcano" (DEFAULT — Seedance 2.0 via ByteDance's OFFICIAL Volcano ARK API,
#                      direct ARK billing; official @图片N ref syntax),
#           "happyhorse" ($0.14/s 720p; weaker beat-following, skips transitional beats),
#           "veo" (8s + 7s extend; Gemini-channel).

# Seedance (volcano) render resolution. 480p default = cheapest Seedance 2.0 gen
# (~44% of 720p token cost); pair with a super-res pass for HD finals, or bump to
# 720p / 1080p / 2K here for direct-HD renders. (happyhorse/veo keep their own res.)
_VIDEO_RESOLUTION = os.environ.get("FW_SUB_AGENTS_VIDEO_RES", "480p")

# Optional super-resolution stage (cheap 480p generate → HD upscale). OFF by
# default — no upscale server is assumed; the pipeline runs 480p straight through.
# Turn on with FW_UPSCALE=1 once a SeedVR2 server is up (SEEDVR_ENDPOINT_URL). The
# upscale runs on the concatenated main.mp4 BEFORE subtitle/narration burn-in so
# captions are HD-native. Target res via FW_UPSCALE_TARGET (default 1080p). See
# sub_agents/upscale/agent.py.
_UPSCALE_ENABLED = (os.environ.get("FW_UPSCALE", "0") or "").strip().lower() in {"1", "true", "yes", "on"}
_UPSCALE_TARGET = os.environ.get("FW_UPSCALE_TARGET", "1080p")

# Optional per-shot video review + repair (the video-stage mirror of the keyframe
# audit). OFF by default. Turn on with FW_VIDEO_REVIEW=1: after each shot renders,
# evaluate it against video_evaluator.VIDEO_RULES; on a blocking, video-introduced
# defect, patch the prompt and regenerate that ONE shot (N=1), keeping the better
# of the two. Runs BEFORE concat/narration so a repaired clip keeps the same
# duration and downstream audio/subtitle stay in sync. Upstream (storyboard)
# defects are reported, not repaired. See sub_agents/video_evaluator/.
_VIDEO_REVIEW_ENABLED = (os.environ.get("FW_VIDEO_REVIEW", "0") or "").strip().lower() in {"1", "true", "yes", "on"}
# Frame-sampling density for the review: frames per second of clip (default 1 fps —
# a 15s shot → ~15 frames). Capped inside sample_frames so long clips stay bounded.
_VIDEO_REVIEW_FPS = float(os.environ.get("FW_VIDEO_REVIEW_FPS", "1.0") or "1.0")
# Per-frame width (px) fed to the VLM. 512 keeps the payload small; bump to 768
# for subtle artifacts (extra limbs in cluttered regions) at higher token cost.
_VIDEO_REVIEW_WIDTH = int(os.environ.get("FW_VIDEO_REVIEW_WIDTH", "512") or "512")


async def _call_video(prompt: ShotPromptOutput, out_dir: Path) -> str:
    """Dispatch to the configured video backend. ONLY this function (+ its
    backend-specific helpers) knows the backend. Switch via env var
    ``FW_SUB_AGENTS_VIDEO_BACKEND=volcano|happyhorse|veo`` (default ``volcano``).
    """
    if _VIDEO_BACKEND == "veo":
        return await _call_video_veo(prompt, out_dir)
    elif _VIDEO_BACKEND == "happyhorse":
        return await _call_video_happyhorse(prompt, out_dir)
    elif _VIDEO_BACKEND == "volcano":
        return await _call_video_volcano(prompt, out_dir)
    raise RuntimeError(f"Unknown FW_SUB_AGENTS_VIDEO_BACKEND={_VIDEO_BACKEND!r}")


async def _review_and_repair_shot(prompt: ShotPromptOutput, shot, story, videos_dir: Path) -> None:
    """Review ONE rendered shot clip; on a blocking video-introduced defect, patch
    the prompt and regenerate that shot ONCE (N=1), keeping the better of the two.
    Regen reuses ``_call_video`` (same render fn → same duration → concat/narration
    stay in sync) and overwrites ``{shot_id}.mp4`` in place. Upstream (storyboard)
    defects come back as warnings and are reported, not repaired."""
    sid = prompt.shot_id
    clip = videos_dir / f"{sid}.mp4"
    if not clip.exists():
        return
    storyboard = prompt.video_image_refs[0] if prompt.video_image_refs else None

    res = await video_eval.evaluate_shot_video(
        shot, story, clip, storyboard, prompt.text_prompt, fps=_VIDEO_REVIEW_FPS, width=_VIDEO_REVIEW_WIDTH,
    )
    warns = [v for v in res.violations if v.severity == "warning"]
    if warns:
        print(f"  [vid-eval] {sid} warnings (not repaired): {[v.rule_id for v in warns]}")
    if res.passed:
        print(f"  [vid-eval] {sid} clean")
        return

    print(f"  [vid-eval] {sid} blocking {[v.rule_id for v in res.blocking]} → regen (N=1)")
    patched = video_eval.patch_prompt(prompt, res.blocking)
    backup = videos_dir / f"{sid}.orig.mp4"
    shutil.copy2(clip, backup)               # keep the original to revert to if regen is worse
    await _call_video(patched, videos_dir)   # overwrites {sid}.mp4

    res2 = await video_eval.evaluate_shot_video(
        shot, story, clip, storyboard, patched.text_prompt, fps=_VIDEO_REVIEW_FPS, width=_VIDEO_REVIEW_WIDTH,
    )
    if len(res2.blocking) < len(res.blocking):
        print(f"  [vid-eval] {sid} regen improved ({len(res.blocking)}→{len(res2.blocking)} blocking); kept")
    else:
        shutil.copy2(backup, clip)           # regen no better → revert to the original render
        print(f"  [vid-eval] {sid} regen not better ({len(res2.blocking)} blocking); reverted to original")


async def _call_video_veo(prompt: ShotPromptOutput, out_dir: Path) -> str:
    """Google Veo 3.1 via google.genai SDK (same Gemini channel as LLM).
    8s initial w/ ref images + 7s extend = 15s. Cost: ~$6/shot standard w/ audio.
    Limitation: Veo's reference_images is for subject identity preservation,
    NOT temporal panel-sequence binding. Storyboard sheet gets treated as
    overall identity ref, not as a per-panel time map.
    """
    import time as _time
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Veo via Gemini needs GEMINI_API_KEY in .env")
    base_url = os.environ.get("GEMINI_BASE_URL")

    out_path = out_dir / f"{prompt.shot_id}.mp4"

    def _load_ref(path: str) -> "types.Image":
        # google.genai expects types.Image(image_bytes=..., mime_type=...) — passing
        # a raw PIL.Image throws 400 INVALID_ARGUMENT on missing bytesBase64Encoded.
        suffix = Path(path).suffix.lower()
        mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(
            suffix.lstrip("."), "image/png"
        )
        return types.Image(image_bytes=Path(path).read_bytes(), mime_type=mime)

    def _sync_generate_extend_download() -> None:
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["http_options"] = types.HttpOptions(base_url=base_url)
        client = genai.Client(**client_kwargs)

        # Veo 3.1 r2v cap = 3 refs, but video_image_refs now holds only the
        # storyboard sheet (char anchors were dropped — they trip the ARK
        # real-person filter; see _call_video_volcano + shot_prompt/agent.py).
        # The [:3] slice is thus a harmless cap over a single-element list.
        refs = [
            types.VideoGenerationReferenceImage(
                image=_load_ref(p),
                reference_type="asset",
            )
            for p in prompt.video_image_refs[:3]
        ]

        # --- Step 1: initial 8s with reference_images ---
        op = client.models.generate_videos(
            model=_VEO_MODEL,
            prompt=prompt.text_prompt,
            config=types.GenerateVideosConfig(
                reference_images=refs,
                duration_seconds="8",  # required when reference_images is set
                resolution="720p",
            ),
        )
        while not op.done:
            _time.sleep(10)
            op = client.operations.get(op)
        if getattr(op, "error", None):
            raise RuntimeError(f"[{prompt.shot_id}] Veo initial op error: {op.error}")
        if not op.response or not getattr(op.response, "generated_videos", None):
            raise RuntimeError(
                f"[{prompt.shot_id}] Veo initial returned empty response "
                f"(likely safety block or gateway issue). raw op: {op!r}"
            )
        initial_video = op.response.generated_videos[0].video

        # --- Step 2: extend +7s using the initial video as seed ---
        op2 = client.models.generate_videos(
            model=_VEO_MODEL,
            video=initial_video,                 # seeds from last 24 frames
            prompt=prompt.text_prompt,            # same prompt (Veo decides continuation)
            config=types.GenerateVideosConfig(
                number_of_videos=1,
                resolution="720p",
            ),
        )
        while not op2.done:
            _time.sleep(10)
            op2 = client.operations.get(op2)
        if getattr(op2, "error", None):
            raise RuntimeError(f"[{prompt.shot_id}] Veo extend op error: {op2.error}")
        if not op2.response or not getattr(op2.response, "generated_videos", None):
            raise RuntimeError(
                f"[{prompt.shot_id}] Veo extend returned empty response. raw op: {op2!r}"
            )
        final_video = op2.response.generated_videos[0].video

        # Final mp4 is merged 15s (Veo merges internally)
        client.files.download(file=final_video)
        final_video.save(str(out_path))

    print(f"[video] {prompt.shot_id} → Veo 3.1 8s+extend=15s (~3-5 min/shot)")
    await asyncio.to_thread(_sync_generate_extend_download)
    return str(out_path)


async def _call_video_volcano(prompt: ShotPromptOutput, out_dir: Path) -> str:
    """Seedance 2.0 reference-to-video via Volcano Engine (火山引擎) ARK —
    ByteDance's OFFICIAL ARK endpoint (fal.ai resells the same Seedance 2.0
    model). Direct ARK billing (``ARK_API_KEY``); up to 9 ref images,
    4-15s, 720p 16:9.

    Backend-specific prompt translation: ShotPromptAgent emits ``[Image N]``
    (our backend-neutral convention); official Seedance 2.0 cites refs as
    ``@图片N`` (火山引擎 提示词指南) — translated INSIDE ArkVideoService.

    The no-burn-in-text negative lives in the shot prompt itself
    (``shot_prompt/agent.py::_VIDEO_NEG_PROMPT``), so the saved .txt is the full
    prompt — nothing is silently appended at video-call time. ``generate_audio=
    True`` per user preference. The canonical ARK submit→poll→download is the
    inference ``ArkVideoService``; this just reads the ref PNGs → bytes + writes
    the mp4.
    """
    from inference.generation.video_generators.service import ArkVideoService

    refs = prompt.video_image_refs[:9]  # ARK cap = 9 images
    out_path = out_dir / f"{prompt.shot_id}.mp4"
    print(
        f"[video] {prompt.shot_id} → ARK Seedance 2.0 r2v 15s {_VIDEO_RESOLUTION} "
        f"({len(refs)} refs, [Image N]→@图片N, audio ON)"
    )
    result = await ArkVideoService().generate_clip(
        shot_id=prompt.shot_id,
        keyframe_images=[Path(p).read_bytes() for p in refs],
        prompt=prompt.text_prompt,
        duration_sec=15,
        resolution=_VIDEO_RESOLUTION,
        ratio="16:9",
        generate_audio=True,
    )
    out_path.write_bytes(result.bytes)
    return str(out_path)


async def _call_video_happyhorse(prompt: ShotPromptOutput, out_dir: Path) -> str:
    """HappyHorse 1.0 r2v via fal.ai. Single call, up to 9 ref images, 3-15s.
    Cost: ~$2.10/shot 720p (15s × $0.14/s).

    Backend-specific prompt translation: ShotPromptAgent emits `[Image N]` (our
    backend-neutral convention). Fal's HappyHorse natively uses `character{N}`
    (per fal docs — each ref in image_urls is addressed as character1..9 in
    prompt). We regex-translate here so HappyHorse parses refs accurately.
    """
    import re
    import httpx
    from inference.generation.fal_helpers import fal_subscribe

    api_key = os.environ.get("FAL_API_KEY")
    if not api_key:
        raise RuntimeError("HappyHorse needs FAL_API_KEY in .env")
    os.environ.setdefault("FAL_KEY", api_key)

    out_path = out_dir / f"{prompt.shot_id}.mp4"

    # Upload local PNGs to fal storage → URLs the API can pull
    try:
        import fal_client
    except ImportError as exc:
        raise RuntimeError("Install `fal-client` (pip install fal-client)") from exc

    image_urls: list[str] = []
    for p in prompt.video_image_refs[:9]:  # HappyHorse cap = 9
        url = await asyncio.to_thread(fal_client.upload_file, str(p))
        image_urls.append(url)

    # Translate [Image N] → character{N} to match fal HappyHorse's prompt convention
    fal_prompt = re.sub(r"\[Image\s+(\d+)\]", r"character\1", prompt.text_prompt)

    print(f"[video] {prompt.shot_id} → HappyHorse r2v 15s 720p ({len(image_urls)} refs, [Image N]→character{{N}})")
    result = await fal_subscribe(
        api_key,
        "alibaba/happy-horse/reference-to-video",
        {
            "prompt": fal_prompt,
            "image_urls": image_urls,
            "resolution": "720p",
            "duration": 15,
            "aspect_ratio": "16:9",
        },
    )

    # Locate video URL in response (different fal endpoints package it differently)
    video_field = result.get("video")
    video_url = (
        video_field.get("url") if isinstance(video_field, dict) else video_field
    )
    if not video_url:
        raise RuntimeError(
            f"[{prompt.shot_id}] HappyHorse returned unexpected payload: {result!r}"
        )

    async with httpx.AsyncClient(timeout=180.0) as http:
        resp = await http.get(video_url)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)

    return str(out_path)


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-goal", required=True)
    parser.add_argument("--reference-image", action="append", default=[],
                        help="Repeatable: --reference-image a.png --reference-image b.png")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--render-video", action="store_true",
                        help="Call the video backend after prompt assembly (requires backend wired in _call_video).")
    parser.add_argument("--narration", action="store_true",
                        help="After video assembly, add narrator VO over the wordless stretches + a COMBINED narration/dialogue subtitle (replaces the dialogue-only subtitle). Requires --render-video. Costs 1 LLM + N TTS calls.")
    parser.add_argument("--narration-subtitle-lang", choices=["en", "zh"], default="en",
                        help="Burned subtitle language when --narration is on (spoken audio stays the story's language). Default: en.")
    parser.add_argument("--stop-after", choices=["story", "keyframe", "shot_prompt"], default=None,
                        help="Stop after the named stage (artifacts up to that stage are written).")
    parser.add_argument("--mode", choices=["story", "travelogue", "explainer", "adaptation", "news_broadcast", "advertisement", "storybook"], default="story",
                        help="story = narrative arc with character drama (default). "
                             "travelogue = observational vignettes (no narrative arc; environment / process / atmosphere). "
                             "explainer = grounded explainer for 信息播报 / 科普 (concept / event / data / behavior; no invented facts; narration-driven). "
                             "adaptation = faithful adaptation of an existing source text (novel / myth / user story). "
                             "news_broadcast = grounded news broadcast (anchor + segments; objective, no CTA). "
                             "advertisement = advertisement / promo grounded to a real product / brand (hook -> value -> CTA). "
                             "storybook = full-film 有声绘本 / 故事读物 (still illustrations switched on the narration timeline; NOT Seedance video).")
    args = parser.parse_args()
    asyncio.run(run(
        args.user_goal,
        reference_images=args.reference_image or None,
        output_dir=args.output_dir,
        stop_after=args.stop_after,
        render_video=args.render_video,
        narration=args.narration,
        narration_subtitle_lang=args.narration_subtitle_lang,
        mode=args.mode,
    ))


if __name__ == "__main__":
    _main()
