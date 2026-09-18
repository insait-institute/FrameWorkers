#!/usr/bin/env python
"""Booth brief-framing ablation: run the SAME cases under several framings and
report both halves of the question.

Two metrics, because "the plan ships a film" and "the plan ships what the
visitor asked for" are different questions and a framing prefix can trade one
for the other:

  booth_ok   -- from booth_eval.booth_score: the plan terminates in something
                screenable AND its intake steps match the attachments AND no
                agent is duplicated. This is what a visitor walking away with a
                blank result page would notice.
  fidelity   -- only over cases whose text NAMES an explicit task or format
                (an ad, a news broadcast, an explainer, a travelogue, an
                illustrated storybook / audiobook, or a video-edit verb like
                extend / highlight / subtitle / translate / upscale): did the
                plan actually route to the agent that does that? A framing
                prefix that says "Make a short film" can steamroll a stated
                format -- measured live on 2026-09-09, "a story from my voice
                memo" went from the illustrated-audiobook chain 3/3 unframed to
                the cinematic chain 3/3 framed. booth_ok cannot see that; this
                can.

Usage (repo root, conda env frameworkers, GEMINI_* in .env):
    python evals/director_routing/frame_ablation.py \
        --cases evals/director_routing/cases/booth_cases.json \
        --frames "" "Make a short film: {goal}" \
        --samples 3 --name booth_frames
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import re
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import route_eval as RE  # noqa: E402  (sets up repo path + .env, exports RecordingPlanner)
from booth_eval import booth_score  # noqa: E402

from agents import get_agent_registry  # noqa: E402

# --- explicit-task detection ------------------------------------------------
# Conservative on purpose: a rule fires only on wording that leaves no doubt
# about what the visitor asked for. Cases matching nothing are excluded from
# the fidelity denominator rather than guessed at.
_TASKS = [
    ("advertisement", r"\bad\b|\bads\b|advert|promo|commercial|marketing|广告|宣传片|带货",
     lambda p: "AdvertisementAgent" in p),
    ("news", r"news|broadcast|anchor|headline|bulletin|新闻|播报|主播",
     lambda p: "NewsBroadcastAgent" in p),
    ("explainer", r"explain|explainer|how it works|how .* works|tutorial|educational|科普|讲解|原理",
     lambda p: "ExplainerAgent" in p),
    ("travelogue", r"travelogue|travel video|city tour|walking tour|\btour of\b|游记|旅行|导览|城市漫步",
     lambda p: "TravelogueAgent" in p),
    ("illustrated", r"storybook|picture book|bedtime|illustrat|audiobook|read.?aloud|绘本|睡前|插画|有声书|朗读",
     lambda p: "NarrationAgent" in p and "IllustrationAgent" in p),
    ("adaptation", r"adapt|based on the (story|book|tale|novel)|改编|翻拍",
     lambda p: "AdaptationAgent" in p),
    ("extend", r"longer|extend|continue|lengthen|延长|加长|接着|续",
     lambda p: "VideoExtendAgent" in p),
    ("highlight", r"highlight|best (bits|moments|parts)|montage|reel|集锦|精彩|剪辑出",
     lambda p: "HighlightAgent" in p),
    ("subtitle", r"subtitle|caption|\bsubs\b|字幕",
     lambda p: "TranscriptionAgent" in p),
    ("translate", r"translat|bilingual|双语|翻译",
     lambda p: "TranslationAgent" in p),
    ("upscale", r"upscale|\b4k\b|\bhd\b|higher resolution|高清|超分",
     lambda p: "UpscaleAgent" in p),
]


def explicit_tasks(goal: str) -> list:
    g = (goal or "").lower()
    return [(name, pred) for name, pat, pred in _TASKS if re.search(pat, g)]


async def run_frame(planner, agents, cases, frame, samples, sem, tick):
    async def one(c, k):
        goal = frame.format(goal=c["goal"]) if frame else c["goal"]
        err = None
        try:
            async with sem:
                plan = await planner.aplan_pipeline_upfront(
                    user_goal=goal, available_agents=agents,
                    pending_uploads=c.get("uploads") or [],
                )
            actual = [p.agent_id for p in plan]
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:200]
            actual = []
        tick()
        tasks = explicit_tasks(c["goal"])
        honored = [name for name, pred in tasks if pred(actual)]
        return dict(
            name=c["name"], sample=k, category=c.get("category", ""),
            slice=c.get("slice", ""), goal=c["goal"], goal_sent=goal,
            uploads=c.get("uploads") or [], actual=actual, error=err,
            tasks=[t for t, _ in tasks], tasks_honored=honored,
            fidelity=(None if not tasks else len(honored) == len(tasks)),
            **booth_score(actual, c.get("uploads") or []),
        )
    return await asyncio.gather(*[one(c, k) for c in cases for k in range(samples)])


def summarize(res):
    n = len(res)
    fid = [r for r in res if r["fidelity"] is not None]
    return dict(
        n=n,
        booth_ok=round(100 * sum(r["booth_ok"] for r in res) / n, 1),
        film_ok=round(100 * sum(r["film_ok"] for r in res) / n, 1),
        intake_ok=round(100 * sum(r["intake_ok"] for r in res) / n, 1),
        fidelity=(round(100 * sum(r["fidelity"] for r in fid) / len(fid), 1) if fid else None),
        fidelity_n=len(fid),
        story_only=round(100 * sum(r["story_only"] for r in res) / n, 1),
        errors=sum(1 for r in res if r["error"]),
    )


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--frames", nargs="+", required=True,
                    help='framing templates; "" = no framing. Must contain {goal} when non-empty.')
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    a = ap.parse_args()

    cases = json.load(open(a.cases))
    agents = get_agent_registry().get_all_agents_info()
    planner = RE.RecordingPlanner(model=a.model)
    total = len(cases) * a.samples * len(a.frames)
    print(f"model={planner._model} cases={len(cases)} samples={a.samples} "
          f"frames={len(a.frames)} total_calls~{total}", flush=True)

    sem = asyncio.Semaphore(a.workers)
    t0 = time.time()
    done = [0]

    def tick():
        done[0] += 1
        if done[0] % 25 == 0 or done[0] == total:
            print(f"  {done[0]}/{total}  {time.time() - t0:.0f}s", flush=True)

    runs = {}
    for frame in a.frames:
        runs[frame] = await run_frame(planner, agents, cases, frame, a.samples, sem, tick)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"{stamp}_{a.name}.json")
    json.dump({"meta": {"model": planner._model, "cases_file": a.cases, "samples": a.samples,
                        "timestamp": stamp, "elapsed_s": round(time.time() - t0, 1),
                        "summary": {f: summarize(r) for f, r in runs.items()}},
               "runs": {f: r for f, r in runs.items()}},
              open(out, "w"), ensure_ascii=False, indent=1)

    print(f"\n{'frame':46s} {'booth_ok':>9s} {'fidelity':>9s} {'story_only':>11s} {'err':>4s}")
    for f, r in runs.items():
        s = summarize(r)
        fid = f"{s['fidelity']}% (n={s['fidelity_n']})" if s["fidelity"] is not None else "n/a"
        print(f"  {(f or '(no framing)')[:44]:44s} {s['booth_ok']:8.1f}% {fid:>9s} "
              f"{s['story_only']:10.1f}% {s['errors']:4d}")

    base = a.frames[0]
    for f, r in runs.items():
        if f == base:
            continue
        b = {(x["name"], x["sample"]): x for x in runs[base]}
        gained = [x for x in r if x["booth_ok"] and not b[(x["name"], x["sample"])]["booth_ok"]]
        lost = [x for x in r if not x["booth_ok"] and b[(x["name"], x["sample"])]["booth_ok"]]
        fid_lost = [x for x in r if x["fidelity"] is False and b[(x["name"], x["sample"])]["fidelity"] is True]
        print(f"\n=== {f!r} vs baseline {base!r}: +{len(gained)} booth_ok, -{len(lost)}, "
              f"fidelity regressions {len(fid_lost)}")
        for x in sorted(fid_lost, key=lambda x: x["name"])[:20]:
            print(f"  FIDELITY LOST {x['name']} {x['goal'][:44]!r} asked={x['tasks']} "
                  f"-> {' > '.join(x['actual'])}")
        for x in sorted(lost, key=lambda x: x["name"])[:20]:
            print(f"  BOOTH LOST    {x['name']} {x['goal'][:44]!r} -> {' > '.join(x['actual'])}")
    print("\nsaved", out)


if __name__ == "__main__":
    asyncio.run(main())
