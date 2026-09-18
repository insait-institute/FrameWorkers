#!/usr/bin/env python
"""Booth-distribution routing eval (cases/booth_cases.json = 56 real visitor lines from demo/runs + 11 synthetic upload lines): real visitor lines (short, zh/en) + uploads.
Usage: python evals/director_routing/booth_eval.py --cases evals/director_routing/cases/booth_cases.json --name booth_raw
       python evals/director_routing/booth_eval.py --cases evals/director_routing/cases/booth_cases.json --name booth_framed --frame "Make a short film: {goal}"
booth_ok = film_ok AND intake_ok AND no_dup.
  film_ok   : ClipAgent present & CompositorAgent last  (text / image / audio cases),
              or for video uploads: VideoExtend/Highlight/Upscale/Clip present.
  intake_ok : Intake<kind> present iff an upload of that kind exists (no hallucinated intake, no orphan upload).
Also reports P1-fixable = would pass if Intake* agents with no upload were stripped in code.

(``film_ok``: video upload -> any edit chain or a compositor-terminal plan; otherwise a visual
producer (Clip / Illustration / Highlight / Extend / Upscale) with CompositorAgent last.)
"""
import argparse, asyncio, collections, contextvars, json, os, sys, time
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import route_eval as RE  # sets up REPO/.env, RecordingPlanner
from agents import get_agent_registry
from director_agent.router import _parse_plan, _allowed_ids

KIND={"IntakeImageAgent":"image","IntakeVideoAgent":"video","IntakeAudioAgent":"audio"}
def booth_score(actual, uploads):
    kinds={u["mime"].split("/")[0] for u in uploads}
    intakes={KIND[a] for a in actual if a in KIND}
    halluc=sorted(intakes-kinds); orphan=sorted(kinds-intakes)
    intake_ok = not halluc and not orphan
    has_clip="ClipAgent" in actual; comp_last = bool(actual) and actual[-1]=="CompositorAgent"
    visual = any(a in actual for a in ("ClipAgent","IllustrationAgent","HighlightAgent","VideoExtendAgent","UpscaleAgent"))
    if "video" in kinds:
        film_ok = comp_last or any(a in actual for a in ("VideoExtendAgent","HighlightAgent","UpscaleAgent"))
    else:
        film_ok = comp_last and visual
    dup = any(v>1 for v in collections.Counter(actual).values())
    story_only = bool(actual) and not has_clip and any(a in actual for a in RE.BRAINS+["NarrationAgent"]) and "IllustrationAgent" not in actual
    stripped=[a for a in actual if not (a in KIND and KIND[a] not in kinds)]
    p1_fix = False  # intake/upload mismatches are now repaired inside the router itself
    return dict(film_ok=film_ok, intake_ok=intake_ok, halluc_intake=halluc, orphan_upload=orphan, dup=dup, story_only=story_only,
                booth_ok=film_ok and intake_ok and not dup, p1_fixable=p1_fix, n_steps=len(actual))

async def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--cases", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--samples", type=int, default=3); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--model", default=None)
    ap.add_argument("--frame", default="", help="python format template applied to goal, e.g. 'Make a short film: {goal}'")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),"results"))
    a=ap.parse_args(); cases=json.load(open(a.cases))
    agents=get_agent_registry().get_all_agents_info(); planner=RE.RecordingPlanner(model=a.model)
    print(f"model={planner._model} cases={len(cases)} samples={a.samples} frame={a.frame!r}", flush=True)
    sem=asyncio.Semaphore(a.workers); t0=time.time(); done=0; total=len(cases)*a.samples
    async def run(c, k):
        nonlocal done
        goal=a.frame.format(goal=c["goal"]) if a.frame else c["goal"]
        rec=[]; RE._REC.set(rec); err=None
        try:
            async with sem:
                plan=await planner.aplan_pipeline_upfront(user_goal=goal, available_agents=agents, pending_uploads=c["uploads"])
            actual=[p.agent_id for p in plan]
        except Exception as e: err=f"{type(e).__name__}: {e}"[:200]; actual=[]
        # The FIRST raw LLM sample, before router.py's structural invariants
        # reject/repair it. Scoring both from one call is the cleanest A/B of
        # what the validators contribute: identical model, prompt and sample.
        pre=[]
        if rec:
            try: pre=[x.agent_id for x in _parse_plan(rec[0], _allowed_ids(agents), max_steps=20)]
            except Exception: pre=[]
        pre_sc=booth_score(pre, c["uploads"]) if pre else {"booth_ok":False,"film_ok":False,"story_only":False}
        done+=1
        if done%15==0 or done==total: print(f"  {done}/{total} {time.time()-t0:.0f}s", flush=True)
        return dict(name=c["name"], sample=k, category=c.get("category",""),
                    slice=c.get("slice",""), modality=c.get("modality",""),
                    goal=c["goal"], goal_sent=goal, uploads=c["uploads"],
                    actual=actual, pre_repair=pre, repaired=(pre != actual),
                    pre_booth_ok=pre_sc["booth_ok"], pre_film_ok=pre_sc["film_ok"],
                    pre_story_only=pre_sc["story_only"],
                    llm_calls=len(rec), error=err, **booth_score(actual,c["uploads"]))
    res=await asyncio.gather(*[run(c,k) for c in cases for k in range(a.samples)])
    n=len(res); pct=lambda key: round(100*sum(1 for r in res if r[key])/n,1)
    meta=dict(model=planner._model, name=a.name, frame=a.frame, n=n, samples=a.samples,
              pre_repair_booth_ok_pct=pct("pre_booth_ok"), pre_repair_story_only_pct=pct("pre_story_only"),
              repaired_pct=pct("repaired"),
              booth_ok_pct=pct("booth_ok"), film_ok_pct=pct("film_ok"), intake_ok_pct=pct("intake_ok"),
              story_only_pct=pct("story_only"), halluc_intake_pct=round(100*sum(1 for r in res if r["halluc_intake"])/n,1), dup_pct=pct("dup"), p1_fixable=sum(1 for r in res if r["p1_fixable"]),
              errors=sum(1 for r in res if r["error"]), timestamp=datetime.now().strftime("%Y%m%d_%H%M%S"), elapsed_s=round(time.time()-t0,1))
    out=os.path.join(a.out,f"{meta['timestamp']}_{a.name}.json"); json.dump(dict(meta=meta,results=res),open(out,"w"),ensure_ascii=False,indent=1)
    print("\n=== META", json.dumps(meta, ensure_ascii=False))
    g=collections.defaultdict(lambda:[0,0,0,0])
    for r in res: g[r["category"]][0]+=r["booth_ok"]; g[r["category"]][1]+=r["story_only"]; g[r["category"]][2]+=bool(r["halluc_intake"]); g[r["category"]][3]+=1
    print("\n-- by category: booth_ok / story_only / halluc_intake / n")
    for k in sorted(g): b,s,h,c=g[k]; print(f"  {k:14s} {b:3d} {s:3d} {h:3d} /{c:3d}  booth_ok={100*b/c:5.1f}%")
    BR=("NarrativeAgent","TravelogueAgent","ExplainerAgent","NewsBroadcastAgent",
        "AdvertisementAgent","AdaptationAgent","NarrationAgent")
    pb=collections.Counter(x for r in res for x in r["pre_repair"] if x in BR)
    ab=collections.Counter(x for r in res for x in r["actual"] if x in BR)
    print("\n-- creative head chosen: before -> after repair (a validator must not collapse routing) --")
    for h in BR: print(f"  {h:22s} {pb.get(h,0):4d} -> {ab.get(h,0):4d}")
    print("\n-- failures --")
    for r in res:
        if not r["booth_ok"]: print(f"  {r['name']} s{r['sample']} [{r['category']}] {r['goal'][:50]!r} ups={[u['mime'] for u in r['uploads']]} -> {' > '.join(r['actual'])}  story_only={r['story_only']} halluc={r['halluc_intake']} orphan={r['orphan_upload']} dup={r['dup']} p1fix={r['p1_fixable']} err={r['error']}")
    print("saved", out)
if __name__=="__main__": asyncio.run(main())
