#!/usr/bin/env python
"""Routing eval on the director (this repo): production prompt (bare CORE + 25-agent
catalog), production planner code path (incl. terminal-invariant retry/repair),
production model. Optional synthetic attachments blob = what the booth planner
actually sees when a guest uploads files.

Usage (from repo root, conda env frameworkers; needs GEMINI_* in .env):
    python evals/director_routing/route_eval.py --cases evals/director_routing/cases/eval_cases_v5_clean.json --name clean236
    python evals/director_routing/route_eval.py --cases evals/director_routing/cases/eval_cases_v5_infer_dch.json --name dch130 --model gemini-2.5-flash
Case files come from FrameWorkers/evals/director_routing (v5 routing set: 60 shapes, 25 agents);
``eval_cases_fresh20.json`` was reconstructed from the 2026-08-31 fresh20 run. Results land in results/.

Metrics
  strict   : eval_routing.py parity — positional set-slot match + length.
  lenient  : "would execute correctly" — same agent SET as GT (set-slots
             collapsed) AND every dependency order rule holds AND no dups AND
             Compositor last when present. Canonical-order differences that do
             not change execution (Upscale vs Transcription order, Mix vs
             Translation order, intake order) are NOT penalised.
"""
import argparse, asyncio, collections, contextvars, json, os, sys, time
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO); os.chdir(REPO)
# load .env like production does (director run.py) -- simple parser
for line in open(os.path.join(REPO, ".env")):
    line=line.strip()
    if not line or line.startswith("#") or "=" not in line: continue
    k,v=line.split("=",1); os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
os.environ.pop("FW_TRACE", None); os.environ.pop("FW_TRACE_DIR", None)

from agents import get_agent_registry
from director_agent.router import LlmSubAgentPlanner, _parse_plan, _allowed_ids

_REC = contextvars.ContextVar("rec", default=None)

class RecordingPlanner(LlmSubAgentPlanner):
    async def _acomplete_json_dict(self, system, user, *, max_tokens=None):
        out = await super()._acomplete_json_dict(system, user, max_tokens=max_tokens)
        rec = _REC.get()
        if rec is not None:
            rec.append(out)
        return out

BRAINS = ["NarrativeAgent","TravelogueAgent","ExplainerAgent","NewsBroadcastAgent","AdvertisementAgent","AdaptationAgent"]
ORDER_RULES = []
def _r(a,b): ORDER_RULES.append((a,b))
_r("IntakeImageAgent","BriefEnricherAgent")
for x in ["KeyframeSheetAgent","IllustrationAgent","CompositorAgent"]: _r("IntakeImageAgent",x)
for x in ["TranscriptionAgent","NarratorAgent","NarrationAgent"]: _r("IntakeAudioAgent",x)
for x in ["VideoAnalysisAgent","HighlightAgent","VideoExtendAgent","UpscaleAgent","TranscriptionAgent","CompositorAgent"]: _r("IntakeVideoAgent",x)
for b in BRAINS+["NarrationAgent"]: _r("BriefEnricherAgent",b); _r("VideoAnalysisAgent",b)
for b in BRAINS: _r(b,"KeyframeSheetAgent")
_r("KeyframeSheetAgent","ShotPromptAgent"); _r("ShotPromptAgent","ClipAgent")
for x in ["TranscriptionAgent","UpscaleAgent","VoiceoverAgent","AudioMixAgent","CompositorAgent"]: _r("ClipAgent",x)
_r("NarrationAgent","IllustrationAgent"); _r("NarrationAgent","NarratorAgent")
for x in ["IllustrationAgent","NarratorAgent"]: _r(x,"CompositorAgent")
_r("NarratorAgent","AudioMixAgent")
_r("VideoAnalysisAgent","HighlightAgent")
for x in ["TranscriptionAgent","UpscaleAgent","CompositorAgent"]: _r("VideoExtendAgent",x); _r("HighlightAgent",x)
_r("TranscriptionAgent","TranslationAgent"); _r("TranscriptionAgent","CompositorAgent")
_r("VoiceoverAgent","AudioMixAgent"); _r("VoiceoverAgent","CompositorAgent")
for x in ["TranslationAgent","AudioMixAgent","UpscaleAgent"]: _r(x,"CompositorAgent")

# --- axis 3: real dependency satisfaction, not a pairwise order table --------
# For every agent, the set of things that can satisfy its REQUIRED inputs. A
# chain is executable iff each step has a satisfier among the uploads or an
# EARLIER step. This replaces a blunt "A before B" table, which mis-flagged
# legitimate plans: TranscriptionAgent can transcribe an UPLOADED song or clip
# just as well as a rendered one, so "把这首歌的歌词拍出来" (audio upload ->
# transcribe the lyrics -> dramatize them) is valid even though Transcription
# precedes ClipAgent.
_VISUAL = {"ClipAgent", "VideoAgent", "VideoExtendAgent", "HighlightAgent",
           "UpscaleAgent", "IllustrationAgent"}
_HEADS = {"NarrativeAgent", "TravelogueAgent", "ExplainerAgent", "NewsBroadcastAgent",
          "AdvertisementAgent", "AdaptationAgent", "StoryAgent"}
_MEDIA_SRC = _VISUAL | {"IntakeVideoAgent", "IntakeAudioAgent", "NarratorAgent",
                        "VoiceoverAgent"}
_REQUIRES = {
    "BriefEnricherAgent":  [{"IntakeImageAgent"}],
    "TranscriptionAgent":  [_MEDIA_SRC],
    "TranslationAgent":    [{"TranscriptionAgent", "VoiceoverAgent", "NarrationAgent"} | _HEADS],
    "KeyframeSheetAgent":  [_HEADS],
    "ShotPromptAgent":     [_HEADS, {"KeyframeSheetAgent"}],
    "ClipAgent":           [{"ShotPromptAgent"}, {"KeyframeSheetAgent"}],
    "IllustrationAgent":   [{"NarrationAgent"}],
    "NarratorAgent":       [{"NarrationAgent"}],
    "VoiceoverAgent":      [_HEADS],
    "ScreenplayAgent":     [{"StoryAgent"}],
    "KeyFrameAgent":       [{"ScreenplayAgent", "StoryAgent"}],
    "VideoAgent":          [{"KeyFrameAgent"}],
    "VideoExtendAgent":    [{"IntakeVideoAgent"} | _VISUAL],
    "VideoAnalysisAgent":  [{"IntakeVideoAgent"} | _VISUAL],
    "HighlightAgent":      [{"IntakeVideoAgent"} | _VISUAL],
    "UpscaleAgent":        [{"IntakeVideoAgent"} | _VISUAL],
    "AudioMixAgent":       [{"IntakeAudioAgent", "NarratorAgent", "VoiceoverAgent"} | _VISUAL],
    "CompositorAgent":     [{"IntakeVideoAgent"} | _VISUAL],
}
# Intake agents are satisfied by the attachment itself (rule 4 checks that pairing).
_UPLOAD_SATISFIES = {"image": "IntakeImageAgent", "video": "IntakeVideoAgent",
                     "audio": "IntakeAudioAgent"}


def chain_executable(actual, upload_kinds=frozenset()):
    """(ok, reasons) — can every step run when its turn comes?"""
    if not actual:
        return False, ["empty plan"]
    reasons = []
    seen = {_UPLOAD_SATISFIES[k] for k in upload_kinds if k in _UPLOAD_SATISFIES}
    counts = collections.Counter(actual)
    if any(v > 1 for v in counts.values()):
        reasons.append("duplicate agent: " + ",".join(a for a, v in counts.items() if v > 1))
    for i, a in enumerate(actual):
        for need in _REQUIRES.get(a, []):
            if not (need & seen):
                reasons.append(f"{a} at step {i + 1} has no upstream producer")
                break
        seen.add(a)
    if "CompositorAgent" in actual and actual[-1] != "CompositorAgent":
        reasons.append("CompositorAgent is not the final step")
    return (not reasons), reasons


def gt_slots(chain):
    out=[]
    for s in chain:
        if s=="done" or s==["done"]: continue
        out.append([s] if isinstance(s,str) else list(s))
    return out

def gt_agent_multiset(slots):
    """single slots count each; a run of identical set-slots contributes its members once."""
    c=collections.Counter(); prev=None
    for s in slots:
        if len(s)==1: c[s[0]]+=1; prev=None
        else:
            key=tuple(sorted(s))
            if key!=prev:
                for a in s: c[a]+=1
            prev=key
    return c

def synth_uploads(slots):
    ms=gt_agent_multiset(slots); ups=[]
    for i in range(ms.get("IntakeImageAgent",0)): ups.append({"filename":f"IMG_44{71+i}.jpg","mime":"image/jpeg"})
    for i in range(ms.get("IntakeVideoAgent",0)): ups.append({"filename":f"VID_2026090{3+i}_1432{i}.mp4","mime":"video/mp4"})
    for i in range(ms.get("IntakeAudioAgent",0)): ups.append({"filename":f"recording_{i+1}.mp3","mime":"audio/mpeg"})
    return ups

def edit_distance(actual, slots):
    n,m=len(actual),len(slots)
    if n==0: return m
    if m==0: return n
    dp=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0]=i
    for j in range(m+1): dp[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1):
            cost=0 if actual[i-1] in slots[j-1] else 1
            dp[i][j]=min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
    return dp[n][m]

# The three questions a router must get right, measured SEPARATELY because the
# positional "strict" metric conflates them and reads worse than the system is:
#
#   1. TASK TYPE  -- did it identify what the visitor is asking for? Judged on
#      the task-defining agents only: the creative head (which genre brain, or
#      the illustrated-narration head) plus the primary transformation of an
#      upload (extend / highlight / upscale / analyse / subtitle / translate).
#      Everything else is scaffolding that follows from the task.
#   2. AGENT SET  -- is the full set of sub-agents exactly the ground truth's,
#      no missing step and no spurious one (set-slots collapsed, so a GT slot
#      that allows either order counts once).
#   3. CHAIN VALID -- can the chain actually execute: every agent's inputs are
#      produced by an earlier step, no agent twice, compositor terminal. This is
#      INTRINSIC -- checkable without ground truth -- so it also applies to
#      booth inputs that have no reference chain.
_TASK_AGENTS = frozenset({
    # creative heads (which kind of piece)
    "NarrativeAgent", "TravelogueAgent", "ExplainerAgent", "NewsBroadcastAgent",
    "AdvertisementAgent", "AdaptationAgent", "NarrationAgent",
    "StoryAgent",
    # primary transformations of an uploaded asset
    "VideoExtendAgent", "HighlightAgent", "UpscaleAgent", "VideoAnalysisAgent",
    # the deliverable-defining text layers
    "TranscriptionAgent", "TranslationAgent",
})


def score(actual, slots, upload_kinds=frozenset()):
    strict_steps=[(i<len(actual) and actual[i] in slots[i]) for i in range(len(slots))]
    strict=all(strict_steps) and len(actual)==len(slots)
    gt_ms=gt_agent_multiset(slots); act_ms=collections.Counter(actual)
    set_exact = gt_ms==act_ms
    gts=set(gt_ms); acts=set(act_ms)
    tp=len(gts&acts); f1 = 2*tp/(len(gts)+len(acts)) if (gts or acts) else 1.0
    dup = any(v>1 for v in act_ms.values()) and not any(v>1 for v in gt_ms.values())
    pos={a:i for i,a in enumerate(actual)}
    order_viol=[f"{a}<{b}" for a,b in ORDER_RULES if a in pos and b in pos and pos[a]>pos[b]]
    if "TranscriptionAgent" not in pos and "VoiceoverAgent" in pos and "TranslationAgent" in pos and pos["VoiceoverAgent"]>pos["TranslationAgent"]:
        order_viol.append("VoiceoverAgent<TranslationAgent")
    if "CompositorAgent" in pos and pos["CompositorAgent"]!=len(actual)-1: order_viol.append("Compositor!=last")
    lenient = set_exact and not order_viol and not dup
    gt_tasks = {a for a in gts if a in _TASK_AGENTS}
    act_tasks = {a for a in acts if a in _TASK_AGENTS}
    return dict(strict=strict, strict_steps=sum(strict_steps), n_steps=len(slots), edit=edit_distance(actual,slots),
                set_exact=set_exact, f1=round(f1,3), missing=sorted(gts-acts), extra=sorted(acts-gts),
                order_viol=order_viol, dup=dup, lenient=lenient,
                # axis 1: task type
                task_ok=(gt_tasks == act_tasks), gt_tasks=sorted(gt_tasks), act_tasks=sorted(act_tasks),
                task_missing=sorted(gt_tasks - act_tasks), task_extra=sorted(act_tasks - gt_tasks),
                # axis 3: chain executable (intrinsic, no ground truth needed)
                chain_valid=chain_executable(actual, upload_kinds)[0],
                exec_reasons=chain_executable(actual, upload_kinds)[1])

def modality(slots):
    ms=gt_agent_multiset(slots); m=[]
    if ms.get("IntakeImageAgent"): m.append("IMG")
    if ms.get("IntakeVideoAgent"): m.append("VID")
    if ms.get("IntakeAudioAgent"): m.append("AUD")
    return "+".join(m) or "TEXT"

def family(slots):
    ag=set(gt_agent_multiset(slots))
    if "ClipAgent" in ag: return "cine"
    if "NarrationAgent" in ag: return "illustrated"
    if "IntakeVideoAgent" in ag: return "video-edit"
    return "other"

async def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cases", required=True); ap.add_argument("--model", default=None)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--attachments", choices=["none","synthetic"], default="synthetic")
    ap.add_argument("--name", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),"results"))
    a=ap.parse_args()
    cases=json.load(open(a.cases))
    if a.limit: cases=cases[:a.limit]
    agents=get_agent_registry().get_all_agents_info()
    planner=RecordingPlanner(model=a.model)
    model=planner._model
    print(f"model={model} cases={len(cases)} attachments={a.attachments} workers={a.workers} allowed={len(_allowed_ids(agents))}", flush=True)
    sem=asyncio.Semaphore(a.workers); done=0; t0=time.time()
    async def run(c):
        nonlocal done
        slots=gt_slots(c["expected_chain"]); ups=synth_uploads(slots) if a.attachments=="synthetic" else []
        rec=[]; _REC.set(rec); t=time.time(); err=None
        try:
            async with sem:
                plan=await planner.aplan_pipeline_upfront(user_goal=c["user_goal"], available_agents=agents, pending_uploads=ups)
            actual=[p.agent_id for p in plan]
        except Exception as e:
            err=f"{type(e).__name__}: {e}"[:300]; actual=[]
        raw=[]
        if rec:
            try: raw=[p.agent_id for p in _parse_plan(rec[0], _allowed_ids(agents), max_steps=20)]
            except Exception: raw=[]
        uk={u["mime"].split("/")[0] for u in ups}
        sc=score(actual,slots,uk); sc_raw=score(raw,slots,uk) if raw else None
        done+=1
        if done%10==0 or done==len(cases): print(f"  {done}/{len(cases)}  {time.time()-t0:.0f}s", flush=True)
        return dict(name=c["name"], shape=c.get("shape_slug") or c["name"].rsplit("_",1)[0], modality=modality(slots), family=family(slots),
                    user_goal=c["user_goal"], uploads=ups, expected=[ "/".join(s) for s in slots], actual=actual, raw_first_sample=raw,
                    llm_calls=len(rec), elapsed_s=round(time.time()-t,1), error=err, **sc, raw_strict=(sc_raw["strict"] if sc_raw else None), raw_lenient=(sc_raw["lenient"] if sc_raw else None))
    results=await asyncio.gather(*[run(c) for c in cases])
    n=len(results)
    def pct(k): return round(100*sum(1 for r in results if r[k])/n,1)
    meta=dict(model=model, name=a.name, cases_file=a.cases, attachments=a.attachments, n=n, timestamp=datetime.now().strftime("%Y%m%d_%H%M%S"),
              task_type_pct=pct("task_ok"), agent_set_pct=pct("set_exact"), chain_valid_pct=pct("chain_valid"),
              elapsed_s=round(time.time()-t0,1), strict_chain_pct=pct("strict"), lenient_chain_pct=pct("lenient"), set_exact_pct=pct("set_exact"),
              raw_strict_pct=round(100*sum(1 for r in results if r["raw_strict"])/n,1), raw_lenient_pct=round(100*sum(1 for r in results if r["raw_lenient"])/n,1),
              step_acc_pct=round(100*sum(r["strict_steps"] for r in results)/sum(r["n_steps"] for r in results),1),
              mean_edit=round(sum(r["edit"] for r in results)/n,2), mean_f1=round(sum(r["f1"] for r in results)/n,3),
              errors=sum(1 for r in results if r["error"]), total_llm_calls=sum(r["llm_calls"] for r in results))
    out=os.path.join(a.out, f"{meta['timestamp']}_{a.name}.json"); os.makedirs(a.out, exist_ok=True)
    json.dump(dict(meta=meta, results=results), open(out,"w"), ensure_ascii=False, indent=1)
    print("\n=== META", json.dumps(meta, ensure_ascii=False))
    print(f"\n{'='*66}\nTHREE AXES (n={n})")
    print(f"  1. task type identified correctly   : {pct('task_ok'):5.1f}%")
    print(f"  2. agent set exactly right          : {pct('set_exact'):5.1f}%")
    print(f"  3. chain executable (intrinsic)     : {pct('chain_valid'):5.1f}%")
    print(f"  --> all three (set right AND ordered): {pct('lenient'):5.1f}%")
    print(f"  positional strict (order == GT's)   : {pct('strict'):5.1f}%   <- conflates all three")
    tb=collections.Counter()
    for r in results:
        if r["task_ok"]: continue
        tb[f"missing {','.join(r['task_missing']) or '-'} / extra {','.join(r['task_extra']) or '-'}"]+=1
    if tb:
        print("\n  task-type errors:")
        for k,v in tb.most_common(12): print(f"    {v:3d}  {k}")
    cb=collections.Counter()
    for r in results:
        if r["chain_valid"]: continue
        cb["; ".join(r["exec_reasons"])]+=1
    if cb:
        print("\n  chain-validity errors:")
        for k,v in cb.most_common(12): print(f"    {v:3d}  {k}")

    def table(key):
        g=collections.defaultdict(lambda:[0,0,0])
        for r in results: g[r[key]][0]+=r["strict"]; g[r[key]][1]+=r["lenient"]; g[r[key]][2]+=1
        print(f"\n-- by {key}: strict / lenient / n")
        for k in sorted(g, key=lambda k: g[k][1]/g[k][2]):
            s,l,c=g[k]; print(f"  {k:40s} {s:3d} {l:3d} /{c:3d}   lenient={100*l/c:5.1f}%")
    table("modality"); table("family"); table("shape")
    print("\n-- lenient failures --")
    for r in results:
        if not r["lenient"]:
            print(f"  {r['name']}: miss={r['missing']} extra={r['extra']} order={r['order_viol']} dup={r['dup']} err={r['error']}")
            print(f"     ACT: {' > '.join(r['actual'])}")
    print("saved", out)

if __name__=="__main__":
    asyncio.run(main())
