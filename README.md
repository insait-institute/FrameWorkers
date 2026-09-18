# FrameWorkers

A multimodal agent framework that turns one sentence into a finished film.

You type *"make a 30-second film about a lighthouse keeper who paints the sea every morning"*. A **Director** plans the whole pipeline up front, writes it to a persistent **Plan Stack**, and then executes it one step at a time through a registry of 25 self-contained **sub-agents** — write the story, draw the identity anchors and storyboards, compose a video prompt per shot, render the clips, transcribe them, burn in subtitles and assemble the cut. Everything each step produces lands in a shared **Workspace**, where the next step finds it by semantic recall rather than by a hardcoded path.

The point of the architecture is that no agent knows about any other agent. Adding a capability means adding a directory and one registry line; the planner discovers what it can do from its self-description.

---

## Try it in ten minutes

Media generation is **mocked by default**, so the entire pipeline runs — planning, all agents, evaluation, rework, artifacts on disk — without spending anything on images or video. That is the right way to see the system work.

### 1. Install

Python 3.11 and Node 18+. The installer creates a conda environment named `frameworkers` and is safe to re-run.

```bash
python install_requirements.py
conda activate frameworkers

cd interface && npm install && cd ..
```

You also need `ffmpeg` on your `PATH` — the compositor shells out to it.

### 2. Configure

```bash
cp .env.example .env
```

Fill in `GEMINI_API_KEY` and `GEMINI_BASE_URL`. That is the only required block; every agent and the planner are LLM calls, and nothing runs without them. `.env.example` explains the rest and says what each part buys you.

### 3. Run

Three processes, three terminals, all from the repository root unless noted.

```bash
# Backend — Plan Stack + Assistant, port 5002
cd plan-stack-backend && python run.py

# Director — polls for your message, plans, drives the pipeline
python director_agent/run.py

# Frontend — port 3000
cd interface && npm run dev
```

`bash dev_ui.sh` starts the backend and the frontend together if you prefer one command; you still start the Director yourself.

Open <http://localhost:3000>, type a brief, and watch the plan fill in.

### 4. What you get

A real run of the lighthouse-keeper brief above, with mock media, produced a six-step plan and finished in about two and a half minutes:

```
NarrativeAgent → KeyframeSheetAgent → ShotPromptAgent
              → ClipAgent → TranscriptionAgent → CompositorAgent
```

It wrote 23 artifacts into a fresh workspace:

| Artifact | Where |
| --- | --- |
| Story plan, shot prompts, per-step JSON | `artifacts/<AgentId>/` |
| Identity anchors and storyboard sheets | `artifacts/media/KeyframeSheetAgent/image/` |
| Per-shot clips and the rough cut | `artifacts/media/ClipAgent/video/` |
| **The finished film** | `artifacts/media/CompositorAgent/video/*_compositor_final.mp4` |

Workspaces live under `_workspaces/workspace_global_<timestamp>/`, alongside `logs.jsonl` and the `global_memory.md` caption index that later steps search. Point `FW_WORKSPACE_ROOT` somewhere else to keep runs separate.

To render for real, set `FW_USE_REAL_MEDIA_GEN=1` and supply the backend keys. Budget roughly five image calls and one video call per shot, with video taking minutes per clip.

---

## How it works

```
  your message
       │
       ▼
┌──────────────┐  one LLM call plans the WHOLE pipeline, then a validator
│   Director   │  checks its shape and repairs or resamples it
└──────┬───────┘
       │ POST /api/plan-stack/modify        (the whole plan, one call)
       ▼
┌──────────────┐  PlanSteps, committed and append-only. An execution
│  Plan Stack  │  pointer walks them strictly in order.
└──────┬───────┘
       │ POST /api/assistant/execute {agent_id, step_id}
       ▼
┌──────────────────────────────────────────────────────────────┐
│ Assistant — for one step:                                    │
│   InputResolver  semantic recall over the caption index      │
│        ↓         → {label: ResolvedArtifactEntry}            │
│   descriptor.build_input(step_id, resolved_artifacts)        │
│        ↓         → the agent's typed Pydantic input          │
│   BaseAgent      one or more LLM calls                       │
│        ↓                                                     │
│   Evaluator      structure → creative → assets, with a       │
│        ↓         rework budget; failures go back to the agent│
│   Materializer   media agents only: render the bytes         │
│        ↓                                                     │
│   Workspace      persist, caption, index                     │
└──────┬───────────────────────────────────────────────────────┘
       │ COMPLETED → advance the pointer
       │ FAILED    → replan-or-halt
       ▼
```

**The execute call carries only `agent_id` and `step_id`.** Everything an agent needs, it finds in the workspace. That is what keeps agents independent of each other: a step never receives a path or a payload from the step before it, only labelled artifacts the resolver recalled by caption.

**On failure there is no retry and no skip.** A failed step is committed as failed, and the Director asks the planner for a replacement tail. It either replans — the pending tail is dropped and a new one appended — or halts and tells you why. Committed steps are never rewritten.

**The planner's output is validated before it runs.** Seven structural invariants catch plans that are shaped wrong rather than routed wrong: a plan that renders video must end with the compositor, a voiceover must be followed by an audio mix, a creative head must carry its render tail, an upload must actually be used, and so on. The first two violations trigger a resample; the third is repaired in code and logged as a warning, never silently. `tests/director/test_router_invariants.py` covers them in 46 tests.

The one cross-agent data contract is `ResolvedArtifactEntry` — `{caption, scope, path, mime, payload?}` — defined once in `agents/common_schema.py`.

---

## The agents

25 are registered by default. Check any time:

```bash
python -c "from agents import AGENT_REGISTRY; print(len(AGENT_REGISTRY)); print(*sorted(AGENT_REGISTRY), sep='\n')"
```

They form a few chains. The planner picks exactly one creative head, and the invariants make sure its render tail comes along.

**Cinematic chain** — one story brain, then a shared render tail.

| Agent | Role |
| --- | --- |
| `NarrativeAgent` | A new short film from scratch: drama, trailer, vertical short |
| `TravelogueAgent` | A place, process or atmosphere shown for its own sake, with no plot |
| `ExplainerAgent` | Comprehension of real information: how-to, science, safety |
| `NewsBroadcastAgent` | A bulletin from the items the brief supplies, inventing nothing |
| `AdvertisementAgent` | A persuasive ad, product identity locked to an uploaded asset |
| `AdaptationAgent` | A faithful dramatization of a source passage |
| `KeyframeSheetAgent` | Identity anchors per character, location and prop, plus a storyboard sheet per shot |
| `ShotPromptAgent` | One structured video prompt per shot, with its ordered image references |
| `ClipAgent` | The clips themselves, with foley and lip-synced dialogue baked in |

**Illustrated / audiobook chain** — `NarrationAgent` writes a narration script, `IllustrationAgent` draws the stills, `NarratorAgent` speaks it.

**Bringing material in** — `IntakeImageAgent`, `IntakeVideoAgent` and `IntakeAudioAgent` turn an upload into a caption-rich artifact the resolver can find. `BriefEnricherAgent` folds what was uploaded back into the brief. Text needs no intake step: your chat message is persisted as the `[creative_brief]` artifact directly.

**Post-production** — `TranscriptionAgent`, `TranslationAgent`, `VoiceoverAgent`, `AudioMixAgent`, `UpscaleAgent`, and `CompositorAgent`, which assembles the cut and burns in subtitles.

**Working on existing footage** — `VideoAnalysisAgent` and `HighlightAgent` describe a video and cut it down; `VideoExtendAgent` continues one.

Three packages are named differently from their `agent_id`: `agents/film_story` is `NarrativeAgent`, `agents/illustrated_story` is `NarrationAgent`, `agents/tts` is `NarratorAgent`. The `agent_id` is what the planner and the API use.

Deliberately absent: `MusicAgent` exists in `agents/music/` but is not registered, because its backend has no funded key and a registered agent that always fails is worse than a missing one. The older Story/Screenplay/KeyFrame/Video chain is superseded and registers only under `FW_CINE_CHAIN=classic`, for 29 agents total; the two chains are never visible to the planner at once.

---

## Adding an agent

An agent is a directory under `agents/` that exports one module-level `DESCRIPTOR`. Nothing else in the system needs to change — the assistant loads the descriptor, hands it artifacts, and persists what comes back.

```
agents/your_agent/
├── labels.py        the [label] names you declare, as constants
├── schema.py        Pydantic input and output models
├── agent.py         BaseAgent subclass: generate(), system_prompt(), build_user_prompt()
├── evaluator.py     BaseEvaluator subclass: check_structure(), creative dimensions
├── materializer.py  only if your agent emits bytes
└── descriptor.py    build_input(), build_captions(), the AgentSpec, DESCRIPTOR
```

Then register it in `AGENT_REGISTRY` in `agents/__init__.py`. Without that line nothing can find it.

The `AgentSpec` in your descriptor is what the planner reads — its inputs, its output, and when to pick it. That text is the entire basis on which your agent gets routed to, so write it for a reader who has never seen your code.

Two conventions are worth stating plainly, because breaking them is how this kind of system rots:

**Be strict about your own output, and assume nothing about your input.** Your evaluator should enforce your schema hard. But when you read an upstream artifact, pass `resolved_artifacts[label].payload` through as JSON text into a `*_json_text` field and let your own LLM read it. Do not write `payload["content"]["scene_outline"]` — that hardcodes another agent's field names into yours, and when the upstream drifts you get a silent empty list instead of an error.

**Never quietly fix a model's output.** If the LLM was asked for `sh_001` and produced something else, the evaluator should catch it and trigger rework. `recompute_metrics` is for pure derivation only — counts and sums the model was never asked to write. Correcting output there hides real drift.

`agents/translation/` is a good small reference, and `agents/upscale/` shows a materializer. `agents/example_agent/` is the template. It imports cleanly and its `build_input` signature matches the live agents, but it is not registered and no test exercises it, so read a real agent alongside it. It also inlines its label constant where most agents keep a `labels.py`.

---

## Configuration

Backends are chosen per capability by the `select_*_service()` functions in `inference/generation/__init__.py`. That is the only place that reads these variables.

| Capability | Default | Switch with | You need |
| --- | --- | --- | --- |
| LLM (all agents, planning) | Gemini | `INFERENCE_DEFAULT_MODEL` | `GEMINI_API_KEY` |
| Image | Gemini | `FW_IMAGE_BACKEND=gemini\|openai` | same key |
| Video | ARK / Seedance | `FW_VIDEO_BACKEND=ark\|veo\|wavespeed\|hunyuan` | `ARK_API_KEY` |
| Speech (TTS) | Gemini | — | same key |
| Transcription | Gemini | `FW_STT_BACKEND=gemini\|openai` | same key |
| Compositing | local ffmpeg | — | `ffmpeg` |
| Upscaling | self-hosted SeedVR | — | `SEEDVR_ENDPOINT_URL` |
| Music | not registered | — | a funded `LYRIA_KEY` |

`ARK_API_KEY` takes a comma-separated list of keys from different accounts; jobs go to whichever has the fewest in flight.

The switches most likely to matter: `FW_USE_REAL_MEDIA_GEN` (off, so media is mocked), `FW_OUTPUT_LANGUAGE` (`en` — the language of all dialogue, narration and subtitles, pinned rather than inferred), `FW_STORY_TARGET_RUNTIME_SEC` (60, which sets the shot count), and `FW_CINE_CHAIN` (`new`).

Two backends only work with infrastructure you would have to stand up yourself: upscaling wants a SeedVR server, and a local router LoRA wants an OpenAI-compatible server such as vLLM. Everything else runs on vendor API keys.

---

## The rest of the repository

| Path | What is there |
| --- | --- |
| `agents/` | Every capability, plus the registry and the base classes |
| `director_agent/` | Planning, the plan-shape validator, replan-or-halt |
| `plan-stack-backend/` | Flask: the Plan Stack API, the Assistant, the Workspace |
| `inference/` | LLM clients and the media generation services |
| `interface/` | The Vue 3 front end |
| `demo/` | A dispatcher that runs several isolated pipelines at once |
| `evals/director_routing/` | The routing accuracy harness and its case sets |
| `scripts/` | Offline drivers for one goal or one chain |
| `docs/` | Visual output troubleshooting |
| `CLAUDE.md` | The detailed engineering notes, in Chinese |

**Running several pipelines at once.** The backend keeps its state in module-level singletons, so two concurrent pipelines would interleave their steps and recall each other's artifacts. `demo/dispatcher.py` is the answer to that: it starts N isolated backend-and-director pairs, and gives you `POST /submit {"goal": ...}` returning a run id you then poll at `/r/<id>/status.json`. It is also the simplest way to drive the framework from a script. The QR codes, tunnels and kiosk pages around it were built for a conference booth and you can ignore them.

**Measuring the router.** `evals/director_routing/` holds the harness behind the accuracy numbers in `CLAUDE.md`: `route_eval.py` scores a model against expected chains, `booth_eval.py` reports plan shapes before and after invariant repair, `frame_ablation.py` is the goal-prefix ablation. The case sets are in `cases/`. Point it at your own router to compare.

**Tests.** `python -m pytest tests -q` — 167 tests, no network, a couple of seconds.

---

## Honest limitations

* **Plan shape is validated; plan quality is not.** The invariants guarantee a plan that can produce a deliverable. They cannot tell you the film will be good, and a well-formed plan still fails if a step fails.
* **Safety filters shape what you can make.** The image model refuses dark and violent storyboards, and the video backend refuses reference images whose people read as photoreal, which is why the story brains default to stylized rendering. `docs/visual-output-troubleshooting.md` catalogues these and the rest of the recurring visual failures, with root causes.
* **Subtitles burned into generated video cannot be fully suppressed.** The video vendor states there is no parameter for it. Negative prompting and text-free reference images reduce it.
* **Routing accuracy depends on the model.** On a 236-case set, a general Gemini model routes 80–84% strictly correct, 84–89% by whether the plan would execute. A router LoRA fine-tuned on this catalog reaches 93.6%. The gap is mostly canonical step ordering, not task coverage.
