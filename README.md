# FrameWorkers

A task-orchestration and multimodal agent framework: the **Director** plans a
pipeline from a user request, persists it as steps on the **Plan Stack**, and the
**Assistant** executes each step through a registry of self-contained
sub-agents, materializing results into a shared **Workspace**.

> Architecture, directory layout and conventions are documented in
> [`CLAUDE.md`](./CLAUDE.md), the single authoritative project description.

## Install

Requires conda and Node.js (18+).

```bash
# Python side — creates the `frameworkers` conda env (Python 3.11) if missing,
# then installs requirements.txt into it. Safe to re-run.
python install_requirements.py
conda activate frameworkers

# Frontend
cd interface && npm install
```

## Configure

Copy `.env.example` to `.env` in the repository root and fill in the API keys
for the model providers you intend to use (Gemini, OpenAI, Volcano ARK, …).
Model IDs are read from `.env`; provider routing is in `inference_runtime.yaml`.

## Run

```bash
# Backend — Plan Stack + Assistant (port 5002)
cd plan-stack-backend && python run.py

# Director (new terminal, run from the repository root)
python director_agent/run.py

# Frontend (new terminal, port 3000)
cd interface && npm run dev
```

`dev_ui.sh` starts the backend and the frontend together for local development.
