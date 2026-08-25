#!/usr/bin/env bash
# FrameWorkers UI launcher — the ONE command for viewing the interface locally.
#
# Run this in the **VSCode integrated terminal** (not a background shell):
#     bash dev_ui.sh
#
# It starts the backend (5002) + Vite frontend (3000). Because the frontend runs
# in the foreground of your VSCode terminal, VSCode parses its printed URL and
# auto-forwards port 3000. Then open the forwarded
# http://localhost:3000 — no manual "Forward a Port" needed.
#
# Only port 3000 is forwarded; /api rides the Vite proxy server-side to 5002.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- env: conda (python) + nvm (npm) ---
source "$HOME/.bashrc" 2>/dev/null || true
conda activate frameworkers 2>/dev/null || true
command -v npm >/dev/null 2>&1 || export PATH="$HOME/.nvm/versions/node/v18.20.8/bin:$PATH"

# --- kill any stale listeners so re-runs are clean (idempotent) ---
for port in 3000 5002; do
  pids=$(ss -tlnp 2>/dev/null | grep ":$port " | grep -oP 'pid=\K[0-9]+' | sort -u || true)
  if [ -n "$pids" ]; then
    echo ">> killing stale listener on :$port -> $pids"
    kill $pids 2>/dev/null || true
  fi
done
sleep 1

# --- backend (5002) in background ---
cd "$ROOT/plan-stack-backend" || exit 1
nohup python run.py > /tmp/fw_backend.log 2>&1 &
echo ">> backend started on :5002 (log: /tmp/fw_backend.log)"

# --- frontend (3000) in FOREGROUND so VSCode sees the URL and auto-forwards ---
cd "$ROOT/interface" || exit 1
echo ">> starting Vite on :3000 — VSCode will auto-forward this port"
exec npm run dev -- --host 0.0.0.0 --port 3000
