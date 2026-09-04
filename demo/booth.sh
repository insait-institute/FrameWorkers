#!/usr/bin/env bash
# FrameWorkers booth — the ONE command for the demo stand.
#
#   bash demo/booth.sh up        # tunnel + dispatcher(+slots) + frontend, with self-checks
#   bash demo/booth.sh status    # what's running, which router, public URL
#   bash demo/booth.sh down      # stop everything this script started
#
# Design notes (why it does what it does):
#   * Every long-lived process is started with setsid so nothing dies when the
#     terminal that launched it goes away — the booth must survive the
#     operator's laptop sleeping.
#   * The Qwen routing-LoRA is DISCOVERED, not assumed: if a `router-lora`
#     SLURM job is running and healthy, slots route with it; otherwise the
#     dispatcher's per-recycle fallback keeps the booth on Gemini. Submitting
#     the GPU job stays a manual, deliberate act (see training/director/
#     router_lora_server.sbatch in the source repo).
#   * Tunnel: uses the named-tunnel config at ~/.cloudflared/config.yml when
#     present (stable hostname — QR codes survive restarts); otherwise falls
#     back to an ephemeral trycloudflare URL and says so loudly.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE="$ROOT/demo/.booth"
mkdir -p "$STATE"

PY="${FW_DEMO_PYTHON:-$(command -v python3)}"
SLOTS="${FW_DEMO_SLOTS:-50}"
PORT="${FW_DEMO_PORT:-8080}"
SLOT_BASE="${FW_DEMO_SLOT_PORT_BASE:-5100}"
CLOUDFLARED="${CLOUDFLARED:-$(command -v cloudflared || echo "$STATE/cloudflared")}"

say()  { echo "[booth] $*"; }
die()  { echo "[booth] FATAL: $*" >&2; exit 1; }
port_pid() { ss -ltnp 2>/dev/null | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u; }

ensure_tokens() {
  # Public hardening is on by default at the booth: generate once, keep 0600.
  umask 077
  [ -s "$STATE/submit_token" ] || head -c16 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$STATE/submit_token"
  [ -s "$STATE/admin_token" ]  || head -c16 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$STATE/admin_token"
  export FW_DEMO_SUBMIT_TOKEN="$(cat "$STATE/submit_token")"
  export FW_DEMO_ADMIN_TOKEN="$(cat "$STATE/admin_token")"
}

preflight_python() {
  # Everything — dispatcher, every slot's backend and director — runs under
  # $PY, and `command -v python3` is simply whatever the CALLING shell has
  # first on PATH: the operator's shell → the frameworkers conda env; a cron /
  # CI / tool shell → /usr/bin/python3, which lacks segno+flask and kills the
  # dispatcher at import. That surfaced 120s later as a vague "did not come
  # up" (2026-09-04). Fail here, before anything starts, and say what to set.
  "$PY" -c 'import segno, flask, requests' >/dev/null 2>&1 \
    || die "python '$PY' lacks the booth deps (segno/flask/requests) — export FW_DEMO_PYTHON=<frameworkers conda env>/bin/python and rerun"
}

load_env() {
  # API keys: repo-local .env wins; keep media MOCK unless the operator
  # explicitly exported FW_USE_REAL_MEDIA_GEN=1 before calling this script.
  if [ -f "$ROOT/.env" ]; then set -a; . "$ROOT/.env"; set +a
  else say "WARN: no $ROOT/.env — relying on already-exported keys"; fi
}

start_tunnel() {
  if port_pid 0 >/dev/null 2>&1; then :; fi
  if [ -f "$STATE/tunnel.pid" ] && kill -0 "$(cat "$STATE/tunnel.pid")" 2>/dev/null; then
    say "tunnel: already running (pid $(cat "$STATE/tunnel.pid"))"
  elif [ -s "$STATE/tunnel_token" ]; then
    # Named tunnel via run token (dashboard-managed). The hostname lives in
    # Cloudflare's config; we must be TOLD it once — put it in
    # $STATE/public_host.txt (bare hostname). Stable across restarts: this is
    # the mode where QR codes never die.
    # --token-file, NEVER --token "$(cat ...)": /proc/<pid>/cmdline is
    # world-readable, and this is a shared host — a --token flag sits in `ps`
    # output for the life of the tunnel (exactly how the 2026-09 token leaked).
    #
    # IPv4 PINNING (2026-09-04): the dashboard config for this tunnel sends
    # cloudflared at "http://localhost:$PORT", and `localhost` resolves to ::1
    # FIRST on this host. The dispatcher binds IPv4 only (0.0.0.0), while
    # another user held [::]:8080 — so every public request was answered by
    # THEIR process instead of the booth, with no error anywhere to show it.
    # The origin address lives in Cloudflare's remote config, which overrides
    # any local --config file, so it cannot be corrected from this side. What
    # works is running cloudflared in a mount namespace whose /etc/hosts has no
    # "::1 localhost" line: it is a static Go binary and reads /etc/hosts
    # directly. Do NOT also override nsswitch.conf — dropping its `dns` source
    # breaks edge discovery ("Couldn't resolve SRV record") and the tunnel dies.
    grep -vE '^[[:space:]]*::1[[:space:]]+localhost[[:space:]]*$' /etc/hosts \
      > "$STATE/hosts_no_v6_localhost"
    if unshare -rm --propagation private true 2>/dev/null; then
      # The pid is written from INSIDE by the shell that execs cloudflared, so
      # tunnel.pid is the real cloudflared pid ($! here would be the wrapper,
      # which exits immediately and would leave `down` killing nothing).
      setsid nohup unshare -rm --propagation private bash -c \
        "mount --bind \"$STATE/hosts_no_v6_localhost\" /etc/hosts \
         && echo \$\$ > \"$STATE/tunnel.pid\" \
         && exec \"$CLOUDFLARED\" tunnel run --token-file \"$STATE/tunnel_token\"" \
        > "$STATE/tunnel.log" 2>&1 < /dev/null &
      say "tunnel: named tunnel starting (token mode, origin pinned to IPv4)"
    else
      setsid nohup "$CLOUDFLARED" tunnel run --token-file "$STATE/tunnel_token" \
        > "$STATE/tunnel.log" 2>&1 < /dev/null &
      echo $! > "$STATE/tunnel.pid"
      say "tunnel: WARNING — no user namespaces here, origin NOT pinned to IPv4."
      say "        If anything else listens on [::]:$PORT it will serve the booth's"
      say "        public traffic instead of us. Verify with: curl -s \$(cat $STATE/public_base.txt)/wall.json"
    fi
  elif [ -f "$HOME/.cloudflared/config.yml" ]; then
    setsid nohup "$CLOUDFLARED" tunnel run > "$STATE/tunnel.log" 2>&1 < /dev/null &
    echo $! > "$STATE/tunnel.pid"
    say "tunnel: named tunnel starting (stable hostname from ~/.cloudflared/config.yml)"
  else
    # 127.0.0.1, not localhost: see the IPv4-pinning note in the token branch.
    # Here the origin is ours to state, so stating it literally is the whole fix.
    setsid nohup "$CLOUDFLARED" tunnel --url "http://127.0.0.1:$PORT" > "$STATE/tunnel.log" 2>&1 < /dev/null &
    echo $! > "$STATE/tunnel.pid"
    say "tunnel: NO named tunnel configured — using an EPHEMERAL trycloudflare URL."
    say "        QR codes will DIE if this restarts. Set up the named tunnel before the demo."
  fi
  # Wait for the edge to accept a connection before anything curls the public
  # URL. Without this the self-check races the tunnel and prints 530, which
  # reads exactly like a DNS or routing failure — it sent us chasing one twice
  # (2026-09-03 and again 2026-09-04, the second time all the way to Dimitar).
  for _ in $(seq 1 20); do
    grep -q "Registered tunnel connection" "$STATE/tunnel.log" 2>/dev/null && break
    sleep 2
  done

  # Resolve the public base for QR codes.
  if [ -s "$STATE/tunnel_token" ] && [ -s "$STATE/public_host.txt" ]; then
    echo "https://$(cat "$STATE/public_host.txt")" > "$STATE/public_base.txt"
  elif [ -s "$STATE/tunnel_token" ]; then
    die "token tunnel is up but $STATE/public_host.txt is missing — write the hostname Dimitar configured into it"
  elif [ -f "$HOME/.cloudflared/config.yml" ]; then
    HOSTNAME_LINE=$(grep -m1 "hostname:" "$HOME/.cloudflared/config.yml" | awk '{print $2}')
    [ -n "$HOSTNAME_LINE" ] && echo "https://$HOSTNAME_LINE" > "$STATE/public_base.txt"
  else
    for _ in $(seq 1 15); do
      URL=$(grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" "$STATE/tunnel.log" 2>/dev/null | head -1)
      [ -n "$URL" ] && { echo "$URL" > "$STATE/public_base.txt"; break; }
      sleep 2
    done
  fi
  [ -s "$STATE/public_base.txt" ] || die "tunnel produced no public URL — see $STATE/tunnel.log"
  say "tunnel: public base = $(cat "$STATE/public_base.txt")"
}

discover_router() {
  # A running router-lora SLURM job => derive its /v1 endpoint and verify.
  NODE=$(squeue -u "$USER" -h -n router-lora -t RUNNING -o "%R" 2>/dev/null | head -1)
  if [ -n "${NODE:-}" ]; then
    if curl -s --max-time 4 "http://$NODE:8000/health" | grep -q '"ok":true'; then
      echo "http://$NODE:8000/v1" > "$STATE/router_url.txt"
      say "router: Qwen LoRA healthy at http://$NODE:8000/v1"
      return
    fi
    say "router: job on $NODE but /health not ok — slots will fall back to Gemini until it is"
    echo "http://$NODE:8000/v1" > "$STATE/router_url.txt"   # dispatcher re-probes per recycle
    return
  fi
  : > "$STATE/router_url.txt"
  say "router: no router-lora job running — Gemini routing (known cost: ~2/5 plain briefs lose the terminal Compositor)"
}

start_dispatcher() {
  if [ -n "$(port_pid "$PORT")" ]; then say "dispatcher: already on :$PORT"; return; fi
  export FW_DEMO_SLOTS="$SLOTS" FW_DEMO_PORT="$PORT" FW_DEMO_SLOT_PORT_BASE="$SLOT_BASE"
  export FW_DEMO_PYTHON="$PY"
  export FW_DEMO_PUBLIC_BASE="$(cat "$STATE/public_base.txt")"
  ROUTER_URL_VAL="$(cat "$STATE/router_url.txt" 2>/dev/null || true)"
  [ -n "$ROUTER_URL_VAL" ] && export FW_DEMO_ROUTER_URL="$ROUTER_URL_VAL"
  setsid nohup "$PY" -u "$ROOT/demo/dispatcher.py" > "$STATE/dispatcher.log" 2>&1 < /dev/null &
  say "dispatcher: booting $SLOTS slots…"
  for _ in $(seq 1 40); do
    curl -s --max-time 3 "http://127.0.0.1:$PORT/admin" >/dev/null 2>&1 && break; sleep 3
  done
  curl -s --max-time 3 "http://127.0.0.1:$PORT/admin" >/dev/null 2>&1 || die "dispatcher did not come up — see $STATE/dispatcher.log"
  say "dispatcher: up on :$PORT"
}

start_frontend() {
  if [ -n "$(port_pid 3000)" ]; then say "frontend: already on :3000"; return; fi
  command -v npm >/dev/null 2>&1 || export PATH="$HOME/.nvm/versions/node/v18.20.8/bin:$PATH"
  # vite reads FW_DEMO_SUBMIT_TOKEN at start to inject the kiosk header.
  # The subshell is redirected as a whole and exec'd away: the previous
  # `( cd … && setsid nohup npm … > log & )` left a bash alive for vite's whole
  # life still holding the SCRIPT's stdout, so anything that pipes
  # `booth.sh up` (CI, cron, a tool) never saw EOF (2026-09-04).
  ( cd "$ROOT/interface" && exec setsid nohup npm run dev -- --host 0.0.0.0 --port 3000 ) \
      > "$STATE/vite.log" 2>&1 < /dev/null &
  for _ in $(seq 1 15); do
    curl -s --max-time 3 http://127.0.0.1:3000/ >/dev/null 2>&1 && break; sleep 2
  done
  say "frontend: up on :3000"
}

self_check() {
  BASE="$(cat "$STATE/public_base.txt")"
  say "self-check…"
  # Token arrives as a curl config on stdin, never as -H on the command line:
  # argv is world-readable on this shared host (see start_tunnel). printf is a
  # shell builtin, so it does not become a token-carrying process either.
  RID=$(printf 'header = "X-Booth-Token: %s"\n' "${FW_DEMO_SUBMIT_TOKEN:-}" \
        | curl -K - -s -X POST "http://127.0.0.1:$PORT/submit" \
               -H 'Content-Type: application/json' \
               -d '{"goal":"booth self-check: a tiny film about a paper boat"}' \
        | "$PY" -c "import json,sys;print(json.load(sys.stdin)['run_id'])" 2>/dev/null)
  [ -n "$RID" ] || die "self-check submit failed"
  curl -s -o /dev/null -w "[booth]   public run page  HTTP %{http_code}\n" "$BASE/r/$RID"
  curl -s -o /dev/null -w "[booth]   public QR        HTTP %{http_code}\n" "$BASE/r/$RID/qr.png"
  curl -s -o /dev/null -w "[booth]   kiosk /api       HTTP %{http_code}\n" "http://127.0.0.1:3000/api/plan-stack"
  say "self-check run: $BASE/r/$RID (it will finish on its own)"
}

status() {
  echo "── booth status ──────────────────────────────"
  [ -s "$STATE/public_base.txt" ] && echo "public base : $(cat "$STATE/public_base.txt")"
  echo "tunnel      : $( [ -f "$STATE/tunnel.pid" ] && kill -0 "$(cat "$STATE/tunnel.pid")" 2>/dev/null && echo running || echo DOWN)"
  echo "frontend    : $( [ -n "$(port_pid 3000)" ] && echo ":3000 up" || echo DOWN)"
  # X-Booth-Admin from a stdin config rather than ?token= in the URL: a query
  # string is visible in argv AND is logged by the dispatcher on every request.
  if printf 'header = "X-Booth-Admin: %s"\n' "$(cat "$STATE/admin_token" 2>/dev/null)" \
       | curl -K - -s --max-time 3 "http://127.0.0.1:$PORT/admin" > "$STATE/.admin.json" 2>/dev/null; then
    "$PY" - <<PYEOF
import json
d=json.load(open("$STATE/.admin.json"))
ok=sum(1 for s in d["slots"] if s["backend_alive"] and s["director_alive"])
busy=[(s["slot"],s["run_id"]) for s in d["slots"] if s["busy"]]
routers={}
for s in d["slots"]: routers[s.get("router","?")]=routers.get(s.get("router","?"),0)+1
print(f'dispatcher  : :{$PORT} up — {ok}/{len(d["slots"])} slots healthy')
print(f'router mix  : {routers}')
print(f'busy        : {busy or "idle"} | queued: {d["queued"] or "none"} | real media: {d["real_media"]}')
PYEOF
  else
    echo "dispatcher  : DOWN"
  fi
  squeue -u "$USER" -h -n router-lora -o "gpu job     : %i %T on %R" 2>/dev/null | head -1 || true
  [ -s "$STATE/public_base.txt" ] && [ -s "$STATE/admin_token" ] && \
    echo "admin URL   : $(cat "$STATE/public_base.txt")/admin?token=$(cat "$STATE/admin_token")"
  echo "──────────────────────────────────────────────"
}

down() {
  P=$(port_pid "$PORT"); [ -n "$P" ] && { kill -TERM $P; say "dispatcher: TERM sent (slots stop with it)"; }
  P=$(port_pid 3000);    [ -n "$P" ] && { kill -9 $P;    say "frontend: stopped"; }
  # kill by RECORDED pid, never by command-line pattern: pkill -f with a
  # string that also appears in other processes' argv (watchers, even the
  # invoking shell) takes them down too — happened twice in this project.
  if [ -f "$STATE/tunnel.pid" ] && kill -0 "$(cat "$STATE/tunnel.pid")" 2>/dev/null; then
    kill "$(cat "$STATE/tunnel.pid")" 2>/dev/null && say "tunnel: stopped"
  fi
  rm -f "$STATE/tunnel.pid"
  sleep 3; say "down."
}

rotate_logs() {
  # Slot logs are appended across generations and the board polls the featured
  # slot every 2s, so they grow ~1MB/h forever (235MB piled up in two days of
  # development). Keep exactly one previous generation per file.
  for f in "$ROOT"/demo/logs/*.log "$STATE"/*.log; do
    [ -f "$f" ] || continue
    [ "$(stat -c%s "$f" 2>/dev/null || echo 0)" -gt 10485760 ] && { mv "$f" "$f.1"; say "rotated $(basename "$f")"; }
  done
  return 0
}

prune() {
  # runs/ is a DELIBERATE permanent archive — every pruned run is a handed-out
  # QR code that dies. Hence: explicit command, explicit age, never automatic.
  DAYS="${1:?usage: booth.sh prune <days> — deletes runs older than <days>}"
  N=$(find "$ROOT/demo/runs" -maxdepth 1 -mindepth 1 -type d -mtime +"$DAYS" | wc -l)
  find "$ROOT/demo/runs" -maxdepth 1 -mindepth 1 -type d -mtime +"$DAYS" -exec rm -rf {} +
  say "pruned $N run(s) older than $DAYS day(s) — their QR links are now dead"
}

case "${1:-}" in
  up)     preflight_python; load_env; ensure_tokens; rotate_logs; start_tunnel; discover_router; start_dispatcher; start_frontend; self_check; status ;;
  status) status ;;
  down)   down ;;
  prune)  prune "${2:-}" ;;
  *)      echo "usage: bash demo/booth.sh {up|status|down|prune <days>}"; exit 1 ;;
esac
