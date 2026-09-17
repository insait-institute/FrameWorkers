#!/usr/bin/env python3
"""Booth dispatcher: many visitors, one idea each, a QR code to walk away with.

WHY THIS EXISTS
---------------
``plan-stack-backend`` keeps its whole world in module-level singletons — one
PlanStackStateStore (one plan_steps dict, one execution pointer) and one global
Workspace. That design is correct for *one* pipeline at a time, which is what
``director_agent`` drives. It also means two visitors sharing one backend would
share one plan stack: their steps interleave and their artifacts land in the
same workspace, where the InputResolver happily recalls the wrong person's
storyboards.

So instead of refactoring the framework for multi-tenancy, this runs a POOL of
independent (backend + director) pairs — one visitor per pair — and hands each
submission a run_id. Nothing in agents/, director_agent/ or plan-stack-backend/
changes; this file is a deletable layer on top.

THE WALK-AWAY INSIGHT
---------------------
A visitor submits an idea and leaves. They do not care when their run *starts*,
only that the link eventually shows their film. That makes queueing invisible:
slot count controls throughput (films per hour), not responsiveness. Two slots
is a fine place to start.

STATE LIVES ON DISK, NOT IN MEMORY
----------------------------------
The QR points at ``/r/<run_id>``, which is rendered from
``runs/<run_id>/status.json`` and the media harvested next to it. A backend
crash, a slot recycle, or a full restart of this process does not invalidate a
single handed-out link.

SLOT RECYCLING (lazy)
---------------------
A slot is recycled (pair killed, workspace wiped, rebooted) right BEFORE the
next run is submitted to it, not right after the previous one finishes — so
the board keeps showing a finished film until the slot is genuinely needed,
instead of blanking the moment the run completes. The freshness check in
_run_one is what guarantees isolation: a run is never submitted onto a slot
whose plan stack isn't empty. Abnormal endings (timeout, dispatcher exception)
still recycle eagerly to kill any wedged director. A restart costs ~10s and is
far more trustworthy than any "clear the state" code path.

Run:
    python demo/dispatcher.py                    # mock media (default)
    FW_DEMO_SLOTS=4 python demo/dispatcher.py    # more concurrency

Media generation follows the pipeline's own default: mock unless
``FW_USE_REAL_MEDIA_GEN=1`` is exported for this process (it is inherited by
every slot). Keep it unset for booth rehearsals and frontend work.
"""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import queue
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import segno
from flask import Flask, abort, jsonify, redirect, request, send_file, send_from_directory

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = Path(__file__).resolve().parent
RUNS_DIR = Path(os.getenv("FW_DEMO_RUNS_DIR", str(DEMO_DIR / "runs")))
SLOT_WS_DIR = Path(os.getenv("FW_DEMO_SLOT_WS_DIR", str(REPO_ROOT / "_workspaces" / "slots")))

SLOT_COUNT = int(os.getenv("FW_DEMO_SLOTS", "2"))
SLOT_PORT_BASE = int(os.getenv("FW_DEMO_SLOT_PORT_BASE", "5010"))
DISPATCHER_PORT = int(os.getenv("FW_DEMO_PORT", "8080"))
# Public origin the QR encodes. At the booth this is the tunnel hostname.
PUBLIC_BASE = os.getenv("FW_DEMO_PUBLIC_BASE", f"http://localhost:{DISPATCHER_PORT}").rstrip("/")
PYTHON = os.getenv("FW_DEMO_PYTHON", sys.executable)
# OpenAI-compatible endpoint of the Qwen routing-LoRA server (…/v1). When set
# AND healthy at slot boot, the slot's director routes with the LoRA; when the
# GPU job is gone (preemption is a fact of life on this cluster), the slot
# falls back to Gemini automatically at its next recycle instead of dying.
ROUTER_URL = os.getenv("FW_DEMO_ROUTER_URL", "").rstrip("/")
ROUTER_MODEL = os.getenv("FW_DEMO_ROUTER_MODEL", "qwen3-8b")
# The visitor's line goes to the director VERBATIM. A booth-side framing prefix
# ("Make a short film: " + goal) was built and measured here on 2026-09-09, and
# then REMOVED — do not re-add it. It worked (67 booth-realistic inputs x 3
# samples, gemini-3.8-flash: 150/201 -> 195/201 plans produced a film by the
# run-time metric) but it is the wrong layer, three ways:
#   * It leaks. slot.submit() posts it as a sender_type=user message, and the
#     kiosk board renders /api/messages/list straight through, so the projector
#     showed the visitor's own bubble as "Make a short film: hello".
#   * It contaminates. /api/messages/create auto-persists any user message as
#     the [creative_brief] artifact, so every content agent downstream would
#     read a brief that literally begins "Make a short film: ".
#   * It overrides stated intent. "a story from my voice memo" (audio upload)
#     went from the illustrated-audiobook chain 3/3 unframed to a cine chain
#     3/3 framed, discarding the visitor's own recording as a mere premise.
# The failure it targeted — a thin brief routed to a lone story agent, which
# ships a JSON planning artifact and no video — is now handled where it belongs:
# director_agent/router.py rule 5 (a creative head implies its render tail),
# enforced in code for every routing model and without touching any prompt.
# Public-exposure hardening. Both are OPT-IN: unset means open (developer
# mode). booth.sh generates and wires them for the public deployment.
#   ADMIN_TOKEN  — required by /admin and /featured/<n> (?token= or X-Booth-Admin)
#   SUBMIT_TOKEN — required by every mutating route (X-Booth-Token header);
#                  the kiosk gets it injected by the Vite proxy, phones never
#                  need it (/r/* is read-only and stays public).
ADMIN_TOKEN = os.getenv("FW_DEMO_ADMIN_TOKEN", "")
SUBMIT_TOKEN = os.getenv("FW_DEMO_SUBMIT_TOKEN", "")
# Per-IP submission rate limit (the tunnel hands us the real client IP in
# CF-Connecting-IP; request.remote_addr is just localhost behind cloudflared).
RATE_LIMIT_PER_MIN = int(os.getenv("FW_DEMO_RATE_LIMIT", "6"))
# Guest uploads through a ONE-TIME invite QR that the operator mints on demand
# (/invite). The kiosk's own file inputs cannot work under the pool — they go to
# the featured slot via vite's proxy, not to the slot the visitor's run lands
# on — so multimodal input enters here instead and is pushed into the right
# slot by _run_one just before the brief. Exposure is the operator's choice:
# no invite, no upload surface; each invite dies on first use or after the TTL.
INVITE_TTL_SEC = int(os.getenv("FW_DEMO_INVITE_TTL_SEC", "600"))
UPLOAD_MAX_MB = int(os.getenv("FW_DEMO_UPLOAD_MAX_MB", "50"))
UPLOAD_MAX_FILES = int(os.getenv("FW_DEMO_UPLOAD_MAX_FILES", "6"))
UPLOAD_MAX_VIDEO_SEC = float(os.getenv("FW_DEMO_UPLOAD_MAX_VIDEO_SEC", "30"))
GOAL_MAX_CHARS = 500
# Visitor originals are deleted from demo/runs/<id>/uploads once the run ends
# (the pipeline keeps its own intake copies). Set 0 to keep them. NOTE: a
# display copy of each submission is staged into demo/runs/<id>/media by
# _stage_input_previews and is NOT covered by this flag — the visitor's own
# page shows what the visitor gave us, and that page outlives the run.
DELETE_UPLOADS_AFTER_RUN = os.getenv("FW_DEMO_DELETE_UPLOADS_AFTER_RUN", "1").strip().lower() not in {"0", "false", "no", "off"}

POLL_SECONDS = 2.0
SLOT_BOOT_TIMEOUT = 90.0
# A run that produces nothing for this long is declared stuck and its slot is
# reclaimed — a wedged slot must never take the booth down with it.
RUN_TIMEOUT_SECONDS = float(os.getenv("FW_DEMO_RUN_TIMEOUT", "2400"))

# "returned no plan" is what the director posts when planning itself fails
# (e.g. its routing LLM is unreachable). Without it here that run sat in
# "running" with 0/0 steps for the whole RUN_TIMEOUT (40 min) before the slot
# was reclaimed — the visitor's page just spun.
_TERMINAL_MARKERS = (
    "pipeline complete", "pipeline halted", "execution budget", "returned no plan",
)

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = (UPLOAD_MAX_MB * UPLOAD_MAX_FILES + 4) * 1024 * 1024


def _client_ip() -> str:
    return request.headers.get("CF-Connecting-IP") or request.remote_addr or "?"


_RATE_LOCK = threading.Lock()
_RATE_HITS: Dict[str, List[float]] = {}


def _rate_limited(ip: str) -> bool:
    now = time.time()
    with _RATE_LOCK:
        hits = [t for t in _RATE_HITS.get(ip, []) if now - t < 60]
        if len(hits) >= RATE_LIMIT_PER_MIN:
            _RATE_HITS[ip] = hits
            return True
        hits.append(now)
        _RATE_HITS[ip] = hits
        return False


def _check_submit_auth() -> None:
    """403 unless the caller carries the submit token (when one is set)."""
    if SUBMIT_TOKEN and request.headers.get("X-Booth-Token") != SUBMIT_TOKEN:
        abort(403, "submission requires the booth token")
    if _rate_limited(_client_ip()):
        abort(429, "too many submissions — slow down")


def _check_admin_auth() -> None:
    if ADMIN_TOKEN and request.args.get("token") != ADMIN_TOKEN \
            and request.headers.get("X-Booth-Admin") != ADMIN_TOKEN:
        abort(403)


def _check_staff_auth() -> None:
    """Admin token OR the kiosk's submit token. Minting a one-time invite is
    the same privilege as submitting one run, and the kiosk already carries the
    submit token (vite's proxy injects it), so its staff button can mint
    without ever seeing the admin token."""
    if not (ADMIN_TOKEN or SUBMIT_TOKEN):
        return
    if ADMIN_TOKEN and (request.args.get("token") == ADMIN_TOKEN
                        or request.headers.get("X-Booth-Admin") == ADMIN_TOKEN):
        return
    if SUBMIT_TOKEN and request.headers.get("X-Booth-Token") == SUBMIT_TOKEN:
        return
    abort(403)


# ---------------------------------------------------------------------------
# Run records — the on-disk contract the QR page reads
# ---------------------------------------------------------------------------


# --- Guest invites -----------------------------------------------------------
_INVITE_LOCK = threading.Lock()
_INVITES: Dict[str, Dict[str, Any]] = {}
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _invite_new() -> Dict[str, Any]:
    now = time.time()
    inv = {"token": secrets.token_urlsafe(12), "created_at": now,
           "expires_at": now + INVITE_TTL_SEC, "used_run_id": None}
    with _INVITE_LOCK:
        _INVITES[inv["token"]] = inv
    return dict(inv)


def _invite_state(tok: str) -> tuple:
    """(invite copy or None, state in {valid, used, expired, unknown})."""
    with _INVITE_LOCK:
        inv = _INVITES.get(tok)
        if inv is None:
            return None, "unknown"
        if inv["used_run_id"]:
            return dict(inv), "used"
        if time.time() > inv["expires_at"]:
            return dict(inv), "expired"
        return dict(inv), "valid"


def _invite_consume(tok: str, run_id: str) -> bool:
    with _INVITE_LOCK:
        inv = _INVITES.get(tok)
        if inv is None or inv["used_run_id"] or time.time() > inv["expires_at"]:
            return False
        inv["used_run_id"] = run_id
        return True


def _safe_filename(name: str) -> str:
    base = _UNSAFE.sub("_", os.path.basename(name or "")).strip("._") or "file"
    return base[:80]


def _media_kind(mime: str) -> str:
    return mime.split("/", 1)[0] if mime and "/" in mime else ""


def _video_seconds(path: Path) -> Optional[float]:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        return float(out.stdout.strip()) if out.returncode == 0 and out.stdout.strip() else None
    except Exception:  # noqa: BLE001 — probing is best-effort
        return None


def _push_uploads(slot: "Slot", run_id: str) -> int:
    """Send a run's guest uploads into ITS slot's workspace (raw_pending). Must
    run before the brief is posted: the director reads pending uploads when it
    plans and prepends the Intake steps. Returns the number pushed."""
    updir = run_dir(run_id) / "uploads"
    manifest = (read_status(run_id) or {}).get("uploads") or []
    if not manifest or not updir.is_dir():
        return 0
    n = 0
    for entry in manifest:
        f = updir / str(entry.get("stored") or "")
        if not f.is_file():
            continue
        body = {"mime": entry.get("mime") or "application/octet-stream",
                "filename": entry.get("name") or f.name,
                "data_b64": base64.b64encode(f.read_bytes()).decode("ascii")}
        r = requests.post(f"{slot.base_url}/api/workspace/upload", json=body, timeout=300)
        if r.status_code >= 400:
            raise RuntimeError(f"slot{slot.index} rejected {f.name}: HTTP {r.status_code} {r.text[:200]}")
        n += 1
    return n


# A submission is already capped at UPLOAD_MAX_MB; the ceiling here is the
# second guard for the copy that PERSISTS with the run page.
_INPUT_PREVIEW_MAX_BYTES = 60 * 1024 * 1024


def _stage_input_previews(run_id: str) -> List[Dict[str, Any]]:
    """Copy a run's guest uploads into runs/<id>/media so its page can show them.

    The visitor's own photo/clip/recording is never a workspace *product* —
    it is registered with ``agent_id="user"`` and no ``step_id``, which is
    exactly what _harvest_incremental skips — so without this it appears
    nowhere on the phone page. The staging copy also has to exist here rather
    than be read from ``uploads/``: that directory is wiped by
    _cleanup_uploads when the run ends, while the run page lives on.

    Returns the ``inputs`` rows for status.json: ``{name, mime, file}``, with
    ``file`` empty for anything too large to keep (listed by name only).
    """
    updir = run_dir(run_id) / "uploads"
    manifest = (read_status(run_id) or {}).get("uploads") or []
    if not manifest:
        return []
    media_dir = run_dir(run_id) / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for entry in manifest:
        stored = str(entry.get("stored") or "")
        src = updir / stored
        row = {
            "name": str(entry.get("name") or stored),
            "mime": str(entry.get("mime") or ""),
            "file": "",
        }
        if src.is_file() and src.stat().st_size <= _INPUT_PREVIEW_MAX_BYTES:
            dest = media_dir / f"input_{stored}"
            if not dest.is_file():
                shutil.copy2(src, dest)
            row["file"] = f"media/{dest.name}"
        rows.append(row)
    return rows


def _cleanup_uploads(run_id: str) -> None:
    if not DELETE_UPLOADS_AFTER_RUN:
        return
    updir = run_dir(run_id) / "uploads"
    if updir.is_dir():
        shutil.rmtree(updir, ignore_errors=True)


def run_dir(run_id: str) -> Path:
    return RUNS_DIR / run_id


# read-modify-write on status.json happens from several threads at once (the
# run's own worker plus the queue-position refresher), so it is serialised and
# each writer gets its own temp file. Sharing one fixed ".tmp" name let one
# thread rename the file out from under another mid-write.
_STATUS_LOCK = threading.Lock()


def write_status(run_id: str, **fields: Any) -> None:
    """Merge fields into runs/<id>/status.json (atomic replace, thread-safe)."""
    d = run_dir(run_id)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "status.json"
    with _STATUS_LOCK:
        current: Dict[str, Any] = {}
        if path.is_file():
            try:
                current = json.loads(path.read_text())
            except Exception:
                current = {}
        current.update(fields)
        # run_id is owned by the file, never by a caller kwarg (passing it as
        # one collided with the positional argument).
        current["run_id"] = run_id
        current["updated_at"] = time.time()
        tmp = path.with_name(f"status.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(current, ensure_ascii=False, indent=2))
        tmp.replace(path)


def read_status(run_id: str) -> Optional[Dict[str, Any]]:
    path = run_dir(run_id) / "status.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Port allocation
# ---------------------------------------------------------------------------


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", port))
            return True
        except OSError:
            return False


def pick_ports(count: int, base: int, *, span: int = 200) -> List[int]:
    """Find ``count`` free ports at or above ``base``.

    Slot ports must be probed, not assumed. The nasty failure this prevents:
    an ORPHAN backend from a previous dispatcher (SIGKILL skips the cleanup
    path) is still listening on the slot's port. The new slot's own child dies
    on bind, but ``_await_backend`` sees HTTP 200 from the orphan and declares
    the slot healthy — so the slot silently drives someone else's process,
    with a different workspace root. Skipping occupied ports removes the whole
    class of confusion, and it also keeps us clear of 3000/5002/8080 or
    anything else the operator happens to be running.
    """
    ports: List[int] = []
    for candidate in range(base, base + span):
        if _port_free(candidate):
            ports.append(candidate)
            if len(ports) == count:
                return ports
    raise RuntimeError(
        f"could not find {count} free ports in [{base}, {base + span}) — "
        f"something is holding that range"
    )


# ---------------------------------------------------------------------------
# Slot: one (backend + director) pair
# ---------------------------------------------------------------------------


def _router_healthy() -> bool:
    if not ROUTER_URL:
        return False
    health = ROUTER_URL[: -len("/v1")] + "/health" if ROUTER_URL.endswith("/v1") else ROUTER_URL + "/health"
    try:
        r = requests.get(health, timeout=3)
        return r.status_code == 200 and r.json().get("ok") is True
    except Exception:
        return False


def _desired_router(healthy: Optional[bool] = None) -> str:
    """The router label a slot booted RIGHT NOW would get.

    Single source of truth for both the boot-time decision (``Slot._child_env``)
    and the pre-submit staleness check (``Slot.router_stale``), so the two can
    never disagree. ``healthy`` lets tests pin the probe result; production
    callers leave it None and probe.
    """
    if healthy is None:
        healthy = _router_healthy()
    if healthy:
        return ROUTER_MODEL
    return "gemini (fallback)" if ROUTER_URL else "gemini"


@dataclass
class Slot:
    index: int
    port: int
    backend: Optional[subprocess.Popen] = None
    director: Optional[subprocess.Popen] = None
    busy: bool = False
    run_id: Optional[str] = None
    router: str = "gemini"
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def workspace(self) -> Path:
        return SLOT_WS_DIR / f"slot{self.index}"

    # -- process lifecycle -------------------------------------------------

    def _child_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        env["FW_BACKEND_PORT"] = str(self.port)
        env["BACKEND_BASE_URL"] = self.base_url
        env["FW_WORKSPACE_ROOT"] = str(self.workspace)
        env.setdefault("LOG_LEVEL", "INFO")
        # Routing always runs the bare CORE prompt (the prompt-scaffold
        # machinery was removed from this codebase). Routing accuracy comes
        # from the Qwen routing LoRA — wired here per slot GENERATION: probe
        # the LoRA server at boot/recycle and only then point the director at
        # it, so a preempted GPU job degrades the booth to Gemini routing
        # (known cost: terminal CompositorAgent dropped on ~2/5 plain briefs)
        # instead of taking it down. Recovery is likewise automatic at the
        # next recycle once the server is back.
        self.router = _desired_router()
        if self.router == ROUTER_MODEL:
            env["DIRECTOR_ROUTING_MODEL"] = ROUTER_MODEL
            env["LOCAL_TEXT_BASE_URL"] = ROUTER_URL
            env.setdefault("LOCAL_TEXT_API_KEY", "dummy")
            # The router's default 32768 max_tokens is Qwen3-8B's whole
            # context window; 1024 matches how the LoRA was evaluated.
            env["DIRECTOR_ROUTING_CHAT_JSON_MAX_TOKENS"] = "1024"
        else:
            env.pop("DIRECTOR_ROUTING_MODEL", None)
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def router_stale(self, healthy: Optional[bool] = None) -> bool:
        """True when the router this pair was BOOTED with no longer matches
        reality: the LoRA job was preempted since (its director would now fail
        planning against a dead URL) or came back (we'd sit on Gemini for no
        reason). The boot-time probe alone is not enough — idle slots never
        recycle, so 40 slots booted while the LoRA was up were still pointing
        at it a day after it died (2026-09-04). One 3s probe per run
        assignment, in ``_run_one``; no background poller."""
        return _desired_router(healthy) != self.router

    def start(self) -> None:
        """Boot a clean pair. Workspace is wiped first — see module docstring."""
        self.stop()
        if self.workspace.exists():
            shutil.rmtree(self.workspace, ignore_errors=True)
        self.workspace.mkdir(parents=True, exist_ok=True)
        logs = DEMO_DIR / "logs"
        logs.mkdir(exist_ok=True)
        env = self._child_env()

        self.backend = subprocess.Popen(
            [PYTHON, "run.py"],
            cwd=str(REPO_ROOT / "plan-stack-backend"),
            env=env,
            stdout=open(logs / f"slot{self.index}_backend.log", "ab"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._await_backend()
        self.director = subprocess.Popen(
            [PYTHON, "-u", "director_agent/run.py"],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=open(logs / f"slot{self.index}_director.log", "ab"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        print(
            f"[slot{self.index}] up on {self.base_url} "
            f"(backend pid={self.backend.pid}, director pid={self.director.pid}, "
            f"router={self.router})",
            flush=True,
        )

    def _await_backend(self) -> None:
        """Wait for OUR child to answer — not merely for *something* to answer.

        Checking only for HTTP 200 would accept a stranger on the port (see
        ``pick_ports``); so the child's liveness is checked on every tick and a
        dead child fails fast instead of after the full timeout.
        """
        deadline = time.time() + SLOT_BOOT_TIMEOUT
        while time.time() < deadline:
            if self.backend is not None and self.backend.poll() is not None:
                raise RuntimeError(
                    f"slot{self.index} backend exited with code "
                    f"{self.backend.returncode} before serving "
                    f"{self.base_url} — see demo/logs/slot{self.index}_backend.log "
                    f"(port already in use?)"
                )
            try:
                r = requests.get(f"{self.base_url}/api/plan-stack", timeout=3)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError(f"slot{self.index} backend did not come up on {self.base_url}")

    def stop(self) -> None:
        for proc in (self.director, self.backend):
            if proc and proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
        self.director = None
        self.backend = None

    def recycle(self) -> None:
        print(f"[slot{self.index}] recycling", flush=True)
        self.start()

    # -- pipeline interaction ---------------------------------------------

    def submit(self, goal: str) -> None:
        requests.post(
            f"{self.base_url}/api/messages/create",
            json={"content": goal, "sender_type": "user"},
            timeout=15,
        ).raise_for_status()

    def steps(self) -> List[Dict[str, Any]]:
        try:
            r = requests.get(f"{self.base_url}/api/steps/list", timeout=5)
            return r.json() if r.status_code == 200 else []
        except Exception:
            return []

    def messages(self) -> List[Dict[str, Any]]:
        try:
            r = requests.get(f"{self.base_url}/api/messages/list", timeout=5)
            data = r.json() if r.status_code == 200 else []
            return data if isinstance(data, list) else data.get("messages", [])
        except Exception:
            return []

    def workspace_files(self) -> List[Dict[str, Any]]:
        try:
            r = requests.get(f"{self.base_url}/api/assistant/workspace/files", timeout=10)
            data = r.json() if r.status_code == 200 else []
            return data if isinstance(data, list) else data.get("files", [])
        except Exception:
            return []

    def download(self, path: str, dest: Path) -> bool:
        try:
            r = requests.get(
                f"{self.base_url}/api/assistant/workspace/file",
                params={"path": path},
                timeout=120,
            )
            if r.status_code != 200 or not r.content:
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.content)
            return True
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Pool + queue
# ---------------------------------------------------------------------------


class Pool:
    def __init__(self, count: int) -> None:
        ports = pick_ports(count, SLOT_PORT_BASE)
        if ports != list(range(SLOT_PORT_BASE, SLOT_PORT_BASE + count)):
            print(f"[dispatcher] some ports were busy — using {ports}", flush=True)
        self.slots = [Slot(index=i, port=ports[i]) for i in range(count)]
        self.pending: "queue.Queue[str]" = queue.Queue()
        self.queue_order: List[str] = []
        self.order_lock = threading.Lock()

    def boot(self) -> None:
        """Boot every slot, or none: a half-booted pool is worse than no booth.

        Booted in parallel because each slot waits ~8s for its backend to
        answer; serially that is 8s x N, which at 50 slots is seven minutes of
        staring at nothing. The starts are independent (own port, own
        workspace), so there is nothing to serialise.
        """
        errors: List[str] = []
        err_lock = threading.Lock()

        def boot_one(slot: Slot) -> None:
            try:
                slot.start()
            except Exception as exc:  # noqa: BLE001 — collected, raised below
                with err_lock:
                    errors.append(f"slot{slot.index}: {exc}")

        threads = [threading.Thread(target=boot_one, args=(s,)) for s in self.slots]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        if errors:
            for line in errors:
                print(f"[dispatcher] FATAL: {line}", flush=True)
            for s in self.slots:
                s.stop()
            raise RuntimeError(f"{len(errors)}/{len(self.slots)} slots failed to boot")

    def enqueue(self, run_id: str) -> int:
        with self.order_lock:
            self.queue_order.append(run_id)
            position = len(self.queue_order)
        self.pending.put(run_id)
        return position

    def queue_position(self, run_id: str) -> Optional[int]:
        with self.order_lock:
            if run_id in self.queue_order:
                return self.queue_order.index(run_id) + 1
            return None

    def _drop_from_queue(self, run_id: str) -> None:
        with self.order_lock:
            if run_id in self.queue_order:
                self.queue_order.remove(run_id)

    def free_slot(self) -> Optional[Slot]:
        for s in self.slots:
            with s.lock:
                if not s.busy:
                    s.busy = True
                    return s
        return None

    def release(self, slot: Slot) -> None:
        with slot.lock:
            slot.busy = False
            slot.run_id = None


POOL = Pool(SLOT_COUNT)


# ---------------------------------------------------------------------------
# Worker: assign queued runs to slots, mirror progress, harvest, recycle
# ---------------------------------------------------------------------------


def _terminal_message(messages: List[Dict[str, Any]]) -> Optional[str]:
    for m in reversed(messages):
        content = str(m.get("content") or "").lower()
        for marker in _TERMINAL_MARKERS:
            if marker in content:
                return str(m.get("content"))
    return None


def _intents_to_english(intents: List[str]) -> List[str]:
    """Translate plan intents to English FOR DISPLAY ONLY.

    The pipeline receives the visitor's words verbatim (owner's rule: no
    translation of the goal — a Chinese brief may rightly yield a Chinese
    film). But the intents are the framework EXPLAINING ITSELF, and the QR
    page shows them to an international audience, so they are Englished at
    the display boundary — in status.json — not in anything an agent reads.
    One batched LLM call per plan; on any failure the originals pass through.
    """
    try:
        import asyncio
        import sys as _sys

        if str(REPO_ROOT) not in _sys.path:
            _sys.path.insert(0, str(REPO_ROOT))
        from inference.clients import LLMClient

        out = asyncio.run(
            LLMClient().chat_json(
                system_prompt=(
                    "Translate each item into natural English (keep already-"
                    "English items unchanged). Reply with JSON only: "
                    '{"english": ["<item 1>", ...]} — same order, same count.'
                ),
                user_prompt=json.dumps(intents, ensure_ascii=False),
                model=os.getenv("INFERENCE_DEFAULT_MODEL", "gemini-flash-latest"),
                max_tokens=2048,
            )
        )
        eng = (out or {}).get("english")
        if isinstance(eng, list) and len(eng) == len(intents):
            return [str(x) for x in eng]
    except Exception as exc:  # noqa: BLE001
        print(f"[dispatcher] intent translation failed, passing through: {exc}", flush=True)
    return intents


def _has_cjk(text: str) -> bool:
    return any(ord(c) >= 0x2E80 for c in str(text or ""))


def _compact_feed(messages: List[Dict[str, Any]], keep: int = 30) -> List[Dict[str, Any]]:
    """Chat feed for the phone page: last N messages, prefix-stripped."""
    out: List[Dict[str, Any]] = []
    for m in messages[-keep:]:
        text = str(m.get("content") or "").strip()
        if not text:
            continue
        who = "you"
        # Messages before 2026-09-09 carried a "[DirectorAgent]" text tag; new ones
        # rely on sender_type alone. Keep stripping so archived runs render clean.
        if text.startswith("[DirectorAgent]"):
            who = "director"
            text = text[len("[DirectorAgent]"):].strip()
        elif str(m.get("sender_type") or "") != "user":
            who = "director"
        out.append({"who": who, "text": text[:240]})
    return out


def _progress(steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(steps)
    done = sum(1 for s in steps if str(s.get("status")).upper() == "COMPLETED")
    current = None
    for s in steps:
        if str(s.get("status")).upper() == "IN_PROGRESS":
            desc = s.get("description") or {}
            current = desc.get("agent_id") if isinstance(desc, dict) else None
            break
    plan = []
    for s in steps:
        desc = s.get("description") or {}
        plan.append(
            {
                "agent_id": (desc.get("agent_id") if isinstance(desc, dict) else None),
                "intent": (desc.get("intent") if isinstance(desc, dict) else None),
                "status": s.get("status"),
            }
        )
    return {"steps_total": total, "steps_done": done, "current_agent": current, "plan": plan}


_HARVEST_MIME_PREFIXES = ("image/", "video/", "audio/", "text/", "application/json")
_HARVEST_MAX_BYTES = 100 * 1024 * 1024


def _harvest_incremental(
    slot: Slot, run_id: str, collected: Dict[str, Dict[str, Any]]
) -> None:
    """Pull newly-appeared workspace artifacts into runs/<id>/media/."""
    media_dir = run_dir(run_id) / "media"
    for f in slot.workspace_files():
        filename = str(f.get("filename") or "")
        agent_id = str(f.get("agent_id") or "")
        mime = str(f.get("mime") or "")
        if not filename or filename in collected or agent_id in ("", "user"):
            continue
        if not any(mime.startswith(x) for x in _HARVEST_MIME_PREFIXES):
            continue
        dest = media_dir / filename
        if not dest.is_file() and not slot.download(str(f.get("path")), dest):
            continue
        if dest.stat().st_size > _HARVEST_MAX_BYTES:
            dest.unlink(missing_ok=True)
            continue
        collected[filename] = {
            "agent_id": agent_id,
            "file": f"media/{filename}",
            "filename": filename,
            "mime": mime,
            "caption": str(f.get("caption") or "")[:200],
        }


def _harvest(slot: Slot, run_id: str, *, with_video: bool = True) -> Dict[str, Any]:
    """Copy the deliverable + stills next to status.json so the run outlives the slot.

    ``with_video=False`` harvests the stills only. A run that FAILED partway has
    usually already drawn its anchors and storyboard sheets, and the booth's job
    is to hand the visitor SOMETHING rather than a bare error string — so the
    failure path calls this too, and only the film itself is missing.
    """
    files = slot.workspace_files()
    media_dir = run_dir(run_id) / "media"
    video: Optional[str] = None
    stills: List[str] = []

    def rank(entry: Dict[str, Any]) -> int:
        name = str(entry.get("filename") or "")
        if "compositor_final" in name:
            return 0
        if "clip_final" in name:
            return 1
        return 2

    videos = sorted(
        [f for f in files if str(f.get("mime") or "").startswith("video/")], key=rank
    ) if with_video else []
    if videos:
        best = videos[0]
        dest = media_dir / "film.mp4"
        if slot.download(str(best.get("path")), dest):
            video = "media/film.mp4"

    for f in files:
        if not str(f.get("mime") or "").startswith("image/"):
            continue
        name = str(f.get("filename") or "")
        if "storyboard" not in name:
            continue
        dest = media_dir / name
        if slot.download(str(f.get("path")), dest):
            stills.append(f"media/{name}")
        if len(stills) >= 6:
            break

    return {"video": video, "stills": sorted(stills)}


def _run_one(slot: Slot, run_id: str) -> None:
    status = read_status(run_id) or {}
    goal = status.get("goal", "")

    # Never submit onto a slot that isn't provably a FRESH generation: its own
    # child alive AND an empty plan stack. A stale backend (previous run's
    # stack, or a stranger process adopted across a restart) makes the
    # InputResolver recall someone else's artifacts — or nothing at all.
    def _slot_is_fresh() -> bool:
        alive = slot.backend is not None and slot.backend.poll() is None
        return alive and slot.steps() == []

    if not _slot_is_fresh():
        print(f"[slot{slot.index}] not fresh before run {run_id} — recycling first", flush=True)
        slot.recycle()
        if not _slot_is_fresh():
            write_status(run_id, state="failed", error=f"slot{slot.index} unusable after recycle")
            _write_result_page(run_id)
            return
    elif slot.router_stale():
        # Fresh generation, but its director points at a router that has since
        # died (or one has since appeared). Recycling re-probes and re-wires.
        print(
            f"[slot{slot.index}] router state stale ({slot.router!r} at boot) — "
            f"recycling before run {run_id}",
            flush=True,
        )
        slot.recycle()
        if not _slot_is_fresh():
            write_status(run_id, state="failed", error=f"slot{slot.index} unusable after recycle")
            _write_result_page(run_id)
            return

    started = time.time()
    write_status(run_id, state="running", slot=slot.index, started_at=started, queue_position=None)
    POOL._drop_from_queue(run_id)

    # Guest uploads (see /g/<invite>) go into THIS slot before the brief lands,
    # so the planner sees them as pending uploads and prepends the Intake steps.
    try:
        n_up = _push_uploads(slot, run_id)
    except Exception as exc:  # noqa: BLE001
        write_status(run_id, state="failed", error=f"upload to slot failed: {exc}")
        _write_result_page(run_id)
        return
    if n_up:
        print(f"[slot{slot.index}] pushed {n_up} guest upload(s) for run {run_id}", flush=True)
    # Staged before the brief is submitted, so the page shows the visitor's own
    # material from the first poll — not only once the run finishes.
    staged = _stage_input_previews(run_id)
    if staged:
        write_status(run_id, inputs=staged)

    try:
        slot.submit(goal)
    except Exception as exc:
        write_status(run_id, state="failed", error=f"submit failed: {exc}")
        return

    last_change = time.time()
    last_signature: Optional[str] = None
    collected: Dict[str, Dict[str, Any]] = {}
    intent_en: Dict[str, str] = {}
    while True:
        steps = slot.steps()
        prog = _progress(steps)
        messages = slot.messages()
        # Mirror the director's broadcasts to disk so the phone page can show
        # the same conversation the kiosk board shows — the phone only ever
        # reads status.json, never a slot's memory.
        prog["feed"] = _compact_feed(messages)
        # English the intents for display (cache: intents are stable once
        # planned; a replan introduces new ones and only those get translated).
        pending = [
            str(p.get("intent")) for p in prog["plan"]
            if p.get("intent") and _has_cjk(p["intent"]) and str(p["intent"]) not in intent_en
        ]
        if pending:
            for src, dst in zip(pending, _intents_to_english(pending)):
                intent_en[src] = dst
        for p in prog["plan"]:
            src = str(p.get("intent") or "")
            if src in intent_en:
                p["intent_original"] = src
                p["intent"] = intent_en[src]
        # Harvest intermediate artifacts AS THEY APPEAR, not only at the end:
        # the phone page lets a visitor open each finished step and look at
        # what it produced, and the slot's workspace is gone once the slot is
        # recycled — disk next to status.json is the only place that survives.
        _harvest_incremental(slot, run_id, collected)
        by_agent: Dict[str, List[Dict[str, Any]]] = {}
        for entry in collected.values():
            by_agent.setdefault(str(entry.get("agent_id")), []).append(
                {k: entry[k] for k in ("file", "filename", "mime", "caption")}
            )
        for step in prog["plan"]:
            step["artifacts"] = sorted(
                by_agent.get(str(step.get("agent_id")), []), key=lambda a: a["filename"]
            )
        signature = json.dumps(prog, sort_keys=True)
        if signature != last_signature:
            last_signature = signature
            last_change = time.time()
            write_status(run_id, elapsed=round(time.time() - started, 1), **prog)

        terminal = _terminal_message(messages)
        if terminal:
            ok = "complete" in terminal.lower()
            # A failed run still shows what it drew (see _harvest): the visitor
            # came for a film and must not leave with only an error string.
            media = _harvest(slot, run_id, with_video=ok)
            write_status(
                run_id,
                state="done" if ok else "failed",
                terminal_message=terminal,
                elapsed=round(time.time() - started, 1),
                **media,
                **prog,
            )
            _write_result_page(run_id)
            return

        if time.time() - last_change > RUN_TIMEOUT_SECONDS:
            write_status(
                run_id,
                state="failed",
                error=f"no progress for {RUN_TIMEOUT_SECONDS:.0f}s — slot reclaimed",
                elapsed=round(time.time() - started, 1),
            )
            _write_result_page(run_id)
            return

        time.sleep(POLL_SECONDS)


def _serve(slot: Slot, run_id: str) -> None:
    """Own one run end to end on one slot, then hand the slot back.

    Recycling is LAZY on the happy path: a cleanly finished run's backend is
    left alive so the board keeps showing the completed plan until the slot is
    actually needed again — the screen clearing the instant a film finished
    read as data loss to the operator. Isolation is not weakened: _run_one
    refuses to submit onto a non-fresh slot and recycles it first, so the next
    visitor still starts on a clean generation. Only an abnormal end (timeout,
    dispatcher-side exception) recycles eagerly, because a wedged run may have
    left a director mid-execution, still burning LLM calls in the background.
    """
    eager_recycle = True
    try:
        _run_one(slot, run_id)
        state = (read_status(run_id) or {}).get("state")
        terminal = str((read_status(run_id) or {}).get("terminal_message") or "")
        # done / cleanly halted → the director is idle-polling; keep it alive.
        eager_recycle = not (state == "done" or "halted" in terminal.lower()
                             or "complete" in terminal.lower())
    except Exception as exc:  # noqa: BLE001 — a bad run must not kill the booth
        write_status(run_id, state="failed", error=str(exc))
        _write_result_page(run_id)
    finally:
        POOL._drop_from_queue(run_id)
        _cleanup_uploads(run_id)
        if eager_recycle:
            try:
                slot.recycle()
            except Exception as exc:  # noqa: BLE001
                print(f"[slot{slot.index}] recycle failed: {exc}", flush=True)
        POOL.release(slot)
        _refresh_queue_positions()


def worker_loop() -> None:
    """Hand each queued run to a free slot IN ITS OWN THREAD.

    Running ``_run_one`` inline here would serialise the whole booth: the
    dispatcher would hold the next visitor at the door while one slot works,
    leaving every other slot idle. The point of the pool is that slot N and
    slot M advance at the same time.
    """
    while True:
        run_id = POOL.pending.get()
        slot = None
        while slot is None:
            slot = POOL.free_slot()
            if slot is None:
                _refresh_queue_positions()
                time.sleep(1.0)
        slot.run_id = run_id
        threading.Thread(target=_serve, args=(slot, run_id), daemon=True).start()


def _refresh_queue_positions() -> None:
    with POOL.order_lock:
        snapshot = list(POOL.queue_order)
    for pos, rid in enumerate(snapshot, start=1):
        st = read_status(rid)
        if st and st.get("state") == "queued":
            write_status(rid, queue_position=pos)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

_PAGE_CSS = """
:root{--bg:#eaeef7;--card:#fff;--ink:#12141a;--muted:#6b7180;--line:#e2e6f0;--accent:#3b5bdb}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,"Helvetica Neue",Arial,sans-serif;
  line-height:1.55;-webkit-font-smoothing:antialiased}
.wrap{max-width:760px;margin:0 auto;padding:28px 20px 64px}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:22px;margin:16px 0}
h1{font-size:21px;margin:0 0 6px}
.sub{color:var(--muted);font-size:14px;margin:0}
.mono{font-family:ui-monospace,"SF Mono","JetBrains Mono",Menlo,Consolas,monospace}
textarea{width:100%;min-height:130px;padding:13px;border:1px solid var(--line);border-radius:12px;
  font:inherit;resize:vertical}
button{background:var(--accent);color:#fff;border:0;border-radius:11px;padding:12px 22px;
  font:inherit;font-weight:600;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
.goal{background:#f4f6fc;border-radius:12px;padding:13px;font-size:14.5px}
.bar{height:8px;background:#e7ebf5;border-radius:99px;overflow:hidden;margin:14px 0 8px}
.bar>i{display:block;height:100%;background:var(--accent);transition:width .4s}
ol.plan{list-style:none;padding:0;margin:12px 0 0}
ol.plan li{display:flex;gap:10px;align-items:baseline;padding:7px 0;border-top:1px solid var(--line);font-size:14px}
ol.plan li:first-child{border-top:0}
.dot{width:8px;height:8px;border-radius:99px;background:#c9cfdd;flex:0 0 8px;translate:0 -1px}
.dot.done{background:#2f9e44}.dot.run{background:var(--accent)}
.agent{font-family:ui-monospace,"SF Mono",Menlo,monospace;font-size:13px}
.state{margin-left:auto;color:var(--muted);font-size:12px}
video{width:100%;border-radius:12px;background:#000}
.stills{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:9px;margin-top:12px}
.stills img{width:100%;border-radius:9px;display:block}
.qr{text-align:center}
.qr img{width:210px;height:210px;image-rendering:pixelated}
.hint{color:var(--muted);font-size:13px}
a{color:var(--accent)}
"""


def _page(title: str, body: str, refresh: Optional[int] = None) -> str:
    meta = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">{meta}
<title>{title}</title><style>{_PAGE_CSS}</style></head><body><div class="wrap">{body}</div></body></html>"""


@app.get("/")
def index() -> Any:
    """No standalone submit page: the Vue interface is the only kiosk UI
    (it submits through the /api proxy and shows the QR ticket itself), and
    the dispatcher's old form + /booth flow duplicated it — dead surfaces
    invite drift, so they were removed rather than kept as a spare. The
    dispatcher keeps only what nothing else can serve: /r/<id> for phones,
    /wall for the projector, /submit as the programmatic API, /admin.
    """
    return redirect("/wall", code=302)


GUEST_PAGE = '<!doctype html><html lang="en"><head><meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1"><title>FrameWorkers · your film</title>\n<style>\n:root{--bg:#0b0d12;--card:#151924;--fg:#e8ebf2;--muted:#8b93a7;--accent:#f5b942}\nbody{margin:0;background:var(--bg);color:var(--fg);font:16px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}\nmain{max-width:560px;margin:0 auto;padding:20px 16px 48px}\nh1{font-size:22px;margin:8px 0 4px}.sub{color:var(--muted);margin:0 0 18px;font-size:14px}\nlabel{display:block;font-weight:600;margin:16px 0 6px}\ntextarea{width:100%;box-sizing:border-box;min-height:110px;border-radius:10px;border:1px solid #2a3040;background:var(--card);color:var(--fg);padding:12px;font:inherit}\ninput[type=file]{display:block;width:100%;color:var(--muted)}\n.hint{color:var(--muted);font-size:13px;margin-top:6px}\nbutton{margin-top:22px;width:100%;padding:14px;border:0;border-radius:12px;background:var(--accent);color:#1a1200;font:600 17px system-ui;cursor:pointer}\nbutton:disabled{opacity:.5}.msg{margin-top:14px;padding:12px;border-radius:10px;background:var(--card);color:var(--muted)}\n.bad{color:#ff8a8a}.dead{text-align:center;padding:60px 16px;color:var(--muted)}button.add{margin-top:0;background:var(--card);color:var(--fg);border:1px dashed #3a4256;font-weight:600}.list{list-style:none;padding:0;margin:0}.list li{display:flex;justify-content:space-between;align-items:center;gap:8px;background:var(--card);border-radius:8px;padding:8px 10px;margin-top:6px;font-size:14px;color:var(--fg);word-break:break-all}.list .rm{width:auto;margin:0;padding:0 6px;background:none;color:var(--muted);font-size:18px;line-height:1}\n</style></head><body><main>\n__BODY__\n</main></body></html>'
GUEST_FORM = ('<h1>Make a one-minute film</h1>\n'
 '<p class="sub">Type your idea. Optionally add photos, a short clip or a sound — they are used as <b>inspiration and style reference</b> for the film.<br>输入你的想法；可选上传照片 / 短视频 / 声音，作为灵感与风格参考。</p>\n'
 '<form id="f" novalidate>\n'
 '<label for="goal">Your idea / 你的想法</label>\n'
 '<textarea id="goal" name="goal" maxlength="__GOAL_MAX__" placeholder="A lighthouse keeper on the last night before the light goes automatic…"></textarea>\n'
 '<label>Photos · video · sound (optional) / 照片 · 视频 · 声音（可选）</label>\n'
 '<input id="files" type="file" multiple accept="image/*,video/*,audio/*" style="display:none">\n'
 '<button id="add" type="button" class="add">＋ Add photos / video / sound · 添加素材</button>\n'
 '<ul id="list" class="list"></ul>\n'
 '<div class="hint">Up to __MAX_FILES__ files, __MAX_MB__ MB each; video ≤ __MAX_VIDEO__ s. Tap “Add” again for more. 可多次添加。</div>\n'
 '<button id="go" type="submit">Make my film →</button>\n'
 '<div id="msg" class="msg" hidden></div>\n'
 '</form>\n'
 '<script>\n'
 "const f=document.getElementById('f'),msg=document.getElementById('msg'),go=document.getElementById('go'),goal=document.getElementById('goal'),\n"
 "      inp=document.getElementById('files'),add=document.getElementById('add'),list=document.getElementById('list');\n"
 'const MAX_MB=__MAX_MB__,MAX_FILES=__MAX_FILES__;let picked=[];\n'
 "function say(t,bad){msg.hidden=false;msg.textContent=t;msg.className='msg'+(bad?' bad':'')}\n"
 "function fmt(n){return n>1048576?(n/1048576).toFixed(1)+' MB':Math.max(1,Math.round(n/1024))+' KB'}\n"
 "function kind(x){const t=x.type||'';if(/^image\\//.test(t))return 'photo';if(/^video\\//.test(t))return 'video';if(/^audio\\//.test(t))return 'sound';return (x.name.split('.').pop()||'file').toLowerCase()}\n"
 "function render(){list.innerHTML='';picked.forEach((x,i)=>{const li=document.createElement('li');\n"
 "  li.innerHTML='<span></span><button type=\"button\" class=\"rm\" aria-label=\"remove\">×</button>';\n"
 "  li.firstChild.textContent=kind(x)+' · '+x.name+' · '+fmt(x.size);\n"
 "  li.lastChild.onclick=()=>{picked.splice(i,1);render()};list.appendChild(li)});\n"
 "  add.textContent=picked.length?'＋ Add more · 再添加':'＋ Add photos / video / sound · 添加素材'}\n"
 "add.onclick=()=>{inp.value='';inp.click()};\n"
 "inp.addEventListener('change',()=>{const got=[...inp.files];if(!got.length)return;\n"
 "  for(const x of got){if(x.size>MAX_MB*1024*1024){say(`${x.name} is over ${MAX_MB} MB.`,true);continue}\n"
 "    const t=x.type||'';if(t&&!/^(image|video|audio)\\//.test(t)){say(`${x.name}: only photos, video or audio.`,true);continue}\n"
 "    if(!picked.some(p=>p.name===x.name&&p.size===x.size))picked.push(x)}\n"
 "  if(picked.length>MAX_FILES){picked=picked.slice(0,MAX_FILES);say(`Only the first ${MAX_FILES} files are kept.`,true)}\n"
 "  else say(`${picked.length} file(s) attached. 已添加 ${picked.length} 个文件。`);\n"
 "  render()});\n"
 "f.addEventListener('submit',async e=>{e.preventDefault();\n"
 " const idea=goal.value.trim();\n"
 " if(!idea){say('Please type your idea first. 请先输入你的想法。',true);goal.focus();return}\n"
 " go.disabled=true;say(picked.length?`Uploading ${picked.length} file(s)… 上传中`:'Submitting… 提交中');\n"
 " const fd=new FormData();fd.append('goal',idea);for(const x of picked)fd.append('files',x,x.name);\n"
 " try{const r=await fetch(location.pathname+'/submit',{method:'POST',body:fd});const j=await r.json().catch(()=>({}));\n"
 "  if(!r.ok)throw new Error(j.error||j.message||('HTTP '+r.status));\n"
 "  say('Done — opening your film page… 完成，正在打开影片页');location.href=j.url;}\n"
 " catch(err){go.disabled=false;say('Could not submit: '+err.message,true);}\n"
 '});\n'
 '</script>')
OPERATOR_PAGE = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n<title>FrameWorkers · invite</title>\n<style>body{margin:0;background:#0b0d12;color:#e8ebf2;font:16px system-ui,sans-serif}main{max-width:520px;margin:0 auto;padding:24px 16px;text-align:center}\nbutton{padding:14px 22px;border:0;border-radius:12px;background:#f5b942;color:#1a1200;font:600 17px system-ui;cursor:pointer}\nimg{width:min(78vw,360px);height:auto;background:#fff;padding:12px;border-radius:12px;margin-top:18px}\n.st{margin-top:12px;color:#8b93a7}.url{font-family:ui-monospace,monospace;font-size:13px;word-break:break-all;color:#8b93a7;margin-top:8px}\n.used{color:#7ee787}.dead{color:#ff8a8a}</style></head><body><main>\n<h2>Guest upload invite</h2>\n<p class="st">One QR = one visitor. It dies on first use or after __TTL__ s. Show it only when someone needs to add photos / video / sound.</p>\n<button id="new">New invite QR</button>\n<div id="box" hidden><img id="qr" alt="invite QR"><div id="url" class="url"></div><div id="st" class="st"></div></div>\n<script>\nconst tok=new URLSearchParams(location.search).get(\'token\')||\'\';let cur=null,timer=null;\ndocument.getElementById(\'new\').onclick=async()=>{\n const r=await fetch(\'/invite/new\',{method:\'POST\',headers:{\'X-Booth-Admin\':tok}});if(!r.ok)return alert(\'HTTP \'+r.status);\n cur=await r.json();document.getElementById(\'box\').hidden=false;\n document.getElementById(\'qr\').src=\'/invite/\'+cur.token+\'/qr.png?\'+Date.now();document.getElementById(\'url\').textContent=cur.url;\n clearInterval(timer);timer=setInterval(poll,3000);poll();};\nasync function poll(){if(!cur)return;const r=await fetch(\'/invite/\'+cur.token+\'/status\');const j=await r.json();const st=document.getElementById(\'st\');\n const left=Math.max(0,Math.round(cur.expires_at-Date.now()/1000));\n if(j.state===\'used\'){st.innerHTML=\'<span class="used">Used → run \'+j.run_id+\'</span>\';clearInterval(timer);}\n else if(j.state===\'expired\'){st.innerHTML=\'<span class="dead">Expired — mint a new one</span>\';clearInterval(timer);}\n else st.textContent=\'Waiting for a scan… expires in \'+left+\' s\';}\n</script></main></body></html>'

# --- Guest invites (operator-minted, one-time) --------------------------------

@app.get("/invite")
def invite_page() -> Any:
    """Operator page: mint a one-time QR that lets ONE visitor submit text plus
    photos / video / sound from their phone. Admin-gated like /admin."""
    _check_admin_auth()
    return OPERATOR_PAGE.replace("__TTL__", str(INVITE_TTL_SEC))


@app.post("/invite/new")
def invite_new() -> Any:
    _check_staff_auth()
    inv = _invite_new()
    return jsonify({"token": inv["token"], "url": f"{PUBLIC_BASE}/g/{inv['token']}",
                    "expires_at": inv["expires_at"], "ttl_sec": INVITE_TTL_SEC})


@app.get("/invite/<tok>/status")
def invite_status(tok: str) -> Any:
    inv, state = _invite_state(tok)
    if inv is None:
        abort(404)
    return jsonify({"state": state, "run_id": inv.get("used_run_id"), "expires_at": inv["expires_at"]})


@app.get("/invite/<tok>/qr.png")
def invite_qr(tok: str) -> Any:
    inv, _state = _invite_state(tok)
    if inv is None:
        abort(404)
    buf = io.BytesIO()
    segno.make(f"{PUBLIC_BASE}/g/{tok}", error="m").save(buf, kind="png", scale=8, border=2)
    buf.seek(0)
    return send_file(buf, mimetype="image/png", max_age=0)


def _guest_dead_page(state: str) -> str:
    text = {"used": "This link has already been used.", "expired": "This link has expired."}.get(
        state, "This link is not valid.")
    return GUEST_PAGE.replace("__BODY__", f'<div class="dead"><h1>{text}</h1><p>Ask the booth crew for a new code.<br>请向展台工作人员要一个新的二维码。</p></div>')


@app.get("/g/<tok>")
def guest_page(tok: str) -> Any:
    inv, state = _invite_state(tok)
    if state != "valid":
        return _guest_dead_page(state), (410 if inv else 404)
    print(f"[dispatcher] guest page {tok[:6]}… ua={request.user_agent.string[:100]!r}", flush=True)
    body = (GUEST_FORM.replace("__GOAL_MAX__", str(GOAL_MAX_CHARS)).replace("__MAX_FILES__", str(UPLOAD_MAX_FILES))
            .replace("__MAX_MB__", str(UPLOAD_MAX_MB)).replace("__MAX_VIDEO__", f"{UPLOAD_MAX_VIDEO_SEC:g}"))
    return GUEST_PAGE.replace("__BODY__", body)


@app.post("/g/<tok>/submit")
def guest_submit(tok: str) -> Any:
    inv, state = _invite_state(tok)
    if state != "valid":
        return jsonify({"error": f"invite {state}"}), (410 if inv else 404)
    if _rate_limited(_client_ip()):
        abort(429, "too many submissions — slow down")
    goal = str(request.form.get("goal") or "").strip()[:GOAL_MAX_CHARS]
    if not goal:
        return jsonify({"error": "please describe your film"}), 400
    files = [f for f in request.files.getlist("files") if f and f.filename]
    print(f"[dispatcher] guest submit {tok[:6]}… files={len(files)} bytes={request.content_length} "
          f"ua={request.user_agent.string[:100]!r}", flush=True)
    if len(files) > UPLOAD_MAX_FILES:
        return jsonify({"error": f"too many files (max {UPLOAD_MAX_FILES})"}), 400

    run_id = uuid.uuid4().hex[:8]
    updir = run_dir(run_id) / "uploads"
    updir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = []
    for i, f in enumerate(files):
        mime = (f.mimetype or "").strip()
        if not mime or mime == "application/octet-stream":
            mime = mimetypes.guess_type(f.filename)[0] or ""
        kind = _media_kind(mime)
        if kind not in {"image", "video", "audio"}:
            shutil.rmtree(updir, ignore_errors=True)
            return jsonify({"error": f"{f.filename}: only photos, video or audio"}), 400
        stored = f"{i:02d}__{_safe_filename(f.filename)}"
        path = updir / stored
        f.save(str(path))
        size = path.stat().st_size
        if size == 0 or size > UPLOAD_MAX_MB * 1024 * 1024:
            shutil.rmtree(updir, ignore_errors=True)
            return jsonify({"error": f"{f.filename}: empty or over {UPLOAD_MAX_MB} MB"}), 400
        if kind == "video":
            secs = _video_seconds(path)
            if secs is not None and secs > UPLOAD_MAX_VIDEO_SEC + 0.5:
                shutil.rmtree(updir, ignore_errors=True)
                return jsonify({"error": f"{f.filename}: video is {secs:.0f}s, max {UPLOAD_MAX_VIDEO_SEC:g}s"}), 400
        manifest.append({"stored": stored, "name": f.filename, "mime": mime, "size": size})

    if not _invite_consume(tok, run_id):
        shutil.rmtree(run_dir(run_id), ignore_errors=True)
        return jsonify({"error": "invite already used"}), 410
    write_status(run_id, goal=goal, state="queued", created_at=time.time(),
                 source="guest", uploads=manifest)
    position = POOL.enqueue(run_id)
    write_status(run_id, queue_position=position)
    print(f"[dispatcher] guest run {run_id}: {len(manifest)} upload(s), invite {tok[:6]}…", flush=True)
    return jsonify({"run_id": run_id, "url": f"{PUBLIC_BASE}/r/{run_id}", "uploads": len(manifest)})


@app.post("/submit")
def submit() -> Any:
    """Programmatic submission — JSON only. Returns the run's identity."""
    _check_submit_auth()
    goal = str(((request.get_json(silent=True) or {}).get("goal")) or "").strip()
    if not goal:
        abort(400, "goal is required (JSON body: {\"goal\": ...})")
    run_id = uuid.uuid4().hex[:8]
    write_status(run_id, goal=goal, state="queued", created_at=time.time())
    position = POOL.enqueue(run_id)
    write_status(run_id, queue_position=position)
    return jsonify({"run_id": run_id, "url": f"{PUBLIC_BASE}/r/{run_id}"})


@app.get("/r/<run_id>/qr.png")
def qr_png(run_id: str) -> Any:
    if not read_status(run_id):
        abort(404)
    path = run_dir(run_id) / "qr.png"
    if not path.is_file():
        segno.make(f"{PUBLIC_BASE}/r/{run_id}", error="m").save(str(path), scale=8, border=2)
    return send_file(str(path), mimetype="image/png")


@app.get("/r/<run_id>/status.json")
def status_json(run_id: str) -> Any:
    st = read_status(run_id)
    if st is None:
        abort(404)
    if st.get("state") == "queued":
        st["queue_position"] = POOL.queue_position(run_id) or st.get("queue_position")
    return jsonify(st)


@app.get("/r/<run_id>/media/<path:filename>")
def media(run_id: str, filename: str) -> Any:
    d = run_dir(run_id) / "media"
    if not (d / filename).is_file():
        abort(404)
    return send_from_directory(str(d), filename)


_RUN_SHELL = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FrameWorkers · __RUN_ID__</title><style>__CSS__
.statebar{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.statebar h1{margin:0}
.elapsed{color:var(--muted);font-size:13px;margin-left:auto;font-variant-numeric:tabular-nums}
ol.plan li{flex-wrap:wrap}
.intent{flex-basis:100%;color:var(--muted);font-size:12.5px;line-height:1.45;
  padding:2px 0 4px 18px}
.feed{display:flex;flex-direction:column;gap:8px}
.msg{font-size:13px;line-height:1.45;padding:9px 12px;border-radius:11px;max-width:92%}
.msg.director{background:#f4f6fc;align-self:flex-start}
.msg.you{background:var(--accent);color:#fff;align-self:flex-end}
details.step > summary{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;cursor:pointer;list-style:none}
details.step > summary::-webkit-details-marker{display:none}
.artcount{font-size:11px;color:var(--accent);border:1px solid var(--line);border-radius:99px;padding:1px 8px}
.arts{padding:8px 0 4px 18px;display:flex;flex-direction:column;gap:10px}
.art{margin:0}
.art img,.art video{width:100%;border-radius:10px;display:block;background:#eee}
.art figcaption,.artcap{font-size:11.5px;color:var(--muted);margin-top:4px;line-height:1.4}
details.art-text summary{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--accent);cursor:pointer}
.artpre{font-size:10.5px;line-height:1.45;background:#f4f6fc;border-radius:9px;padding:10px;
  overflow-x:auto;max-height:320px;overflow-y:auto;white-space:pre-wrap;word-break:break-word}
.goal.original{margin-top:8px;color:var(--muted);font-size:13px}
.inputs{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:8px;margin-top:10px}
.inputs>*{width:100%;border-radius:10px;display:block;background:#eee}
.inputs .file{background:none;font-size:11.5px;color:var(--muted);word-break:break-all}
.pulse{display:inline-block;width:9px;height:9px;border-radius:99px;background:var(--accent);
  animation:pu 1.2s ease-in-out infinite}
@keyframes pu{50%{opacity:.25}}
</style></head><body><div class="wrap" id="app"></div>
<script>
const RUN = "__RUN_ID__";
let S = __STATUS__;
const esc = t => String(t == null ? "" : t).replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const base = `/r/${RUN}/`;

function artifactHtml(a){
  const url = base + a.file;
  if (a.mime.startsWith("image/"))
    return `<figure class="art"><img src="${url}" loading="lazy" alt="${esc(a.filename)}">` +
           (a.caption ? `<figcaption>${esc(a.caption)}</figcaption>` : "") + `</figure>`;
  if (a.mime.startsWith("video/"))
    return `<figure class="art"><video controls playsinline preload="metadata" src="${url}"></video>` +
           (a.caption ? `<figcaption>${esc(a.caption)}</figcaption>` : "") + `</figure>`;
  if (a.mime.startsWith("audio/"))
    return `<figure class="art"><audio controls src="${url}"></audio><figcaption>${esc(a.filename)}</figcaption></figure>`;
  // text / json: lazy-load into a <pre> on first open
  return `<details class="art-text" data-url="${url}"><summary>${esc(a.filename)}</summary>` +
         (a.caption ? `<div class="artcap">${esc(a.caption)}</div>` : "") +
         `<pre class="artpre">loading…</pre></details>`;
}

// What the visitor themself submitted. Their own upload is not a product of
// any step, so it never reaches planHtml — it belongs next to their words.
function inputsHtml(st){
  const ins = (st.inputs || []).filter(x => x && (x.file || x.name));
  if (!ins.length) return "";
  const cell = x => {
    const url = base + x.file, mime = x.mime || "";
    if (!x.file) return `<div class="file">📎 ${esc(x.name)}</div>`;
    if (mime.startsWith("image/")) return `<img src="${url}" loading="lazy" alt="${esc(x.name)}">`;
    if (mime.startsWith("video/")) return `<video controls playsinline preload="metadata" src="${url}"></video>`;
    if (mime.startsWith("audio/")) return `<audio controls src="${url}"></audio>`;
    return `<div class="file">📎 ${esc(x.name)}</div>`;
  };
  return `<p class="sub" style="margin:14px 0 0">What you gave us</p>` +
         `<div class="inputs">` + ins.map(cell).join("") + `</div>`;
}

function planHtml(st){
  const plan = st.plan || [];
  if (!plan.length) return "";
  return '<ol class="plan">' + plan.map((p, i) => {
    const state = String(p.status || "PENDING").toUpperCase();
    const cls = state === "COMPLETED" ? "done" : (state === "IN_PROGRESS" ? "run" : "");
    const arts = p.artifacts || [];
    const openable = arts.length > 0;
    const head = `<span class="dot ${cls}"></span><span class="agent">${esc(p.agent_id||"?")}</span>` +
                 (openable ? `<span class="artcount">${arts.length} ▸</span>` : "") +
                 `<span class="state">${state.toLowerCase()}</span>` +
                 (p.intent ? `<span class="intent">${esc(p.intent)}</span>` : "");
    if (!openable) return `<li>${head}</li>`;
    // Each finished step opens into the things it actually produced.
    return `<li><details class="step" ${openState[i] ? "open" : ""} data-i="${i}">` +
           `<summary>${head}</summary><div class="arts">${arts.map(artifactHtml).join("")}</div>` +
           `</details></li>`;
  }).join("") + "</ol>";
}

// Re-rendering every poll would slam open panels shut — remember them.
const openState = {};
function wireOpenState(){
  document.querySelectorAll("details.step").forEach(d => {
    d.addEventListener("toggle", () => { openState[d.dataset.i] = d.open; });
  });
  document.querySelectorAll("details.art-text").forEach(d => {
    d.addEventListener("toggle", async () => {
      if (!d.open || d.dataset.loaded) return;
      d.dataset.loaded = "1";
      const pre = d.querySelector("pre");
      try {
        const raw = await (await fetch(d.dataset.url)).text();
        try { pre.textContent = JSON.stringify(JSON.parse(raw), null, 2).slice(0, 20000); }
        catch { pre.textContent = raw.slice(0, 20000); }
      } catch { pre.textContent = "(failed to load)"; }
    });
  });
}

function feedHtml(st){
  const feed = st.feed || [];
  if (!feed.length) return "";
  return `<div class="card"><p class="sub" style="margin-bottom:9px">Director</p><div class="feed">` +
    feed.map(m => `<div class="msg ${m.who}">${esc(m.text)}</div>`).join("") + `</div></div>`;
}

function headHtml(st){
  const total = st.steps_total || 0, done = st.steps_done || 0;
  const pct = total ? Math.round(100 * done / total) : 0;
  const el = Math.round(st.elapsed || 0);
  if (st.state === "queued")
    return `<div class="card"><div class="statebar"><h1>In the queue</h1><span class="elapsed">#${st.queue_position ?? "—"}</span></div>
      <p class="sub">It will start on its own — this page follows along.</p></div>`;
  if (st.state === "running")
    return `<div class="card"><div class="statebar"><h1><span class="pulse"></span> Making your film</h1>
      <span class="elapsed">${done}/${total} · ${el}s</span></div>
      <div class="bar"><i style="width:${pct}%"></i></div>${planHtml(st)}</div>`;
  if (st.state === "done"){
    const video = st.video ? `<video controls playsinline preload="metadata" src="${base + st.video}"></video>`
                           : '<p class="sub">Finished, but no video file was produced.</p>';
    const stills = (st.stills || []).map(x => `<img src="${base + x}" alt="storyboard">`).join("");
    return `<div class="card"><div class="statebar"><h1>Your film</h1><span class="elapsed">${total} steps · ${el}s</span></div>
      ${video}${stills ? `<div class="stills">${stills}</div>` : ""}${planHtml(st)}</div>`;
  }
  // Failed, but usually not empty-handed: show the storyboards it did draw
  // before the error line. (Framework-facing copy stays English by the booth's
  // language rule; only the visitor's own words are never translated.)
  const drawn = (st.stills || []).map(x => `<img src="${base + x}" alt="storyboard">`).join("");
  return `<div class="card"><h1>This one didn't finish</h1>
    ${drawn ? `<p class="sub">It never reached a finished film — here is what it had already drawn.</p>
      <div class="stills">${drawn}</div>` : ""}
    <p class="sub">${esc(st.error || st.terminal_message || "unknown error")}</p>${planHtml(st)}</div>`;
}

function render(){
  const original = S.goal_original
    ? `<div class="goal original">${esc(S.goal_original)}</div>` : "";
  document.getElementById("app").innerHTML =
    headHtml(S) + feedHtml(S) +
    `<div class="card"><p class="sub" style="margin-bottom:6px">The idea</p>` +
    `<div class="goal">${esc(S.goal)}</div>${original}${inputsHtml(S)}</div>`;
  wireOpenState();
}

async function tick(){
  try{
    const r = await fetch(base + "status.json", {cache: "no-store"});
    if (r.ok) { S = await r.json(); render(); }
  }catch(e){ /* keep the last frame */ }
  if (S.state === "queued" || S.state === "running") setTimeout(tick, 3000);
}
render();
if (S.state === "queued" || S.state === "running") setTimeout(tick, 3000);
</script></body></html>"""


def _render_run(st: Dict[str, Any]) -> str:
    """Phone page: a client-rendered shell over status.json.

    The initial status is embedded so the frozen runs/<id>/index.html is
    self-contained; the live page then polls status.json every 3s (smooth DOM
    swap — the old meta-refresh reloaded and flashed the whole page on a
    phone) until the run reaches a terminal state. Shows the same things the
    kiosk board shows: per-step agent + intent + status, and the director's
    broadcast feed mirrored into status.json by the run watcher.
    """
    return (
        _RUN_SHELL
        .replace("__CSS__", _PAGE_CSS)
        .replace("__RUN_ID__", str(st.get("run_id", "")))
        .replace("__STATUS__", json.dumps(st, ensure_ascii=False))
    )


def _write_result_page(run_id: str) -> None:
    """Freeze the finished run as a standalone page next to its media."""
    st = read_status(run_id) or {}
    (run_dir(run_id) / "index.html").write_text(_render_run(st), encoding="utf-8")


@app.get("/r/<run_id>")
def run_page(run_id: str) -> Any:
    st = read_status(run_id)
    if st is None:
        abort(404)
    if st.get("state") == "queued":
        st["queue_position"] = POOL.queue_position(run_id) or st.get("queue_position")
    return _render_run(st)


# ---------------------------------------------------------------------------
# /api proxy — puts the existing Vue board on the projector unchanged
# ---------------------------------------------------------------------------
#
# The Vue interface polls a fixed set of /api/* endpoints and assumes ONE
# global plan stack. The pool has 50 of them, so the board cannot know which
# to show. Rather than teach the frontend about slots, the dispatcher answers
# /api/* itself and forwards to the FEATURED slot — the run that started most
# recently and is still going (falling back to the last one to finish). On a
# big screen that is exactly what an audience wants: whatever is happening
# now, in full detail.
#
# One special case: POST /api/messages/create. Typed into the board's chat box
# it would start a run with no run_id and no QR — a dead end for the visitor.
# It is turned into a real dispatcher submission instead, so a film started
# from the projector is still walk-away-able.

_PROXY_METHODS = ("GET", "POST", "PUT", "DELETE", "PATCH")
_pinned_slot: Optional[int] = None


def featured_slot() -> Optional[Slot]:
    if _pinned_slot is not None:
        for s in POOL.slots:
            if s.index == _pinned_slot:
                return s
    active = [s for s in POOL.slots if s.busy and s.run_id]
    if active:
        def started(slot: Slot) -> float:
            st = read_status(slot.run_id or "") or {}
            return float(st.get("started_at") or 0)

        return max(active, key=started)
    # Nothing running: keep showing the most recent finished run's slot so the
    # screen never goes blank between visitors.
    finished = [
        (float((read_status(p.name) or {}).get("started_at") or 0), p.name)
        for p in RUNS_DIR.glob("*")
        if p.is_dir()
    ]
    if finished:
        _, newest = max(finished)
        st = read_status(newest) or {}
        idx = st.get("slot")
        for s in POOL.slots:
            if s.index == idx:
                return s
    return POOL.slots[0] if POOL.slots else None


@app.route("/api/<path:sub>", methods=_PROXY_METHODS)
def api_proxy(sub: str) -> Any:
    if sub == "messages/create" and request.method == "POST":
        _check_submit_auth()
        payload = request.get_json(silent=True) or {}
        goal = str(payload.get("content") or "").strip()
        if not goal:
            abort(400, "content is required")
        run_id = uuid.uuid4().hex[:8]
        write_status(run_id, goal=goal, state="queued", created_at=time.time())
        write_status(run_id, queue_position=POOL.enqueue(run_id))
        # Shape the reply like the backend's so the board's optimistic UI is happy.
        return (
            jsonify(
                {
                    "id": f"msg_{run_id}",
                    "content": goal,
                    "sender_type": "user",
                    "run_id": run_id,
                    "qr_url": f"{PUBLIC_BASE}/r/{run_id}",
                }
            ),
            201,
        )

    # Reads flow freely (the board is read-only on the projector); anything
    # that mutates the featured slot's state needs the kiosk token.
    if request.method != "GET":
        _check_submit_auth()
    slot = featured_slot()
    if slot is None:
        abort(503, "no slot available")
    url = f"{slot.base_url}/api/{sub}"
    try:
        upstream = requests.request(
            request.method,
            url,
            params=request.args,
            json=(request.get_json(silent=True) if request.data else None),
            timeout=120,
        )
    except Exception as exc:  # noqa: BLE001
        abort(502, f"slot{slot.index} unreachable: {exc}")
    return (
        upstream.content,
        upstream.status_code,
        {"Content-Type": upstream.headers.get("Content-Type", "application/json")},
    )


@app.get("/featured")
def featured_info() -> Any:
    """Which slot the projector is watching, and how to pin it."""
    slot = featured_slot()
    return jsonify(
        {
            "slot": slot.index if slot else None,
            "port": slot.port if slot else None,
            "run_id": slot.run_id if slot else None,
            "pinned": _pinned_slot,
        }
    )


@app.post("/featured/<int:index>")
def featured_pin(index: int) -> Any:
    """Pin the board to one slot (``-1`` returns to automatic)."""
    _check_admin_auth()
    global _pinned_slot
    _pinned_slot = None if index < 0 else index
    return jsonify({"pinned": _pinned_slot})


# ---------------------------------------------------------------------------
# /wall — the projector view
# ---------------------------------------------------------------------------
#
# The Vue board renders ONE run in full detail, which is the wrong shape for a
# projector when the pool is running seven at once: the single most convincing
# thing an audience can see is many pipelines advancing side by side. So this
# is a separate, deliberately sparse page — one column per live run, big type,
# no interaction — and it polls JSON rather than meta-refreshing so the screen
# never flashes.


def _all_runs() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for d in RUNS_DIR.glob("*"):
        if not d.is_dir():
            continue
        st = read_status(d.name)
        if st:
            out.append(st)
    return out


@app.get("/wall.json")
def wall_json() -> Any:
    runs = _all_runs()
    live = [r for r in runs if r.get("state") in ("running", "queued")]
    live.sort(key=lambda r: (r.get("state") != "running", r.get("started_at") or r.get("created_at") or 0))
    done = [r for r in runs if r.get("state") == "done"]
    done.sort(key=lambda r: r.get("updated_at") or 0, reverse=True)

    def trim(r: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "run_id": r.get("run_id"),
            "goal": r.get("goal"),
            "state": r.get("state"),
            "steps_done": r.get("steps_done") or 0,
            "steps_total": r.get("steps_total") or 0,
            "current_agent": r.get("current_agent"),
            "elapsed": r.get("elapsed"),
            "queue_position": r.get("queue_position"),
            "plan": r.get("plan") or [],
            "video": r.get("video"),
        }

    return jsonify(
        {
            "live": [trim(r) for r in live],
            "recent": [trim(r) for r in done[:8]],
            "totals": {
                "made": len(done),
                "running": sum(1 for r in live if r.get("state") == "running"),
                "queued": sum(1 for r in live if r.get("state") == "queued"),
                "slots": len(POOL.slots),
            },
        }
    )


_WALL_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FrameWorkers · live</title>
<style>
:root{--bg:#0b0d12;--card:#14171f;--line:#232733;--ink:#eef1f6;--muted:#8b93a5;
  --accent:#6d8bff;--ok:#43c17a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Arial,sans-serif;
  overflow:hidden;height:100vh;display:flex;flex-direction:column}
header{display:flex;align-items:baseline;gap:26px;padding:22px 30px 16px}
h1{font-size:26px;margin:0;letter-spacing:-.01em}
h1 b{color:var(--accent)}
.tot{display:flex;gap:26px;margin-left:auto;font-size:15px;color:var(--muted)}
.tot span b{color:var(--ink);font-size:20px;margin-right:6px}
main{flex:1;overflow:hidden;padding:0 30px 24px;
  display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));
  align-content:start}
.run{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 17px;
  display:flex;flex-direction:column;gap:11px;min-height:0}
.goal{font-size:14.5px;line-height:1.45;max-height:4.4em;overflow:hidden}
.meta{display:flex;align-items:center;gap:10px;font-size:12px;color:var(--muted)}
.id{font-family:ui-monospace,Menlo,monospace}
.bar{height:5px;background:#1e2230;border-radius:99px;overflow:hidden}
.bar>i{display:block;height:100%;background:var(--accent);transition:width .5s}
.steps{display:flex;flex-direction:column;gap:5px;font-size:12.5px}
.st{display:flex;gap:8px;align-items:center;color:var(--muted)}
.st .d{width:7px;height:7px;border-radius:99px;background:#2c3346;flex:0 0 7px}
.st.done{color:#c9d0de}.st.done .d{background:var(--ok)}
.st.run{color:var(--ink)}.st.run .d{background:var(--accent);
  box-shadow:0 0 0 4px rgba(109,139,255,.18)}
.ag{font-family:ui-monospace,Menlo,monospace}
.q{font-size:13px;color:var(--muted)}
footer{padding:0 30px 22px;color:var(--muted);font-size:13px;display:flex;gap:12px;flex-wrap:wrap}
footer .chip{background:var(--card);border:1px solid var(--line);border-radius:99px;
  padding:5px 12px;font-family:ui-monospace,Menlo,monospace;font-size:12px}
.empty{color:var(--muted);font-size:16px;padding:30px}
</style></head><body>
<header>
  <h1>Frame<b>Workers</b> · making films, live</h1>
  <div class="tot">
    <span><b id="t-run">0</b>running</span>
    <span><b id="t-q">0</b>queued</span>
    <span><b id="t-made">0</b>made</span>
    <span><b id="t-slots">0</b>slots</span>
  </div>
</header>
<main id="wall"></main>
<footer id="recent"></footer>
<script>
const esc = t => String(t == null ? "" : t).replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function stepRow(s){
  const st = String(s.status || "PENDING").toUpperCase();
  const cls = st === "COMPLETED" ? "done" : (st === "IN_PROGRESS" ? "run" : "");
  return `<div class="st ${cls}"><span class="d"></span><span class="ag">${esc(s.agent_id||"?")}</span></div>`;
}
function card(r){
  if (r.state === "queued") {
    return `<div class="run"><div class="goal">${esc(r.goal)}</div>
      <div class="q">waiting for a slot${r.queue_position ? " · #" + r.queue_position : ""}</div>
      <div class="meta"><span class="id">${esc(r.run_id)}</span></div></div>`;
  }
  const pct = r.steps_total ? Math.round(100 * r.steps_done / r.steps_total) : 0;
  return `<div class="run">
    <div class="goal">${esc(r.goal)}</div>
    <div class="bar"><i style="width:${pct}%"></i></div>
    <div class="steps">${(r.plan||[]).map(stepRow).join("")}</div>
    <div class="meta"><span class="id">${esc(r.run_id)}</span>
      <span>${r.steps_done}/${r.steps_total}</span>
      <span>${Math.round(r.elapsed||0)}s</span></div>
  </div>`;
}
const $ = id => document.getElementById(id);
async function tick(){
  try{
    const d = await (await fetch("/wall.json", {cache:"no-store"})).json();
    $("t-run").textContent = d.totals.running; $("t-q").textContent = d.totals.queued;
    $("t-made").textContent = d.totals.made;   $("t-slots").textContent = d.totals.slots;
    const wall = $("wall"), recent = $("recent");
    wall.innerHTML = d.live.length
      ? d.live.map(card).join("")
      : `<div class="empty">Nothing running — type an idea on the tablet and it appears here.</div>`;
    recent.innerHTML = d.recent.length
      ? "<span>just finished:</span>" + d.recent.map(r =>
          `<span class="chip">${esc(r.run_id)} · ${r.steps_total} steps · ${Math.round(r.elapsed||0)}s</span>`).join("")
      : "";
  }catch(e){ /* projector keeps the last frame rather than blanking */ }
}
tick(); setInterval(tick, 2000);
</script></body></html>"""


@app.get("/wall")
def wall() -> str:
    return _WALL_HTML


@app.get("/admin")
def admin() -> Any:
    _check_admin_auth()
    rows = []
    for s in POOL.slots:
        rows.append(
            {
                "slot": s.index,
                "port": s.port,
                "busy": s.busy,
                "run_id": s.run_id,
                "backend_alive": bool(s.backend and s.backend.poll() is None),
                "director_alive": bool(s.director and s.director.poll() is None),
                "router": s.router,
            }
        )
    with POOL.order_lock:
        waiting = list(POOL.queue_order)
    return jsonify(
        {
            "slots": rows,
            "queued": waiting,
            "public_base": PUBLIC_BASE,
            "real_media": os.getenv("FW_USE_REAL_MEDIA_GEN") == "1",
        }
    )


def _install_signal_handlers() -> None:
    """Take the children down with us — orphaned backends hold slot ports."""

    def handler(signum, _frame):
        print(f"[dispatcher] signal {signum}: stopping slots", flush=True)
        for s in POOL.slots:
            s.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def _recover_interrupted_runs() -> None:
    """Re-queue runs that were mid-flight when the dispatcher last stopped.

    A run's status.json is the visitor's contract: they walked away holding a
    link that promises a film. When the dispatcher goes down, its slots die
    with it, but those files still say "running" — so the wall shows ghosts
    that never advance and the promised links never resolve. Their goal text is
    all a rerun needs, so they go back in the queue. Once: a dispatcher that
    crash-loops must not resurrect the same work forever.
    """
    revived, abandoned = 0, 0
    for d in sorted(RUNS_DIR.glob("*")):
        if not d.is_dir():
            continue
        st = read_status(d.name)
        if not st or st.get("state") not in ("running", "queued"):
            continue
        if int(st.get("restarts") or 0) >= 1:
            write_status(
                d.name,
                state="failed",
                error="interrupted by a dispatcher restart, and already retried once",
            )
            _write_result_page(d.name)
            abandoned += 1
            continue
        write_status(
            d.name,
            state="queued",
            restarts=int(st.get("restarts") or 0) + 1,
            slot=None,
            current_agent=None,
        )
        write_status(d.name, queue_position=POOL.enqueue(d.name))
        revived += 1
    if revived or abandoned:
        print(
            f"[dispatcher] recovered {revived} interrupted run(s), "
            f"abandoned {abandoned}",
            flush=True,
        )


def main() -> None:
    # Single-instance guard, checked BEFORE any slot boots. Flask would fail
    # on the busy port anyway — but only AFTER 50 slot pairs are up, leaving
    # two dispatchers sharing runs/ and the slot logs. Overlapping instances
    # are exactly how the "Narrative completed but its artifact was gone 8s
    # later" incident happened during rapid restarts.
    if not _port_free(DISPATCHER_PORT):
        print(
            f"[dispatcher] FATAL: port {DISPATCHER_PORT} is taken — another "
            f"dispatcher is likely running. Refusing to start a second booth "
            f"over the same runs/ directory.",
            flush=True,
        )
        sys.exit(1)

    _install_signal_handlers()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    SLOT_WS_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"[dispatcher] slots={SLOT_COUNT} ports={SLOT_PORT_BASE}..{SLOT_PORT_BASE + SLOT_COUNT - 1} "
        f"real_media={os.getenv('FW_USE_REAL_MEDIA_GEN') == '1'} public={PUBLIC_BASE}",
        flush=True,
    )
    POOL.boot()
    threading.Thread(target=worker_loop, daemon=True).start()
    _recover_interrupted_runs()
    try:
        app.run(host="0.0.0.0", port=DISPATCHER_PORT, threaded=True, use_reloader=False)
    finally:
        for s in POOL.slots:
            s.stop()


if __name__ == "__main__":
    main()
