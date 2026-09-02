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

SLOT RECYCLING
--------------
After a run finishes the pair is killed and restarted before the next visitor
is admitted. Reusing a live backend would leave the previous plan stack and the
previous workspace artifacts in place — the next visitor's InputResolver would
recall them. A restart costs ~10s and is far more trustworthy than any
"clear the state" code path.

Run:
    python demo/dispatcher.py                    # mock media (default)
    FW_DEMO_SLOTS=4 python demo/dispatcher.py    # more concurrency

Media generation follows the pipeline's own default: mock unless
``FW_USE_REAL_MEDIA_GEN=1`` is exported for this process (it is inherited by
every slot). Keep it unset for booth rehearsals and frontend work.
"""

from __future__ import annotations

import json
import os
import queue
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
from flask import Flask, abort, jsonify, request, send_file, send_from_directory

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

POLL_SECONDS = 2.0
SLOT_BOOT_TIMEOUT = 90.0
# A run that produces nothing for this long is declared stuck and its slot is
# reclaimed — a wedged slot must never take the booth down with it.
RUN_TIMEOUT_SECONDS = float(os.getenv("FW_DEMO_RUN_TIMEOUT", "2400"))

_TERMINAL_MARKERS = ("pipeline complete", "pipeline halted", "execution budget")

app = Flask(__name__, static_folder=None)


# ---------------------------------------------------------------------------
# Run records — the on-disk contract the QR page reads
# ---------------------------------------------------------------------------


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


@dataclass
class Slot:
    index: int
    port: int
    backend: Optional[subprocess.Popen] = None
    director: Optional[subprocess.Popen] = None
    busy: bool = False
    run_id: Optional[str] = None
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
        env["PYTHONUNBUFFERED"] = "1"
        return env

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
        print(f"[slot{self.index}] up on {self.base_url}", flush=True)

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
        """Boot every slot, or none: a half-booted pool is worse than no booth."""
        for s in self.slots:
            try:
                s.start()
            except Exception as exc:
                print(f"[dispatcher] FATAL: slot{s.index} failed to boot: {exc}", flush=True)
                for other in self.slots:
                    other.stop()
                raise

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


def _harvest(slot: Slot, run_id: str) -> Dict[str, Any]:
    """Copy the deliverable + stills next to status.json so the run outlives the slot."""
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
    )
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
    started = time.time()
    write_status(run_id, state="running", slot=slot.index, started_at=started, queue_position=None)
    POOL._drop_from_queue(run_id)

    try:
        slot.submit(goal)
    except Exception as exc:
        write_status(run_id, state="failed", error=f"submit failed: {exc}")
        return

    last_change = time.time()
    last_signature: Optional[str] = None
    while True:
        steps = slot.steps()
        prog = _progress(steps)
        signature = json.dumps(prog, sort_keys=True)
        if signature != last_signature:
            last_signature = signature
            last_change = time.time()
            write_status(run_id, elapsed=round(time.time() - started, 1), **prog)

        terminal = _terminal_message(slot.messages())
        if terminal:
            ok = "complete" in terminal.lower()
            media = _harvest(slot, run_id) if ok else {"video": None, "stills": []}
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
    """Own one run end to end on one slot, then hand the slot back."""
    try:
        _run_one(slot, run_id)
    except Exception as exc:  # noqa: BLE001 — a bad run must not kill the booth
        write_status(run_id, state="failed", error=str(exc))
        _write_result_page(run_id)
    finally:
        POOL._drop_from_queue(run_id)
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
def submit_page() -> str:
    body = """
<div class="card">
  <h1>FrameWorkers</h1>
  <p class="sub">Describe a film in your own words. You'll get a QR code — walk away, come back to the finished piece.</p>
  <form method="post" action="/submit">
    <textarea name="goal" required
      placeholder="e.g. my nan keeps a chair by the window for someone who never comes. a short quiet film about that, cold light. put the words on screen when anyone talks."></textarea>
    <p style="margin:14px 0 0"><button type="submit">Make it</button></p>
  </form>
</div>"""
    return _page("FrameWorkers", body)


@app.post("/submit")
def submit() -> Any:
    goal = (request.form.get("goal") or (request.json or {}).get("goal") or "").strip()
    if not goal:
        abort(400, "goal is required")
    run_id = uuid.uuid4().hex[:8]
    write_status(run_id, goal=goal, state="queued", created_at=time.time())
    position = POOL.enqueue(run_id)
    write_status(run_id, queue_position=position)

    if request.is_json:
        return jsonify({"run_id": run_id, "url": f"{PUBLIC_BASE}/r/{run_id}"})

    url = f"{PUBLIC_BASE}/r/{run_id}"
    body = f"""
<div class="card qr">
  <h1>Your film is queued</h1>
  <p class="sub">Scan this to follow along — or just come back to this link later.</p>
  <p><img src="/r/{run_id}/qr.png" alt="QR"></p>
  <p class="mono">{url}</p>
  <p class="hint">Run <b>{run_id}</b> · position {position} in queue</p>
</div>
<div class="card">
  <p class="sub" style="margin-bottom:6px">Your idea</p>
  <div class="goal">{goal}</div>
</div>
<p><a href="/">← submit another</a></p>"""
    return _page("Queued · FrameWorkers", body)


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


def _plan_html(st: Dict[str, Any]) -> str:
    plan = st.get("plan") or []
    if not plan:
        return ""
    rows = []
    for step in plan:
        state = str(step.get("status") or "PENDING").upper()
        cls = "done" if state == "COMPLETED" else ("run" if state == "IN_PROGRESS" else "")
        rows.append(
            f'<li><span class="dot {cls}"></span>'
            f'<span class="agent">{step.get("agent_id") or "?"}</span>'
            f'<span class="state">{state.lower()}</span></li>'
        )
    return f'<ol class="plan">{"".join(rows)}</ol>'


def _write_result_page(run_id: str) -> None:
    """Freeze the finished run as a standalone page next to its media."""
    st = read_status(run_id) or {}
    (run_dir(run_id) / "index.html").write_text(_render_run(st, static=True), encoding="utf-8")


def _render_run(st: Dict[str, Any], *, static: bool = False) -> str:
    run_id = st.get("run_id", "?")
    goal = st.get("goal", "")
    state = st.get("state", "queued")
    total = st.get("steps_total") or 0
    done = st.get("steps_done") or 0
    pct = int(100 * done / total) if total else 0
    goal_card = f'<div class="card"><p class="sub" style="margin-bottom:6px">The idea</p><div class="goal">{goal}</div></div>'

    if state == "queued":
        pos = st.get("queue_position")
        head = f"""<div class="card"><h1>In the queue</h1>
        <p class="sub">Position {pos if pos else "—"}. Roughly {int((pos or 1) * 12)} minutes.
        This page updates itself; you can close it and come back.</p></div>"""
        return _page(f"Queued · {run_id}", head + goal_card, refresh=None if static else 10)

    if state == "running":
        cur = st.get("current_agent") or "starting"
        head = f"""<div class="card"><h1>Making your film</h1>
        <p class="sub">Step {done} of {total} · <span class="agent">{cur}</span> ·
        {int(st.get("elapsed") or 0)}s elapsed</p>
        <div class="bar"><i style="width:{pct}%"></i></div>
        {_plan_html(st)}</div>"""
        return _page(f"Running · {run_id}", head + goal_card, refresh=None if static else 5)

    if state == "done":
        # status.json stores media paths relative to the run dir, but this page
        # is served at /r/<run_id> (no trailing slash) — a relative "media/x"
        # would resolve to /r/media/x. Anchor them to the run.
        base = f"/r/{run_id}/"
        video = st.get("video")
        video = base + video if video else None
        player = (
            f'<video controls playsinline preload="metadata" src="{video}"></video>'
            if video
            else '<p class="sub">The pipeline finished but produced no video file.</p>'
        )
        stills = st.get("stills") or []
        gallery = (
            '<div class="stills">'
            + "".join(f'<img src="{base + s}" alt="storyboard">' for s in stills)
            + "</div>"
            if stills
            else ""
        )
        head = f"""<div class="card"><h1>Your film</h1>
        <p class="sub">{total} steps · {int(st.get("elapsed") or 0)}s to make</p>
        {player}{gallery}</div>"""
        return _page(f"Done · {run_id}", head + goal_card + f'<div class="card">{_plan_html(st)}</div>')

    head = f"""<div class="card"><h1>This one didn't finish</h1>
    <p class="sub">{st.get("error") or st.get("terminal_message") or "unknown error"}</p>
    {_plan_html(st)}</div>"""
    return _page(f"Failed · {run_id}", head + goal_card)


@app.get("/r/<run_id>")
def run_page(run_id: str) -> Any:
    st = read_status(run_id)
    if st is None:
        abort(404)
    if st.get("state") == "queued":
        st["queue_position"] = POOL.queue_position(run_id) or st.get("queue_position")
    return _render_run(st)


@app.get("/admin")
def admin() -> Any:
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


def main() -> None:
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
    try:
        app.run(host="0.0.0.0", port=DISPATCHER_PORT, threaded=True, use_reloader=False)
    finally:
        for s in POOL.slots:
            s.stop()


if __name__ == "__main__":
    main()
