"""Director→Assistant→Workspace pipeline tracer.

Dumps the 5 categories of intermediate state to disk during a run so
the data can be picked up for downstream analysis (diagrams, audits,
replay reconstruction).

**Opt-in.** Tracing is OFF unless ``FW_TRACE_DIR`` names a directory
(or ``FW_TRACE=1`` selects the default ``<repo>/_trace``). Every dump
helper is a no-op while it is off, so a plain checkout never grows a
``_trace/`` dir it did not ask for. The dumps duplicate a fair amount
of what the workspace already persists; what is unique to them is
``director_plan.json``, ``input_resolver_io.json`` and
``assistant_to_director.json``.

Layout under ``<trace_dir>/``::

    director_plan.json                       # one-shot per user turn
    step_001_<agent_id>_<step_id_prefix>/    # one folder per agent execution
        global_memory_before.json
        input_resolver_io.json
        sub_agent_result.json
        assistant_to_director.json
        global_memory_after.json
    step_002_<agent_id>_<step_id_prefix>/
        ...

Each per-step folder reuses the same name on repeat dumps for the same
(agent_id, step_id) pair, so multiple writes for one step land together.

The step index is the count of existing ``step_*`` folders at write time.
For diagram purposes that recovers the execution order. Multi-turn runs
overwrite within the same trace dir — wipe ``_trace/`` between turns or
override ``FW_TRACE_DIR`` to isolate.

All writers swallow exceptions: tracing must never crash the pipeline.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_TRACE = _REPO_ROOT / "_trace"


def _serialize_default(obj: Any) -> Any:
    """JSON fallback serializer for Pydantic / dataclass / datetime / bytes."""
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(mode="json")
        except Exception:
            return obj.model_dump()
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in obj.__dict__.items() if not k.startswith("_")}
    if isinstance(obj, bytes):
        return f"<bytes len={len(obj)}>"
    return str(obj)


def enabled() -> bool:
    """True when tracing was explicitly turned on.

    Gate: ``FW_TRACE_DIR`` (an explicit destination) or ``FW_TRACE`` set
    to a truthy value (uses the default ``<repo>/_trace``). Unset means
    off — tracing must never be a side effect of simply running the
    pipeline.
    """
    if (os.environ.get("FW_TRACE_DIR") or "").strip():
        return True
    return (os.environ.get("FW_TRACE") or "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def trace_root() -> Optional[Path]:
    """Return the trace root dir (creating it), or None when tracing is off."""
    if not enabled():
        return None
    p = Path((os.environ.get("FW_TRACE_DIR") or "").strip() or _DEFAULT_TRACE)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _step_dir(agent_id: str, step_id: str) -> Optional[Path]:
    base = trace_root()
    if base is None:
        return None
    short = (step_id or "")[:8] or "nostep"
    suffix = f"{agent_id}_{short}"
    for existing in base.glob(f"step_*_{suffix}"):
        if existing.is_dir():
            return existing
    idx = sum(1 for p in base.glob("step_*") if p.is_dir()) + 1
    new = base / f"step_{idx:03d}_{suffix}"
    new.mkdir(parents=True, exist_ok=True)
    return new


def _write(path: Optional[Path], data: Any) -> None:
    if path is None:
        return
    try:
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, default=_serialize_default),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.debug("trace write %s failed: %s", path, exc)


def dump_director_plan(data: Any) -> None:
    """One-shot per user turn: raw planner LLM output + parsed plan."""
    try:
        root = trace_root()
        if root is None:
            return
        _write(root / "director_plan.json", data)
    except Exception as exc:
        logger.debug("trace dump_director_plan failed: %s", exc)


def dump_step(category: str, agent_id: str, step_id: str, data: Any) -> None:
    """Per-step dump. ``category`` becomes the filename (e.g.
    ``global_memory_before``, ``input_resolver_io``, ``sub_agent_result``,
    ``assistant_to_director``, ``global_memory_after``)."""
    try:
        step_dir = _step_dir(agent_id, step_id)
        if step_dir is None:
            return
        _write(step_dir / f"{category}.json", data)
    except Exception as exc:
        logger.debug("trace dump_step(%s) failed: %s", category, exc)
