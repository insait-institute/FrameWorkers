#!/usr/bin/env python3
"""Director entry point: ``python director_agent/run.py`` from the repo root.

Bootstraps ``sys.path`` with the repo root first — running this file directly
puts ``director_agent/`` on ``sys.path[0]``, not its parent, so the
``director_agent.main`` import below fails without it (and ``cd director_agent
&& python run.py`` fails for the same reason). Mirrors the same bootstrap in
``scripts/run_e2e_*.py``.
"""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from director_agent.main import main  # noqa: E402

if __name__ == "__main__":
    main()
