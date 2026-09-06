#!/usr/bin/env python3
# Entry point for the Plan Stack + Assistant Flask backend

import logging
import os

from src.app import create_app

if __name__ == '__main__':
    # Without this the root logger sits at WARNING and every logger.info in
    # the pipeline (agent progress, "[ark] shot=..." submits, materializer
    # retries) is silently dropped — which makes a failed run impossible to
    # diagnose from the log alone. LOG_LEVEL mirrors director_agent/config.py.
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app = create_app()
    # use_reloader=False: keep Werkzeug from killing the backend mid-run
    # when an unrelated file in the repo changes (we lost an e2e run when
    # the stat-watcher restarted the backend on a wrapper-script edit and
    # the in-memory plan stack + active workspace were both wiped).
    # Port via FW_BACKEND_PORT env var so multiple backends can run side
    # by side (e.g. one driver on 5002, another on 5050); default 5002.
    port = int(os.getenv("FW_BACKEND_PORT", "5002"))
    # Loopback by default. Every caller is on this box — director, the
    # dispatcher's proxy and vite's /api proxy all use 127.0.0.1 — and this
    # API has no authentication of its own, so 0.0.0.0 handed anyone on the
    # shared host's network read/write on every slot's plan stack and
    # workspace, plus the ability to start pipelines (real API spend on a
    # real-media booth). FW_BACKEND_HOST=0.0.0.0 opts back in for a backend
    # that genuinely serves a remote frontend.
    host = os.getenv("FW_BACKEND_HOST", "127.0.0.1")
    # debug off: Werkzeug's interactive debugger is a remote-code-execution
    # surface and debug mode echoes tracebacks to callers. Tracebacks in the
    # LOG are unaffected — Flask logs unhandled exceptions either way.
    # FW_BACKEND_DEBUG=1 turns it back on for local poking.
    debug = os.getenv("FW_BACKEND_DEBUG", "") == "1"
    app.run(host=host, port=port, debug=debug, use_reloader=False)
