"""Starts Anything to LLM: a local server, then a browser tab for its window."""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import urllib.request
import webbrowser

DEFAULT_PORT = 8765


def _running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=1.5) as r:
            return json.loads(r.read()).get("app") == "anything-to-llm"
    except Exception:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(prog="anything-to-llm", description="Train your own language model on your own computer.")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--home", help="Folder for models and data (default: 'Anything to LLM' in your home folder)")
    ap.add_argument("--no-browser", action="store_true", help="Do not open a browser tab")
    ap.add_argument("--idle-minutes", type=float, default=3.0,
                    help="Close when no tab is open and nothing is running for this long (0 = never)")
    a = ap.parse_args(argv)
    if a.home:
        os.environ["ANYLLM_HOME"] = a.home

    from . import engine as E
    # With pythonw.exe there is no console, so write messages to a log file.
    if sys.stdout is None or sys.stderr is None:
        logs = E.home_dir() / "logs"
        logs.mkdir(exist_ok=True)
        f = open(logs / "app.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = f

    url = f"http://127.0.0.1:{a.port}/"
    if _running(a.port):
        print("Anything to LLM is already running:", url)
        if not a.no_browser:
            webbrowser.open(url)
        return 0

    from .server import serve
    try:
        srv = serve(a.port, a.idle_minutes)
    except OSError:
        srv = serve(0, a.idle_minutes)       # the port is taken by another program: use any free port
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"Anything to LLM is running at {url}  (models are in {E.home_dir()})", flush=True)
    if not a.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
