"""A small local web server: the app's window is a page in your web browser.

It only listens on 127.0.0.1, so nothing can reach it from the network.
"""
from __future__ import annotations

import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, quote

from . import __version__
from . import engine as E
from . import gpu_setup

STATIC = Path(__file__).parent / "static"
ENGINE = E.Engine()
SERVER: ThreadingHTTPServer | None = None


def uploads_dir() -> Path:
    p = E.home_dir() / "uploads"
    p.mkdir(exist_ok=True)
    return p


def open_in_file_manager(path: Path):
    path = Path(path)
    if sys.platform.startswith("win"):
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def _clean(o):
    """JSON has no NaN or infinity: send them as null, so the page can always read the message."""
    if isinstance(o, float):
        return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def dumps(o) -> str:
    return json.dumps(_clean(o), default=str)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "AnythingToLLM"

    def log_message(self, fmt, *args):
        pass

    # ---- helpers -----------------------------------------------------------
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1", "localhost", "[::1]")

    def _send(self, code: int, body: bytes, ctype="application/json; charset=utf-8", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, dumps(obj).encode())

    def _err(self, msg, code=400):
        self._json({"error": msg}, code)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    # ---- GET ---------------------------------------------------------------
    def do_GET(self):
        if not self._host_ok():
            return self._err("Forbidden", 403)
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/ping":
                return self._json({"app": "anything-to-llm", "version": __version__})
            if u.path == "/api/info":
                return self._json({"version": __version__, "system": E.system_info(), "models": E.list_models(),
                                   "state": ENGINE.state(), "gpu_install": gpu_setup.status()})
            if u.path == "/api/models":
                return self._json({"models": E.list_models()})
            if u.path == "/api/events":
                return self._events(int((q.get("after") or ["0"])[0]))
            if u.path == "/api/download":
                return self._download(Path(q["path"][0]))
            path = "index.html" if u.path in ("/", "") else u.path.lstrip("/")
            f = (STATIC / path).resolve()
            if STATIC.resolve() not in f.parents or not f.is_file():
                return self._err("Not found", 404)
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript",):
                ctype += "; charset=utf-8"
            return self._send(200, f.read_bytes(), ctype)
        except Exception as e:
            return self._err(f"{type(e).__name__}: {e}", 500)

    def _download(self, p: Path):
        p = p.resolve()
        if E.home_dir().resolve() not in p.parents or not p.is_file():
            return self._err("Not found", 404)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(p.stat().st_size))
        self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(p.name)}")
        self.end_headers()
        with open(p, "rb") as f:
            shutil.copyfileobj(f, self.wfile, 1 << 20)

    def _events(self, after: int):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        hub = ENGINE.events
        hub.listeners += 1
        try:
            while True:
                evs, seq = hub.wait(after)
                hub.last_seen = time.time()
                if not evs:
                    self.wfile.write(b": ping\n\n")
                for s, ev in evs:
                    self.wfile.write(f"id: {s}\ndata: {dumps(ev)}\n\n".encode())
                after = seq
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            hub.listeners -= 1
            hub.last_seen = time.time()
            self.close_connection = True

    # ---- POST --------------------------------------------------------------
    def do_POST(self):
        if not self._host_ok() or self.headers.get("X-App") != "1":
            return self._err("Forbidden", 403)
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/upload":
                return self._upload(q)
            b = self._body()
            r = self._route(u.path, b)
            if r is not None:
                return self._json(r)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return self._err(str(e) or type(e).__name__)

    def _upload(self, q):
        name = E.safe_name(Path((q.get("name") or ["text.txt"])[0]).name)
        if not name.lower().endswith((".txt", ".md", ".json", ".zip", ".csv", ".srt", ".py", ".js", ".html", ".xml", ".tex", ".rst", ".log")):
            name += ".txt"
        d = uploads_dir() / uuid.uuid4().hex
        d.mkdir()
        dst = d / name
        n = int(self.headers.get("Content-Length") or 0)
        with open(dst, "wb") as f:
            left = n
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        return self._json({"path": str(dst), "bytes": n})

    def _route(self, path, b):
        if path == "/api/generate":
            return self._generate(b)
        if path == "/api/create":
            name = ENGINE.create_model(b.get("name") or "My model", b["files"], b["arch"], b["tokenizer"],
                                       float(b.get("val_fraction", 0.05)), bool(b.get("gutenberg", True)))
            return {"name": name}
        if path == "/api/open":
            return ENGINE.open_model(b["name"], b.get("device", "auto"))
        if path == "/api/close":
            ENGINE.close_model(); return {"ok": True}
        if path == "/api/state":
            return ENGINE.state()
        if path == "/api/add_text":
            ENGINE.add_text(b["files"], bool(b.get("replace")), float(b.get("val_fraction", 0.05)), bool(b.get("gutenberg", True)))
            return {"ok": True}
        if path == "/api/train":
            ENGINE.train(b.get("settings") or {}); return {"ok": True}
        if path == "/api/stop":
            ENGINE.stop(); return {"ok": True}
        if path == "/api/stop_generate":
            ENGINE.stop_generation(); return {"ok": True}
        if path == "/api/rename":
            return {"name": ENGINE.rename(b["name"], b["new"])}
        if path == "/api/delete":
            ENGINE.delete(b["name"]); return {"ok": True}
        if path == "/api/duplicate":
            return {"name": ENGINE.duplicate(b["name"])}
        if path == "/api/export":
            kind = b.get("kind", "zip")
            if kind.startswith("gguf"):
                p = E.export_gguf(b["name"], "f16" if kind == "gguf_f16" else "f32")
            else:
                p = ENGINE.export_zip(b["name"], include_data=(kind == "zip_all"))
            return {"path": str(p), "bytes": p.stat().st_size}
        if path == "/api/import":
            p = Path(b["path"])
            if p.suffix.lower() == ".json":
                name = ENGINE.import_web_json(p, b.get("name"))
            else:
                name = ENGINE.import_folder(p, b.get("name"))
            shutil.rmtree(p.parent, ignore_errors=True)
            return {"name": name}
        if path == "/api/open_folder":
            if b.get("logs"):
                target = E.home_dir() / "logs"
                target.mkdir(exist_ok=True)
            else:
                target = E.models_dir() / b["name"] if b.get("name") else Path(b["path"]) if b.get("path") else E.home_dir()
            open_in_file_manager(target)
            return {"ok": True}
        if path == "/api/install_gpu":
            if ENGINE.busy():
                raise RuntimeError("Stop the current job first.")
            gpu_setup.start(relaunch_args=sys.argv[1:])
            threading.Thread(target=_shutdown_soon, daemon=True).start()
            return {"ok": True, "message": "The app will close, install GPU support in a new window, then open again."}
        if path == "/api/quit":
            if ENGINE.busy():
                ENGINE.stop()
            threading.Thread(target=_shutdown_soon, daemon=True).start()
            return {"ok": True}
        self._err("Not found", 404)
        return None

    def _generate(self, b):
        it = ENGINE.generate(
            b.get("prompt", ""), max_tokens=int(b.get("max_tokens", 200)), temperature=float(b.get("temperature", 0.8)),
            top_k=int(b.get("top_k", 0)), top_p=float(b.get("top_p", 1.0)), min_p=float(b.get("min_p", 0.0)),
            repetition_penalty=float(b.get("repetition_penalty", 1.0)), rep_window=int(b.get("rep_window", 64)),
            stop_at_eot=bool(b.get("stop_at_eot", True)), seed=(int(b["seed"]) if str(b.get("seed", "")).strip() else None))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def chunk(data: bytes):
            self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
        try:
            for d in it:
                chunk((dumps(d) + "\n").encode())
                self.wfile.flush()
            chunk(b'{"done":true}\n')
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            ENGINE.stop_generation()
            return None
        except Exception as e:
            chunk((json.dumps({"error": str(e)}) + "\n").encode())
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        return None


def _save_if_open():
    try:
        while ENGINE.busy():
            ENGINE.stop()
            time.sleep(0.2)
    except Exception:
        pass


def _shutdown_soon():
    time.sleep(0.5)
    _save_if_open()
    if SERVER:
        SERVER.shutdown()


def _watchdog(idle_minutes: float):
    """Closes the app when no browser tab has been open for a while and nothing is running."""
    hub = ENGINE.events
    while True:
        time.sleep(10)
        if hub.listeners == 0 and not ENGINE.busy() and time.time() - hub.last_seen > idle_minutes * 60:
            if SERVER:
                SERVER.shutdown()
            return


def serve(port: int, idle_minutes: float = 3.0) -> ThreadingHTTPServer:
    global SERVER
    SERVER = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    SERVER.daemon_threads = True
    if idle_minutes > 0:
        threading.Thread(target=_watchdog, args=(idle_minutes,), daemon=True).start()
    return SERVER
