"""Installs the NVIDIA (CUDA) version of PyTorch, so training runs on the graphics card.

The app cannot replace PyTorch while it is using it, so it closes first. A
helper window downloads the CUDA version (about 2.5 GB), then opens the app again.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from . import engine as E

# Newest CUDA first. pip tries the next one if a version is not offered for this computer.
INDEXES = ["https://download.pytorch.org/whl/cu130", "https://download.pytorch.org/whl/cu128", "https://download.pytorch.org/whl/cu126"]

HELPER = r'''
import json, os, subprocess, sys, time
pid, py, log, done, relaunch = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5])
INDEXES = json.loads(sys.argv[6])
def alive(p):
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {p}", "/NH"], capture_output=True, text=True).stdout
        return str(p) in out
    try:
        os.kill(p, 0); return True
    except OSError:
        return False
print("Anything to LLM: installing GPU (CUDA) support. This downloads about 2.5 GB.")
print("Waiting for the app to close...")
for _ in range(120):
    if not alive(pid): break
    time.sleep(0.5)
def pip(args, lf):
    cmd = [py, "-m", "pip", "--disable-pip-version-check", "--no-input"] + args
    print("\n> " + " ".join(cmd) + "\n", flush=True)
    lf.write("> " + " ".join(cmd) + "\n")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True); lf.write(line)
    return p.wait() == 0
ok = False
with open(log, "a", encoding="utf-8") as lf:
    for index in INDEXES:
        if pip(["install", "--upgrade", "--force-reinstall", "--no-deps", "torch", "--index-url", index], lf):
            ok = pip(["install", "--upgrade", "torch", "--index-url", index, "--extra-index-url", "https://pypi.org/simple"], lf)
            break
check = subprocess.run([py, "-c", "import torch;print(torch.cuda.is_available())"], capture_output=True, text=True)
gpu = check.stdout.strip() == "True"
with open(done, "w", encoding="utf-8") as f:
    json.dump({"ok": ok, "gpu": gpu, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "error": check.stderr[-2000:]}, f)
print("\nDone." if ok and gpu else "\nSomething went wrong (see above). The app will still work on the CPU.")
pyw = py.replace("python.exe", "pythonw.exe") if os.name == "nt" else py
subprocess.Popen([pyw, "-m", "anything_llm"] + relaunch, close_fds=True)
time.sleep(3 if ok and gpu else 30)
'''


def _paths():
    d = E.home_dir() / "logs"
    d.mkdir(exist_ok=True)
    return d / "gpu_install.log", d / "gpu_install.json", d / "gpu_helper.py"


def status():
    _, done, _ = _paths()
    try:
        return json.loads(done.read_text("utf-8"))
    except Exception:
        return None


def start(relaunch_args=()):
    log, done, helper = _paths()
    helper.write_text(HELPER, "utf-8")
    if done.exists():
        done.unlink()
    py = sys.executable
    if os.name == "nt" and py.lower().endswith("pythonw.exe"):
        py = py[:-len("pythonw.exe")] + "python.exe"
    args = [py, str(helper), str(os.getpid()), py, str(log), str(done), json.dumps(list(relaunch_args)), json.dumps(INDEXES)]
    if os.name == "nt":
        subprocess.Popen(args, creationflags=subprocess.CREATE_NEW_CONSOLE, close_fds=True)
    else:
        term = None
        for t in (["x-terminal-emulator", "-e"], ["gnome-terminal", "--"], ["konsole", "-e"], ["xterm", "-e"]):
            if any((Path(p) / t[0]).exists() for p in os.environ.get("PATH", "").split(os.pathsep)):
                term = t
                break
        subprocess.Popen((term or []) + args, start_new_session=True, close_fds=True)
