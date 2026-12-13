"""Installs the NVIDIA (CUDA) version of PyTorch, so training runs on the graphics card.

The app cannot replace PyTorch while it is using it, so it closes first. A
helper window downloads the CUDA version (about 2.5 to 3.5 GB), then opens
the app again.

The download is done here, not by pip, so that it can continue where it
stopped if the connection drops (also after a restart), and its checksum is
checked before anything is installed.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from . import engine as E

# The CUDA builds of PyTorch, newest first: (index, the CUDA version the NVIDIA driver must
# support, the oldest graphics card generation (compute capability) the build supports).
# CUDA 13 needs a recent driver (580 or newer) and a card from 2018 or later (Turing, GTX 16xx / RTX 20xx).
# Older cards (for example a GTX 10xx) need CUDA 12.6 or older.
BUILDS = [
    ("https://download.pytorch.org/whl/cu130", 13.0, 7.5),
    ("https://download.pytorch.org/whl/cu128", 12.8, 7.0),
    ("https://download.pytorch.org/whl/cu126", 12.6, 5.0),
    ("https://download.pytorch.org/whl/cu124", 12.4, 5.0),
    ("https://download.pytorch.org/whl/cu121", 12.1, 5.0),
    ("https://download.pytorch.org/whl/cu118", 11.8, 3.7),
]

HELPER = r'''
import hashlib, html, json, os, re, shutil, subprocess, sys, time, urllib.request, urllib.error
pid, py, log_path, done_path, relaunch = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5])
BUILDS, dl_dir = json.loads(sys.argv[6]), sys.argv[7]
os.makedirs(dl_dir, exist_ok=True)
logf = open(log_path, "a", encoding="utf-8")

def say(msg="", end="\n"):
    print(msg, end=end, flush=True)
    if end == "\n":
        logf.write(time.strftime("%H:%M:%S ") + str(msg) + "\n"); logf.flush()

def alive(p):
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {p}", "/NH"], capture_output=True, text=True).stdout
        return str(p) in out
    try:
        os.kill(p, 0); return True
    except OSError:
        return False

def finish(ok, gpu, error=""):
    with open(done_path, "w", encoding="utf-8") as f:
        json.dump({"ok": ok, "gpu": gpu, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "error": error[-3000:]}, f)
    if ok and gpu:
        say("\nDone. GPU support is installed. Opening Anything to LLM again...")
        time.sleep(2)
    else:
        say("\nGPU support was NOT installed: " + error)
        say("The app still works on the CPU. The details are in: " + log_path)
        say("If the download was cut off, try again: it continues where it stopped.")
        try:
            input("\nPress Enter to close this window and open the app again.")
        except Exception:
            time.sleep(60)
    pyw = py[:-len("python.exe")] + "pythonw.exe" if os.name == "nt" and py.lower().endswith("python.exe") else py
    subprocess.Popen([pyw, "-m", "anything_llm"] + relaunch, close_fds=True)
    sys.exit(0)

def wheel_tags():
    v = f"cp{sys.version_info.major}{sys.version_info.minor}"
    if os.name == "nt":
        plat = ("win_amd64",)
    elif sys.platform.startswith("linux"):
        plat = ("manylinux", "linux_x86_64")
    else:
        plat = ("macosx",)
    return v, plat

def find_wheel(index):
    """Reads the package index page and returns (url, filename, sha256) of the newest torch wheel for this computer."""
    from pip._vendor.packaging.version import Version
    req = urllib.request.Request(index.rstrip("/") + "/torch/", headers={"User-Agent": "anything-to-llm"})
    page = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
    cp, plats = wheel_tags()
    best = None
    for href in re.findall(r'href="([^"]+)"', page):
        href = html.unescape(href)
        url, _, frag = href.partition("#")
        name = urllib.request.unquote(url.rsplit("/", 1)[-1])
        if not name.endswith(".whl") or f"-{cp}-{cp}-" not in name or not any(p in name for p in plats):
            continue
        if "x86_64" not in name and "amd64" not in name:
            continue
        try:
            ver = Version(name.split("-")[1])
        except Exception:
            continue
        if ver.is_prerelease:
            continue
        sha = frag.split("=", 1)[1] if frag.startswith("sha256=") else None
        if not url.startswith("http"):
            url = urllib.request.urljoin(index.rstrip("/") + "/torch/", url)
        if best is None or ver > best[0]:
            best = (ver, url, name, sha)
    return best

def download(url, dest, sha):
    """Downloads with resume. Keeps trying through dropped connections."""
    part = dest + ".part"
    total = None
    fails = 0
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "anything-to-llm", **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:      # the server does not resume: start again
                    have = 0
                length = int(r.headers.get("Content-Length") or 0)
                total = have + length if length else total
                mode = "ab" if have else "wb"
                t0, got0 = time.time(), have
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk); have += len(chunk)
                        el = max(1e-6, time.time() - t0)
                        rate = (have - got0) / el / 2**20
                        pct = f"{100 * have / total:5.1f}%" if total else ""
                        say(f"\r  {have / 2**30:6.2f} GB {('of %.2f GB' % (total / 2**30)) if total else ''}  {pct}  {rate:5.1f} MB/s   ", end="")
            print()
            if total and have < total:
                raise IOError(f"the connection closed early ({have:,} of {total:,} bytes)")
            break
        except (urllib.error.URLError, OSError, IOError) as e:
            fails += 1
            print()
            if isinstance(e, urllib.error.HTTPError) and e.code == 416:   # already complete
                break
            if fails > 40:
                raise RuntimeError(f"the download kept failing ({e})")
            wait = min(60, 3 * fails)
            say(f"  The download was interrupted ({e}). Trying again in {wait} s (attempt {fails + 1})...")
            time.sleep(wait)
    if sha:
        say("  Checking the file...")
        h = hashlib.sha256()
        with open(part, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        if h.hexdigest() != sha:
            os.remove(part)
            raise RuntimeError("the downloaded file was damaged (checksum mismatch). Try again.")
    os.replace(part, dest)

def pip(args):
    cmd = [py, "-m", "pip", "--disable-pip-version-check", "--no-input"] + args
    say("> " + " ".join(cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    tail = []
    for line in p.stdout:
        print(line, end="", flush=True); logf.write(line); tail = (tail + [line])[-15:]
    return p.wait() == 0, "".join(tail)

say("Anything to LLM: installing NVIDIA GPU (CUDA) support.")
say("Waiting for the app to close...")
for _ in range(240):
    if not alive(pid):
        break
    time.sleep(0.5)

def gpu_info():
    """The graphics card's name and compute capability, and the newest CUDA version its driver supports."""
    info = {"name": None, "cc": None, "driver": None, "cuda": None}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        name, cc, drv = [x.strip() for x in out.split(",")]
        info.update(name=name, driver=drv)
        try:
            info["cc"] = float(cc)
        except ValueError:
            pass
    except Exception as e:
        say(f"  (Could not read the graphics card details: {e})")
    try:
        m = re.search(r"CUDA Version:\s*([0-9.]+)", subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout)
        if m:
            info["cuda"] = float(m.group(1))
    except Exception:
        pass
    return info

def check_gpu():
    """Loads the new PyTorch in a fresh Python and really runs a small calculation on the graphics card."""
    code = ("import torch\n"
            "ok = torch.cuda.is_available()\n"
            "if ok:\n"
            "    x = torch.randn(64, 64, device='cuda'); (x @ x).sum().item()\n"
            "    print('OK', torch.version.cuda, torch.cuda.get_device_name(0))\n"
            "else:\n"
            "    print('NO', torch.version.cuda)\n")
    r = subprocess.run([py, "-c", code], capture_output=True, text=True)
    say("Check: " + (r.stdout.strip() or "failed"))
    return r.stdout.strip().startswith("OK"), r.stderr.strip()[-800:]

try:
    g = gpu_info()
    say(f"Graphics card: {g['name'] or 'unknown'} (compute capability {g['cc'] or 'unknown'}), "
        f"driver {g['driver'] or 'unknown'}, supports CUDA up to {g['cuda'] or 'unknown'}")
    builds = [b for b in BUILDS if (g["cuda"] is None or g["cuda"] >= b[1]) and (g["cc"] is None or g["cc"] >= b[2])]
    if not builds:
        finish(False, False, f"This graphics card ({g['name']}) or its driver is too old for PyTorch. "
                             "Update the NVIDIA driver (from nvidia.com) and try again.")
    if g["cuda"] is not None and g["cuda"] < 12.8:
        say("Tip: a newer NVIDIA driver lets you use a newer, faster CUDA version. This install picks one that works with your driver now.")
    last_error = "No CUDA build of PyTorch was found for this computer, or download.pytorch.org could not be reached."
    tries = 0
    for index, need_cuda, min_cc in builds:
        if tries >= 3:
            break
        say("\nLooking for PyTorch with CUDA at " + index + " ...")
        try:
            found = find_wheel(index)
        except Exception as e:
            say(f"  Could not read it: {e}")
            continue
        if not found:
            say("  No PyTorch for this computer there.")
            continue
        tries += 1
        ver, url, name, sha = found
        # Only one big download is kept at a time.
        for f in os.listdir(dl_dir):
            if f.startswith("torch-") and not f.startswith(name):
                try:
                    os.remove(os.path.join(dl_dir, f))
                except OSError:
                    pass
        size_hint = 3.5 * 2**30
        free = shutil.disk_usage(dl_dir).free
        if free < 2.5 * size_hint:
            finish(False, False, f"Not enough free disk space: {free / 2**30:.1f} GB free, about {2.5 * size_hint / 2**30:.0f} GB needed. Free some space and try again.")
        dest = os.path.join(dl_dir, name)
        say(f"Downloading {name} (PyTorch {ver}). This can take a while.")
        if not os.path.exists(dest):
            download(url, dest, sha)
        say("Installing...")
        ok, tail = pip(["install", "--force-reinstall", "--no-deps", dest])
        if ok:
            # Any extra libraries that this PyTorch needs (from PyPI and the PyTorch index).
            ok, tail = pip(["install", dest, "--extra-index-url", index])
        if not ok:
            last_error = "pip could not install the downloaded file:\n" + tail
            continue
        gpu, err = check_gpu()
        if gpu:
            try:
                os.remove(dest)          # no longer needed
            except OSError:
                pass
            finish(True, True)
        say("  This CUDA version does not work with this graphics card or driver. Trying an older one...")
        last_error = ("PyTorch with CUDA was installed, but it cannot use the graphics card. "
                      "Updating the NVIDIA driver (from nvidia.com) may help.\n" + err)
    finish(False, False, last_error)
except SystemExit:
    raise
except BaseException as e:
    import traceback
    logf.write(traceback.format_exc())
    finish(False, False, f"{type(e).__name__}: {e}")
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
    dl_dir = E.home_dir() / "downloads"
    args = [py, "-I", str(helper), str(os.getpid()), py, str(log), str(done), json.dumps(list(relaunch_args)),
            json.dumps(BUILDS), str(dl_dir)]
    if os.name == "nt":
        subprocess.Popen(args, creationflags=subprocess.CREATE_NEW_CONSOLE, close_fds=True)
    else:
        term = None
        for t in (["x-terminal-emulator", "-e"], ["gnome-terminal", "--"], ["konsole", "-e"], ["xterm", "-e"]):
            if any((Path(p) / t[0]).exists() for p in os.environ.get("PATH", "").split(os.pathsep)):
                term = t
                break
        subprocess.Popen((term or []) + args, start_new_session=True, close_fds=True)
