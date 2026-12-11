"""Builds the installer for the computer this runs on.

  Windows -> dist/AnythingToLLM-Setup-Windows-x64.exe   (Inno Setup)
  macOS   -> dist/AnythingToLLM-macOS-AppleSilicon.dmg
  Linux   -> dist/AnythingToLLM-Linux-x64.tar.gz       (with install.sh)

The installer holds its own copy of Python (python-build-standalone), PyTorch
and the app, so nothing else needs to be installed. Run from the desktop folder:

  python build/build.py
"""
from __future__ import annotations

import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # the desktop folder
WORK = ROOT / "build" / "work"
DIST = ROOT / "dist"
APP = "Anything to LLM"
PY_MINOR = "3.12"

SYS = platform.system()
TRIPLE = {
    "Windows": "x86_64-pc-windows-msvc",
    "Darwin": "aarch64-apple-darwin",
    "Linux": "x86_64-unknown-linux-gnu",
}[SYS]


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def version() -> str:
    for line in (ROOT / "anything_llm" / "__init__.py").read_text().splitlines():
        if line.startswith("__version__"):
            return line.split('"')[1]
    raise SystemExit("no version")


def fetch_python(dst: Path):
    """Downloads a standalone Python from astral-sh/python-build-standalone."""
    req = urllib.request.Request("https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest",
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "anything-to-llm-build"})
    tok = os.environ.get("GITHUB_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    rel = json.load(urllib.request.urlopen(req))
    want = [a for a in rel["assets"] if a["name"].startswith(f"cpython-{PY_MINOR}.") and
            a["name"].endswith(f"-{TRIPLE}-install_only_stripped.tar.gz")]
    if not want:
        want = [a for a in rel["assets"] if a["name"].startswith(f"cpython-{PY_MINOR}.") and
                a["name"].endswith(f"-{TRIPLE}-install_only.tar.gz")]
    asset = sorted(want, key=lambda a: a["name"])[-1]
    tgz = WORK / asset["name"]
    if not tgz.exists():
        print("Downloading", asset["name"], flush=True)
        urllib.request.urlretrieve(asset["browser_download_url"], tgz)
    with tarfile.open(tgz) as t:
        t.extractall(dst.parent)          # makes a "python" folder
    return dst


def py_exe(pydir: Path) -> Path:
    return pydir / "python.exe" if SYS == "Windows" else pydir / "bin" / "python3"


def install_packages(py: Path):
    pip = [py, "-m", "pip", "--disable-pip-version-check", "--no-cache-dir", "install"]
    run(pip + ["--upgrade", "pip"])
    if SYS == "Linux":
        # The default Linux wheel bundles 3 GB of CUDA. Use the CPU one; the app can add CUDA later.
        run(pip + ["torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
    else:
        run(pip + ["torch"])           # Windows: CPU build. macOS: includes Apple GPU (Metal) support.
    run(pip + [str(ROOT)])


def slim(pydir: Path):
    """Removes files that are only needed to compile code, to make the installer smaller."""
    site = next(pydir.rglob("site-packages"))
    torch_dir = site / "torch"
    for sub in ("include", "test", "testing/_internal/opinfo", "share/cmake"):
        shutil.rmtree(torch_dir / sub, ignore_errors=True)
    for f in glob.glob(str(torch_dir / "lib" / "*.lib")) + glob.glob(str(torch_dir / "lib" / "*.a")):
        os.remove(f)
    for d in list(pydir.rglob("__pycache__")):
        shutil.rmtree(d, ignore_errors=True)
    for name in ("idlelib", "turtledemo", "tkinter", "ensurepip", "lib2to3"):
        for d in pydir.rglob(name):
            if d.is_dir() and d.parent.name.startswith("python3") or d.parent.name == "Lib":
                shutil.rmtree(d, ignore_errors=True)


def make_icons(out: Path):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        run([sys.executable, "-m", "pip", "install", "pillow"])
        from PIL import Image, ImageDraw
    S = 1024
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, S - 1, S - 1], radius=224, fill=(79, 70, 229, 255))
    w = 64
    for y, x2 in ((352, 448), (512, 544), (672, 384)):
        d.line([(224, y), (x2, y)], fill="white", width=w)
        d.ellipse([224 - w // 2, y - w // 2, 224 + w // 2, y + w // 2], fill="white")
        d.ellipse([x2 - w // 2, y - w // 2, x2 + w // 2, y + w // 2], fill="white")
    d.line([(608, 320), (800, 512), (608, 704)], fill="white", width=w, joint="curve")
    for x, y in ((608, 320), (608, 704)):
        d.ellipse([x - w // 2, y - w // 2, x + w // 2, y + w // 2], fill="white")
    d.ellipse([800 - 48, 512 - 48, 800 + 48, 512 + 48], fill=(253, 224, 71, 255))
    im.save(out / "icon.png")
    im.save(out / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    if SYS == "Darwin":
        im.save(out / "icon.icns")


def smoke_test(py: Path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    run([py, "-m", "anything_llm.selftest"], env=env)


def build_windows(stage: Path, ver: str):
    iscc = shutil.which("iscc") or r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
    if not Path(iscc).exists():
        run(["choco", "install", "innosetup", "-y", "--no-progress"])
    run([iscc, f"/DAppVersion={ver}", f"/DSourceDir={stage}", f"/DOutDir={DIST}", HERE / "windows" / "installer.iss"])


def build_macos(stage: Path, ver: str):
    app = WORK / "dmg" / f"{APP}.app"
    shutil.rmtree(app.parent, ignore_errors=True)
    (app / "Contents" / "MacOS").mkdir(parents=True)
    res = app / "Contents" / "Resources"
    shutil.copytree(stage / "python", res / "python", symlinks=True)
    shutil.copy(stage / "icon.icns", res / "icon.icns")
    launcher = app / "Contents" / "MacOS" / "AnythingToLLM"
    launcher.write_text('#!/bin/bash\nDIR="$(cd "$(dirname "$0")/../Resources" && pwd)"\n'
                        'exec "$DIR/python/bin/python3" -m anything_llm "$@"\n')
    launcher.chmod(0o755)
    plist = (HERE / "macos" / "Info.plist").read_text().replace("@VERSION@", ver)
    (app / "Contents" / "Info.plist").write_text(plist)
    run(["xattr", "-cr", app])
    run(["codesign", "--force", "--deep", "--sign", "-", app])
    os.symlink("/Applications", app.parent / "Applications")
    shutil.copy(HERE / "macos" / "README-first.txt", app.parent / "READ ME FIRST.txt")
    out = DIST / "AnythingToLLM-macOS-AppleSilicon.dmg"
    run(["hdiutil", "create", "-volname", APP, "-srcfolder", app.parent, "-ov", "-format", "UDZO", out])


def build_linux(stage: Path, ver: str):
    for f in ("install.sh", "anything-to-llm", "uninstall.sh"):
        shutil.copy(HERE / "linux" / f, stage / f)
        (stage / f).chmod(0o755)
    out = DIST / "AnythingToLLM-Linux-x64.tar.gz"
    with tarfile.open(out, "w:gz") as t:
        t.add(stage, arcname="AnythingToLLM")


def main():
    ver = version()
    WORK.mkdir(parents=True, exist_ok=True)
    DIST.mkdir(exist_ok=True)
    stage = WORK / "stage"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    pydir = fetch_python(stage / "python")
    py = py_exe(pydir)
    install_packages(py)
    slim(pydir)
    make_icons(stage)
    smoke_test(py)
    for d in list(pydir.rglob("__pycache__")):
        shutil.rmtree(d, ignore_errors=True)
    {"Windows": build_windows, "Darwin": build_macos, "Linux": build_linux}[SYS](stage, ver)
    print("Built:", *[p.name for p in DIST.iterdir()])


if __name__ == "__main__":
    main()
