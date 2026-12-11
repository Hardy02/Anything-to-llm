"""A quick check that the app works: python -m anything_llm.selftest

It makes a tiny model from a short text in a temporary folder, trains it for a
few steps, generates text, saves and reloads it, and exports it.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path


def main() -> int:
    home = Path(tempfile.mkdtemp(prefix="anyllm-test-"))
    os.environ["ANYLLM_HOME"] = str(home)
    from . import engine as E
    t0 = time.time()
    print("PyTorch", E.torch.__version__, "| devices:", [d["id"] for d in E.devices()])
    src = home / "text.txt"
    src.write_text(("The quick brown fox jumps over the lazy dog. " * 40 + "\n") * 60, "utf-8")
    eng = E.Engine()

    def wait():
        while eng.busy():
            time.sleep(0.1)
        if eng.job.get("error"):
            raise SystemExit("FAILED: " + eng.job["error"])
        print(" ", eng.job["status"])

    eng.create_model("test", [str(src)], {"n_layer": 2, "n_embd": 32, "n_head": 2, "n_ctx": 32}, {"kind": "bpe", "vocab_size": 300})
    wait()
    eng.train({"steps": 30, "batch_size": 8, "eval_every": 10, "save_every": 1000, "device": "cpu"})
    wait()
    h = eng.history
    assert h["train"] and h["val"], "no loss history"
    assert h["train"][-1][1] < h["train"][0][1], "the loss did not go down"
    out = "".join(d["t"] for d in eng.generate("The quick", max_tokens=20, temperature=0.8, top_p=0.9, top_k=50, seed=1))
    print("  generated:", ascii(out[:60]))
    name = eng.md.path.name
    eng.close_model()
    eng.open_model(name, "cpu")
    out2 = "".join(d["t"] for d in eng.generate("The quick", max_tokens=5, temperature=0))
    print("  reloaded, greedy:", ascii(out2))
    z = eng.export_zip(name)
    g = E.export_gguf(name, "f16")
    print(f"  exported {z.name} ({z.stat().st_size:,} bytes) and {g.name} ({g.stat().st_size:,} bytes)")
    eng.close_model()
    imp = E.import_hf_folder(z, "reimported")
    print("  re-imported as", imp)
    print(f"OK in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
