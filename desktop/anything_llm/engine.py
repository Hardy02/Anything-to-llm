"""The machine-learning part of Anything to LLM (desktop).

A GPT-2 style transformer in PyTorch: tokenizer training, data preparation,
training, text generation, and saving. A saved model folder is a normal
Hugging Face GPT-2 model (config.json, model.safetensors, tokenizer.json), so
other tools can load it too.

There are no size limits here. Only the memory of the computer (and of the
graphics card) sets a limit.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

APP_NAME = "Anything to LLM"
EOT = "<|endoftext|>"


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
def home_dir() -> Path:
    p = Path(os.environ.get("ANYLLM_HOME") or (Path.home() / APP_NAME))
    (p / "models").mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    return home_dir() / "models"


def safe_name(name: str) -> str:
    name = re.sub(r"[^\w\- .()]+", "_", (name or "").strip()).strip(" .")
    return name[:80] or "model"


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------
def devices() -> list[dict]:
    out = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out.append({"id": f"cuda:{i}", "name": f"{p.name} (NVIDIA GPU, {p.total_memory / 2**30:.1f} GB)", "gpu": True})
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        out.append({"id": "mps", "name": "Apple GPU (Metal)", "gpu": True})
    out.append({"id": "cpu", "name": f"CPU ({os.cpu_count()} threads)", "gpu": False})
    return out


def best_device() -> str:
    return devices()[0]["id"]


def system_info() -> dict:
    has_nvidia = shutil.which("nvidia-smi") is not None
    return {
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "devices": devices(),
        "cuda_build": torch.version.cuda,
        "nvidia_driver_found": has_nvidia,
        "can_install_gpu": has_nvidia and not torch.cuda.is_available() and sys.platform != "darwin",
        "home": str(home_dir()),
        "threads": torch.get_num_threads(),
    }


# ---------------------------------------------------------------------------
# The model: GPT-2
# ---------------------------------------------------------------------------
@dataclass
class GPTConfig:
    vocab_size: int = 8192
    n_ctx: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0

    def check(self):
        for k in ("vocab_size", "n_ctx", "n_layer", "n_head", "n_embd"):
            if int(getattr(self, k)) < 1:
                raise ValueError(f"{k} must be 1 or more.")
        if self.n_embd % self.n_head:
            raise ValueError(f"The width ({self.n_embd}) must divide evenly by the number of heads ({self.n_head}).")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be from 0 to less than 1.")


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.n_head = c.n_head
        self.dropout = c.dropout
        self.ln_1 = nn.LayerNorm(c.n_embd, eps=1e-5)
        self.c_attn = nn.Linear(c.n_embd, 3 * c.n_embd)
        self.attn_proj = nn.Linear(c.n_embd, c.n_embd)
        self.ln_2 = nn.LayerNorm(c.n_embd, eps=1e-5)
        self.c_fc = nn.Linear(c.n_embd, 4 * c.n_embd)
        self.mlp_proj = nn.Linear(4 * c.n_embd, c.n_embd)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(self.ln_1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.attn_proj(y))
        x = x + self.drop(self.mlp_proj(F.gelu(self.c_fc(self.ln_2(x)), approximate="tanh")))
        return x


class GPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        c.check()
        self.config = c
        self.wte = nn.Embedding(c.vocab_size, c.n_embd)
        self.wpe = nn.Embedding(c.n_ctx, c.n_embd)
        self.drop = nn.Dropout(c.dropout)
        self.h = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.n_embd, eps=1e-5)
        # Like GPT-2: the output layer shares its weights with the token embeddings.
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("attn_proj.weight") or n.endswith("mlp_proj.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx):
        T = idx.shape[1]
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for b in self.h:
            x = b(x)
        return self.ln_f(x) @ self.wte.weight.T

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def count_params(c: GPTConfig) -> int:
    C, L = c.n_embd, c.n_layer
    return c.vocab_size * C + c.n_ctx * C + L * (12 * C * C + 13 * C) + 2 * C


# Names in a Hugging Face GPT2LMHeadModel. Its Conv1D layers store weights
# transposed (in × out) compared with nn.Linear (out × in).
def to_hf_state(model: GPT) -> dict:
    sd, out = model.state_dict(), {}
    out["transformer.wte.weight"] = sd["wte.weight"]
    out["transformer.wpe.weight"] = sd["wpe.weight"]
    out["transformer.ln_f.weight"] = sd["ln_f.weight"]
    out["transformer.ln_f.bias"] = sd["ln_f.bias"]
    for i in range(model.config.n_layer):
        p, q = f"h.{i}.", f"transformer.h.{i}."
        for a, b in (("ln_1", "ln_1"), ("ln_2", "ln_2")):
            out[q + b + ".weight"] = sd[p + a + ".weight"]
            out[q + b + ".bias"] = sd[p + a + ".bias"]
        for a, b in (("c_attn", "attn.c_attn"), ("attn_proj", "attn.c_proj"), ("c_fc", "mlp.c_fc"), ("mlp_proj", "mlp.c_proj")):
            out[q + b + ".weight"] = sd[p + a + ".weight"].t()
            out[q + b + ".bias"] = sd[p + a + ".bias"]
    return {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in out.items()}


def from_hf_state(model: GPT, hf: dict):
    sd = {}
    g = lambda k: hf[k] if k in hf else hf[k.replace("transformer.", "", 1)]
    sd["wte.weight"] = g("transformer.wte.weight")
    sd["wpe.weight"] = g("transformer.wpe.weight")
    sd["ln_f.weight"] = g("transformer.ln_f.weight")
    sd["ln_f.bias"] = g("transformer.ln_f.bias")
    for i in range(model.config.n_layer):
        p, q = f"h.{i}.", f"transformer.h.{i}."
        for a, b in (("ln_1", "ln_1"), ("ln_2", "ln_2")):
            sd[p + a + ".weight"] = g(q + b + ".weight")
            sd[p + a + ".bias"] = g(q + b + ".bias")
        for a, b in (("c_attn", "attn.c_attn"), ("attn_proj", "attn.c_proj"), ("c_fc", "mlp.c_fc"), ("mlp_proj", "mlp.c_proj")):
            sd[p + a + ".weight"] = g(q + b + ".weight").t()
            sd[p + a + ".bias"] = g(q + b + ".bias")
    model.load_state_dict(sd)


def hf_config(c: GPTConfig, eot_id: int) -> dict:
    return {
        "architectures": ["GPT2LMHeadModel"], "model_type": "gpt2",
        "vocab_size": c.vocab_size, "n_positions": c.n_ctx, "n_ctx": c.n_ctx,
        "n_embd": c.n_embd, "n_layer": c.n_layer, "n_head": c.n_head, "n_inner": None,
        "activation_function": "gelu_new", "layer_norm_epsilon": 1e-5,
        "resid_pdrop": c.dropout, "embd_pdrop": c.dropout, "attn_pdrop": c.dropout,
        "initializer_range": 0.02, "bos_token_id": eot_id, "eos_token_id": eot_id,
        "tie_word_embeddings": True, "torch_dtype": "float32",
    }


# ---------------------------------------------------------------------------
# Tokenizers (Hugging Face `tokenizers`, written in Rust, so it is fast)
# ---------------------------------------------------------------------------
def train_tokenizer(texts, kind: str, vocab_size: int):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    # "bytes" is the smallest possible vocabulary: 256 bytes and the end-of-text token, no merges.
    size = len(alphabet) + 1 if kind == "bytes" else max(len(alphabet) + 1, int(vocab_size))
    trainer = trainers.BpeTrainer(vocab_size=size, special_tokens=[EOT], initial_alphabet=alphabet,
                                  min_frequency=2, show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))


def token_text(tok, i: int) -> str:
    return tok.decode([i], skip_special_tokens=False)


# ---------------------------------------------------------------------------
# Reading text files of any size
# ---------------------------------------------------------------------------
TEXT_CHUNK = 1 << 20  # characters per piece


def read_pieces(paths, chunk=TEXT_CHUNK):
    """Yields (file_index, text) pieces of about `chunk` characters, cut at line ends."""
    for fi, p in enumerate(paths):
        with open(p, "r", encoding="utf-8", errors="replace", newline=None) as f:
            rest = ""
            while True:
                block = f.read(chunk)
                if not block:
                    break
                block = rest + block
                cut = block.rfind("\n")
                if cut < 0 or cut < len(block) // 2:
                    rest, block = "", block
                else:
                    rest, block = block[cut + 1:], block[:cut + 1]
                yield fi, block
            if rest:
                yield fi, rest


def strip_gutenberg(text: str) -> str:
    a = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n", text)
    b = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", text)
    if a and b and a.end() < b.start():
        return text[a.end():b.start()]
    return text


# ---------------------------------------------------------------------------
# A model folder on disk
# ---------------------------------------------------------------------------
@dataclass
class TrainSettings:
    steps: int = 2000
    batch_size: int = 32
    grad_accum: int = 1
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup: int = 100
    weight_decay: float = 0.1
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_every: int = 100
    eval_batches: int = 20
    save_every: int = 500
    device: str = "auto"
    precision: str = "auto"   # auto, fp32, bf16, fp16
    seed: int | None = None

    @classmethod
    def from_dict(cls, d):
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k) and v is not None and v != "":
                cur = getattr(s, k)
                setattr(s, k, type(cur)(v) if isinstance(cur, (int, float, str)) and not isinstance(cur, bool) else v)
        if s.steps < 1 or s.batch_size < 1 or s.grad_accum < 1:
            raise ValueError("Steps, batch size and gradient accumulation must be 1 or more.")
        s.eval_every = max(1, s.eval_every)
        s.save_every = max(1, s.save_every)
        s.eval_batches = max(1, s.eval_batches)
        return s


class ModelDir:
    def __init__(self, path: Path):
        self.path = Path(path)

    # files
    config_json = property(lambda s: s.path / "config.json")
    weights = property(lambda s: s.path / "model.safetensors")
    tokenizer_json = property(lambda s: s.path / "tokenizer.json")
    meta_json = property(lambda s: s.path / "anything_llm.json")
    optim_pt = property(lambda s: s.path / "training_state.pt")
    data_dir = property(lambda s: s.path / "data")
    sources_dir = property(lambda s: s.path / "sources")

    def meta(self) -> dict:
        try:
            return json.loads(self.meta_json.read_text("utf-8"))
        except Exception:
            return {}

    def save_meta(self, m: dict):
        tmp = self.meta_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(m, indent=1), "utf-8")
        os.replace(tmp, self.meta_json)

    def gpt_config(self) -> GPTConfig:
        return GPTConfig(**self.meta()["arch"])

    def summary(self) -> dict:
        m = self.meta()
        size = sum(f.stat().st_size for f in self.path.rglob("*") if f.is_file())
        return {
            "name": self.path.name, "path": str(self.path), "arch": m.get("arch"), "params": m.get("params"),
            "step": m.get("step", 0), "tokens_seen": m.get("tokens_seen", 0), "best_val": m.get("best_val"),
            "last_val": m.get("last_val"), "tokenizer": m.get("tokenizer"), "data": m.get("data"),
            "created": m.get("created"), "updated": m.get("updated"), "disk_bytes": size,
            "has_weights": self.weights.exists(), "origin": m.get("origin"),
        }


def list_models() -> list[dict]:
    out = []
    for p in sorted(models_dir().iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if p.is_dir() and (p / "anything_llm.json").exists():
            try:
                out.append(ModelDir(p).summary())
            except Exception:
                pass
    return out


def unique_dir(name: str) -> Path:
    base = models_dir() / safe_name(name)
    p, n = base, 2
    while p.exists():
        p = base.with_name(f"{base.name} ({n})"); n += 1
    return p


# ---------------------------------------------------------------------------
# Data preparation: tokenizer + token files
# ---------------------------------------------------------------------------
def prepare_data(md: ModelDir, files: list[Path], *, kind: str, vocab_size: int, val_fraction: float,
                 reuse_tokenizer: bool, gutenberg: bool, progress, should_stop) -> dict:
    """Builds tokenizer.json (unless reused) and data/train.bin + data/val.bin."""
    files = [Path(f) for f in files]
    total_bytes = sum(f.stat().st_size for f in files) or 1
    if not files:
        raise ValueError("Add some text first.")

    def pieces():
        for fi, t in read_pieces(files):
            yield fi, (strip_gutenberg(t) if gutenberg else t)

    t0 = time.time()
    if reuse_tokenizer and md.tokenizer_json.exists():
        tok = load_tokenizer(md.tokenizer_json)
    else:
        progress(0.0, "Learning the tokenizer (byte-pair encoding)…")
        done = [0]

        def it():
            for _, t in pieces():
                done[0] += len(t.encode("utf-8", "ignore"))
                progress(min(0.45, 0.45 * done[0] / total_bytes), "Learning the tokenizer (byte-pair encoding)…")
                if should_stop():
                    raise InterruptedError("Stopped.")
                yield t
        tok = train_tokenizer(it(), kind, vocab_size)
        md.tokenizer_json.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(md.tokenizer_json))
    V = tok.get_vocab_size()
    eot = tok.token_to_id(EOT)
    dtype = np.uint16 if V <= 65536 else np.uint32
    md.data_dir.mkdir(parents=True, exist_ok=True)
    tr_path, va_path = md.data_dir / "train.bin.tmp", md.data_dir / "val.bin.tmp"
    n_tr = n_va = 0
    done = 0
    rng = random.Random(1234)
    last_file = -1
    every = max(2, round(1 / max(1e-6, val_fraction))) if val_fraction > 0 else 0
    with open(tr_path, "wb") as ftr, open(va_path, "wb") as fva:
        batch, owners = [], []

        def flush():
            nonlocal n_tr, n_va
            if not batch:
                return
            encs = tok.encode_batch(batch, add_special_tokens=False)
            for (k, new_doc), e in zip(owners, encs):
                ids = e.ids
                if new_doc:
                    ids = [eot] + ids
                arr = np.asarray(ids, dtype=dtype)
                # Every `every`-th piece goes to the validation set, the rest to training.
                if every and k % every == every - 1:
                    fva.write(arr.tobytes()); n_va += len(arr)
                else:
                    ftr.write(arr.tobytes()); n_tr += len(arr)
            batch.clear(); owners.clear()

        k = 0
        for fi, t in pieces():
            if should_stop():
                raise InterruptedError("Stopped.")
            batch.append(t); owners.append((k, fi != last_file)); last_file = fi; k += 1
            done += len(t.encode("utf-8", "ignore"))
            if len(batch) >= 8:
                flush()
                progress(0.5 + 0.5 * done / total_bytes, f"Turning text into tokens… {n_tr + n_va:,} tokens")
        flush()
    if n_tr == 0 and n_va > 0:
        os.replace(va_path, tr_path); n_tr, n_va = n_va, 0
    if n_va == 0 and n_tr > 1000 and val_fraction > 0:
        # Too little text for whole pieces: use the last part of the training tokens.
        data = np.fromfile(tr_path, dtype=dtype)
        cut = int(len(data) * (1 - val_fraction))
        data[:cut].tofile(tr_path); data[cut:].tofile(va_path)
        n_tr, n_va = cut, len(data) - cut
    os.replace(tr_path, md.data_dir / "train.bin")
    os.replace(va_path, md.data_dir / "val.bin")
    info = {"train_tokens": n_tr, "val_tokens": n_va, "dtype": np.dtype(dtype).name, "files": [f.name for f in files],
            "bytes": total_bytes, "seconds": round(time.time() - t0, 1)}
    _ = rng
    return {"vocab": V, "eot": eot, "data": info}


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def sample_next(logits: torch.Tensor, temp: float, top_k: int, top_p: float, min_p: float,
                rep_penalty: float, recent: list[int], gen: torch.Generator | None):
    logits = logits.float().clone()
    if rep_penalty and rep_penalty != 1.0 and recent:
        idx = torch.tensor(sorted(set(recent)), device=logits.device)
        v = logits[idx]
        logits[idx] = torch.where(v > 0, v / rep_penalty, v * rep_penalty)
    probs_raw = torch.softmax(logits, -1)
    if temp <= 1e-4:
        nxt = int(torch.argmax(logits))
        return nxt, probs_raw
    logits = logits / temp
    V = logits.shape[-1]
    if top_k and 0 < top_k < V:
        kth = torch.topk(logits, top_k).values[-1]
        logits[logits < kth] = -float("inf")
    probs = torch.softmax(logits, -1)
    if min_p and min_p > 0:
        probs[probs < min_p * probs.max()] = 0
    if top_p and 0 < top_p < 1:
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, -1)
        drop = cum - sp > top_p   # keep the smallest set whose sum reaches top_p
        sp[drop] = 0
        probs = torch.zeros_like(probs).scatter(0, si, sp)
    probs = probs / probs.sum()
    nxt = int(torch.multinomial(probs.cpu(), 1, generator=gen))
    return nxt, probs_raw


# ---------------------------------------------------------------------------
# The engine: one loaded model, one background job at a time
# ---------------------------------------------------------------------------
class Engine:
    def __init__(self):
        self.lock = threading.RLock()        # held during each training step and each generated token
        self.md: ModelDir | None = None
        self.model: GPT | None = None
        self.tok = None
        self.device = "cpu"
        self.job: dict | None = None         # {"kind", "status", ...}
        self._stop = threading.Event()
        self._gen_id = 0
        self.events = EventHub()
        self.history: dict = {"train": [], "val": []}

    # ---- loading -----------------------------------------------------------
    def busy(self) -> bool:
        return bool(self.job and self.job.get("running"))

    def open_model(self, name: str, device: str = "auto"):
        if self.busy():
            raise RuntimeError("Wait for the current job to finish, or stop it.")
        md = ModelDir(models_dir() / name)
        if not md.meta_json.exists():
            raise FileNotFoundError(f"No model called {name}.")
        dev = best_device() if device in (None, "", "auto") else device
        c = md.gpt_config()
        model = GPT(c)
        if md.weights.exists():
            from safetensors.torch import load_file
            from_hf_state(model, load_file(str(md.weights)))
        with self.lock:
            self.md, self.model, self.device = md, model.to(dev), dev
            self.tok = load_tokenizer(md.tokenizer_json) if md.tokenizer_json.exists() else None
            hist = md.path / "history.json"
            self.history = json.loads(hist.read_text("utf-8")) if hist.exists() else {"train": [], "val": []}
        return self.state()

    def close_model(self):
        if self.busy():
            raise RuntimeError("Stop the current job first.")
        with self.lock:
            self.md = self.model = self.tok = None
            self.history = {"train": [], "val": []}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def state(self) -> dict:
        s = {"job": self._job_public(), "model": None}
        if self.md:
            s["model"] = self.md.summary()
            s["model"]["device"] = self.device
            s["history"] = self.history
        return s

    def _job_public(self):
        if not self.job:
            return None
        return {k: v for k, v in self.job.items() if not k.startswith("_")}

    # ---- saving ------------------------------------------------------------
    def save(self, optimizer=None, extra_meta: dict | None = None):
        md, model = self.md, self.model
        from safetensors.torch import save_file
        tmp = md.weights.with_suffix(".tmp")
        save_file(to_hf_state(model), str(tmp), metadata={"format": "pt"})
        os.replace(tmp, md.weights)
        eot = self.tok.token_to_id(EOT) if self.tok else 0
        md.config_json.write_text(json.dumps(hf_config(model.config, eot), indent=1), "utf-8")
        (md.path / "generation_config.json").write_text(json.dumps({"bos_token_id": eot, "eos_token_id": eot, "do_sample": True, "temperature": 0.8, "top_p": 0.95}, indent=1), "utf-8")
        (md.path / "tokenizer_config.json").write_text(json.dumps({
            "tokenizer_class": "GPT2TokenizerFast", "bos_token": EOT, "eos_token": EOT, "unk_token": EOT,
            "model_max_length": model.config.n_ctx, "add_prefix_space": False, "clean_up_tokenization_spaces": False}, indent=1), "utf-8")
        (md.path / "special_tokens_map.json").write_text(json.dumps({"bos_token": EOT, "eos_token": EOT, "unk_token": EOT}, indent=1), "utf-8")
        readme = md.path / "README.md"
        if not readme.exists():
            readme.write_text(MODEL_README.replace("{name}", md.path.name), "utf-8")
        if optimizer is not None:
            torch.save({"optimizer": optimizer.state_dict()}, md.optim_pt)
        (md.path / "history.json").write_text(json.dumps(self.history), "utf-8")
        m = md.meta()
        m.update(extra_meta or {})
        m["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        md.save_meta(m)

    # ---- jobs --------------------------------------------------------------
    def _start_job(self, kind: str, target, **info):
        if self.busy():
            raise RuntimeError("Another job is running. Stop it first.")
        self._stop.clear()
        self.job = {"kind": kind, "running": True, "status": "Starting…", "progress": 0.0, "error": None, **info}

        def run():
            try:
                target()
                self.job["status"] = self.job.get("final") or "Done."
            except InterruptedError as e:
                self.job["status"] = str(e) or "Stopped."
            except BaseException as e:  # report every error to the page
                import traceback
                log(f"{kind} job failed:")
                traceback.print_exc()
                sys.stderr.flush()
                self.job["error"] = f"{type(e).__name__}: {e}"
                self.job["status"] = "Error."
                if isinstance(e, torch.cuda.OutOfMemoryError if hasattr(torch.cuda, "OutOfMemoryError") else RuntimeError) or "out of memory" in str(e).lower():
                    self.job["error"] += "  The graphics card ran out of memory: use a smaller batch size, a shorter context or a smaller model, or gradient accumulation."
            finally:
                self.job["running"] = False
                self.events.emit({"type": "job", "job": self._job_public()})
                self.events.emit({"type": "state", "state": self.state()})
        threading.Thread(target=run, daemon=True).start()
        self.events.emit({"type": "job", "job": self._job_public()})

    def stop(self):
        self._stop.set()

    def _progress(self, frac, status):
        self.job["progress"], self.job["status"] = float(frac), status
        self.events.emit({"type": "job", "job": self._job_public()}, throttle="job")

    # ---- create a model ----------------------------------------------------
    def create_model(self, name: str, files: list[str], arch: dict, tokenizer: dict, val_fraction: float = 0.05,
                     gutenberg: bool = True):
        if self.busy():
            raise RuntimeError("Another job is running. Stop it first.")
        path = unique_dir(name)
        path.mkdir(parents=True)
        md = ModelDir(path)
        md.sources_dir.mkdir(exist_ok=True)
        moved = []
        for f in files:
            f = Path(f)
            dst = md.sources_dir / f.name
            shutil.move(str(f), dst)
            moved.append(dst)
        a = GPTConfig(**{k: (float(v) if k == "dropout" else int(v)) for k, v in arch.items() if k in GPTConfig.__dataclass_fields__})
        a.vocab_size = 2  # set after the tokenizer is built
        a.n_embd and a.n_head and a.check()
        md.save_meta({"name": path.name, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "arch": asdict(a), "step": 0,
                      "tokenizer": {"kind": tokenizer.get("kind", "bpe"), "vocab": None}, "origin": "desktop"})

        def work():
            r = prepare_data(md, moved, kind=tokenizer.get("kind", "bpe"), vocab_size=int(tokenizer.get("vocab_size", 8192)),
                             val_fraction=float(val_fraction), reuse_tokenizer=False, gutenberg=gutenberg,
                             progress=self._progress, should_stop=self._stop.is_set)
            a.vocab_size = r["vocab"]
            m = md.meta()
            m.update({"arch": asdict(a), "params": count_params(a), "tokenizer": {"kind": tokenizer.get("kind", "bpe"), "vocab": r["vocab"]}, "data": r["data"]})
            md.save_meta(m)
            self._progress(1.0, "Building the network…")
            with self.lock:
                self.md, self.tok = md, load_tokenizer(md.tokenizer_json)
                self.device = best_device()
                torch.manual_seed(int(time.time()))
                self.model = GPT(a).to(self.device)
                self.history = {"train": [], "val": []}
                self.save(extra_meta={"step": 0, "tokens_seen": 0})
            self.job["final"] = f"Ready: {r['data']['train_tokens']:,} training tokens, {r['vocab']:,} token vocabulary, {count_params(a):,} weights."
        self._start_job("prepare", work, model=path.name)
        return path.name

    def add_text(self, files: list[str], replace: bool, val_fraction: float = 0.05, gutenberg: bool = True):
        """Tokenizes more text with the model's own tokenizer, to keep training on it."""
        if not self.md:
            raise RuntimeError("Open a model first.")
        md = self.md
        md.sources_dir.mkdir(exist_ok=True)
        moved = []
        if replace:
            for f in md.sources_dir.iterdir():
                f.unlink()
        for f in files:
            dst = md.sources_dir / Path(f).name
            shutil.move(str(f), dst)
            moved.append(dst)
        all_files = sorted(md.sources_dir.iterdir())

        def work():
            r = prepare_data(md, all_files, kind="", vocab_size=0, val_fraction=float(val_fraction), reuse_tokenizer=True,
                             gutenberg=gutenberg, progress=self._progress, should_stop=self._stop.is_set)
            m = md.meta(); m["data"] = r["data"]; md.save_meta(m)
            self.job["final"] = f"Ready: {r['data']['train_tokens']:,} training tokens."
        self._start_job("prepare", work, model=md.path.name)

    # ---- training ----------------------------------------------------------
    def train(self, settings: dict):
        if not self.md or not self.model:
            raise RuntimeError("Open a model first.")
        if not (self.md.data_dir / "train.bin").exists():
            raise RuntimeError("This model has no training text yet. Add some text first.")
        s = TrainSettings.from_dict(settings)
        self._start_job("train", lambda: self._train(s), model=self.md.path.name, total=s.steps)

    def _train(self, s: TrainSettings):
        md = self.md
        meta = md.meta()
        dev = best_device() if s.device == "auto" else s.device
        if dev != self.device:
            with self.lock:
                self.model.to(dev); self.device = dev
        model, c = self.model, self.model.config
        dtype = np.dtype(meta.get("data", {}).get("dtype", "uint16"))
        train = np.memmap(md.data_dir / "train.bin", dtype=dtype, mode="r")
        val_path = md.data_dir / "val.bin"
        val = np.memmap(val_path, dtype=dtype, mode="r") if val_path.exists() and val_path.stat().st_size > 0 else None
        T = c.n_ctx
        if len(train) < 2:
            raise RuntimeError("There is not enough training text.")
        T_eff = min(T, len(train) - 1)
        if val is not None and len(val) < T_eff + 2:
            val = None
        if s.seed is not None:
            torch.manual_seed(s.seed); np.random.seed(s.seed)
        rng = np.random.default_rng(s.seed)

        devtype = dev.split(":")[0]
        prec = s.precision
        if prec == "auto":
            prec = "bf16" if devtype == "cuda" and torch.cuda.is_bf16_supported() else ("fp16" if devtype == "cuda" else "fp32")
        amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(prec)
        autocast = (lambda: torch.autocast(device_type=devtype, dtype=amp_dtype)) if amp_dtype else (lambda: _null())
        scaler = torch.amp.GradScaler(devtype, enabled=(prec == "fp16")) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") else None
        if devtype == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
        no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
        opt_kw = dict(lr=s.lr, betas=(0.9, s.beta2), eps=1e-8)
        if devtype == "cuda":
            opt_kw["fused"] = True
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": s.weight_decay}, {"params": no_decay, "weight_decay": 0.0}], **opt_kw)
        if md.optim_pt.exists():
            try:
                st = torch.load(md.optim_pt, map_location=dev, weights_only=False)
                opt.load_state_dict(st["optimizer"])
                # Use this run's settings, not the saved ones.
                for g, wd in zip(opt.param_groups, (s.weight_decay, 0.0)):
                    g.update(weight_decay=wd, betas=(0.9, s.beta2), eps=1e-8)
            except Exception:
                pass  # a new optimiser state is fine

        def batch(data, B):
            ix = rng.integers(0, len(data) - T_eff - 1, size=B)
            x = np.stack([data[i:i + T_eff].astype(np.int64) for i in ix])
            y = np.stack([data[i + 1:i + 1 + T_eff].astype(np.int64) for i in ix])
            x, y = torch.from_numpy(x), torch.from_numpy(y)
            if devtype == "cuda":
                return x.pin_memory().to(dev, non_blocking=True), y.pin_memory().to(dev, non_blocking=True)
            return x.to(dev), y.to(dev)

        @torch.no_grad()
        def evaluate(n_batches=None, label=None):
            if val is None:
                return None
            model.eval()
            n = n_batches or s.eval_batches
            tot = 0.0
            for k in range(n):
                if self._stop.is_set():
                    break
                if label:
                    self._progress(0.0, f"{label} (part {k + 1} of {n})…")
                x, y = batch(val, min(s.batch_size, 16))
                with autocast():
                    tot += F.cross_entropy(model(x).float().view(-1, c.vocab_size), y.view(-1)).item()
            model.train()
            return tot / max(1, k + 1) / math.log(2)   # bits per token

        start_step = int(meta.get("step", 0))
        tokens_seen = int(meta.get("tokens_seen", 0))
        end_step = start_step + s.steps
        best_val = meta.get("best_val")
        last_val = meta.get("last_val")

        def lr_at(i):   # i counts from 0 in this run
            if i < s.warmup:
                return s.lr * (i + 1) / (s.warmup + 1)
            frac = min(1.0, (i - s.warmup) / max(1, s.steps - s.warmup))
            return s.lr * (s.min_lr_ratio + (1 - s.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * frac)))

        model.train()
        t0 = time.time(); t_last = t0; tok_last = 0
        step = start_step
        ema = None
        self.job.update({"device": dev, "precision": prec, "start_step": start_step, "end_step": end_step})
        log(f"Training {md.path.name}: {s.steps} steps, batch {s.batch_size}x{s.grad_accum}, context {T_eff}, "
            f"{model.n_params():,} weights, device {dev}, {prec}, {torch.get_num_threads()} CPU threads")
        if step == 0 and not self.history["val"]:
            # A quick first measurement, so the chart has a starting point.
            v = evaluate(3, "Measuring the loss before training")
            if v is not None:
                self.history["val"].append([0, v]); last_val = v
        self._progress(0.0, f"Running training step {step + 1:,}… (the first step is the slowest)")
        t0 = t_last = time.time()
        stopped = False
        for i in range(s.steps):
            if self._stop.is_set():
                stopped = True
                break
            lr = lr_at(i)
            for g in opt.param_groups:
                g["lr"] = lr
            with self.lock:
                loss_acc = 0.0
                for _ in range(s.grad_accum):
                    x, y = batch(train, s.batch_size)
                    with autocast():
                        loss = F.cross_entropy(model(x).float().view(-1, c.vocab_size), y.view(-1)) / s.grad_accum
                    (scaler.scale(loss) if scaler and scaler.is_enabled() else loss).backward()
                    loss_acc += loss.item()
                if scaler and scaler.is_enabled():
                    scaler.unscale_(opt)
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), s.grad_clip if s.grad_clip > 0 else float("inf")))
                if scaler and scaler.is_enabled():
                    scaler.step(opt); scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
            step += 1
            ntok = s.batch_size * s.grad_accum * T_eff
            tokens_seen += ntok; tok_last += ntok
            bits = loss_acc / math.log(2)
            ema = bits if ema is None else 0.95 * ema + 0.05 * bits
            if not math.isfinite(bits):
                raise RuntimeError("The loss became NaN or infinite. Try a lower learning rate.")
            now = time.time()
            if i % max(1, s.steps // 2000) == 0 or i == s.steps - 1:
                self.history["train"].append([step, round(bits, 4)])
            if step % s.eval_every == 0 or i == s.steps - 1:
                v = evaluate()
                if v is not None:
                    last_val = v
                    self.history["val"].append([step, round(v, 4)])
                    if best_val is None or v < best_val:
                        best_val = v
            if now - t_last > 0.4 or i == s.steps - 1:
                rate = tok_last / max(1e-9, now - t_last)
                t_last, tok_last = now, 0
                done = i + 1
                eta = (now - t0) / done * (s.steps - done)
                self.job.update({"progress": done / s.steps, "status": f"Step {step:,} of {end_step:,}",
                                 "step": step, "loss": bits, "ema": ema, "val": last_val, "lr": lr, "gnorm": gnorm,
                                 "tok_per_s": rate, "eta_s": eta, "elapsed_s": now - t0, "tokens_seen": tokens_seen})
                self.events.emit({"type": "train", "job": self._job_public(),
                                  "train": self.history["train"][-50:], "val": self.history["val"][-10:]}, throttle="train")
            if i == 2:
                per = (time.time() - t0) / 3
                log(f"  {per:.2f} s per step")
                if per * s.steps > 4 * 3600:
                    self.job["warning"] = (f"Each step takes about {per:.1f} s here, so {s.steps:,} steps will take about {_dur(per * s.steps)}. "
                                           "For a faster run, use a smaller model, a smaller batch or a shorter context, or a GPU.")
            if step % s.save_every == 0:
                with self.lock:
                    self.save(opt, {"step": step, "tokens_seen": tokens_seen, "best_val": best_val, "last_val": last_val})
        with self.lock:
            self.save(opt, {"step": step, "tokens_seen": tokens_seen, "best_val": best_val, "last_val": last_val})
        took = time.time() - t0
        self.job["final"] = (f"Paused and saved at step {step:,}." if stopped else
                             f"Finished and saved: {step:,} steps in total ({_dur(took)} for this run).")

    # ---- generation --------------------------------------------------------
    def generate(self, prompt: str, *, max_tokens: int = 200, temperature: float = 0.8, top_k: int = 0,
                 top_p: float = 0.95, min_p: float = 0.0, repetition_penalty: float = 1.0, rep_window: int = 64,
                 stop_at_eot: bool = True, seed: int | None = None):
        """Yields dicts, one per new token."""
        if not self.model or not self.tok:
            raise RuntimeError("Open a model first.")
        self._gen_id += 1
        my = self._gen_id
        tok, model = self.tok, self.model
        eot = tok.token_to_id(EOT)
        ids = tok.encode(prompt or "", add_special_tokens=False).ids
        if not ids:
            ids = [eot]
        T = model.config.n_ctx
        gen = torch.Generator()
        gen.manual_seed(int(seed) if seed not in (None, "") else random.randrange(2**62))
        prev_text = tok.decode(ids, skip_special_tokens=True)
        start = len(ids)
        n = 0
        while (max_tokens <= 0 or n < max_tokens) and my == self._gen_id:
            with self.lock, torch.no_grad():
                was = model.training
                model.eval()
                x = torch.tensor([ids[-T:]], device=self.device)
                logits = model(x)[0, -1]
                if was:
                    model.train()
            nxt, probs = sample_next(logits, temperature, top_k, top_p, min_p, repetition_penalty, ids[-rep_window:] if rep_window > 0 else ids, gen)
            if stop_at_eot and nxt == eot:
                break
            ids.append(nxt)
            n += 1
            text = tok.decode(ids, skip_special_tokens=True)
            # Byte-level tokens can split a character: only send text once it is whole.
            if text.endswith("�") and n < max_tokens:
                continue
            delta = text[len(prev_text):] if text.startswith(prev_text) else text[len(tok.decode(ids[:start], skip_special_tokens=True)):]
            prev_text = text
            p = float(probs[nxt])
            top = torch.topk(probs, min(8, probs.numel()))
            yield {"t": delta, "p": p, "bits": -math.log2(max(p, 1e-30)),
                   "top": [[token_text(tok, int(i)), float(v)] for v, i in zip(top.values, top.indices)]}

    def stop_generation(self):
        self._gen_id += 1

    # ---- other ------------------------------------------------------------
    def rename(self, old: str, new: str) -> str:
        if self.busy():
            raise RuntimeError("Stop the current job first.")
        src = models_dir() / old
        dst = unique_dir(new)
        os.replace(src, dst)
        md = ModelDir(dst); m = md.meta(); m["name"] = dst.name; md.save_meta(m)
        if self.md and self.md.path == src:
            self.md = md
        return dst.name

    def delete(self, name: str):
        if self.md and self.md.path.name == name:
            if self.busy():
                raise RuntimeError("Stop the current job first.")
            self.close_model()
        shutil.rmtree(models_dir() / name)

    def duplicate(self, name: str, new: str | None = None) -> str:
        src = models_dir() / name
        dst = unique_dir(new or f"{name} copy")
        shutil.copytree(src, dst)
        md = ModelDir(dst); m = md.meta(); m["name"] = dst.name; md.save_meta(m)
        return dst.name

    def export_zip(self, name: str, include_data: bool = False) -> Path:
        src = models_dir() / name
        out = home_dir() / "exports"
        out.mkdir(exist_ok=True)
        import zipfile
        dst = out / f"{name}.zip"
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
            for f in src.rglob("*"):
                rel = f.relative_to(src)
                if f.is_dir() or (not include_data and rel.parts[0] in ("data", "sources")):
                    continue
                if rel.name == "training_state.pt" and not include_data:
                    continue
                z.write(f, Path(name) / rel)
        return dst

    def import_web_json(self, path: Path, name: str | None = None) -> str:
        """Imports a model file saved by the web page (train.html)."""
        return import_web_model(Path(path), name)

    def import_folder(self, folder: Path, name: str | None = None) -> str:
        """Imports a Hugging Face GPT-2 folder (config.json + model.safetensors + tokenizer.json) or a zip of one."""
        return import_hf_folder(Path(folder), name)


def log(msg: str):
    """Writes a line to the app's log (logs/app.log when the app has no console)."""
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


class _null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _dur(s):
    s = int(s)
    return f"{s // 3600}h {s % 3600 // 60}m" if s >= 3600 else (f"{s // 60}m {s % 60}s" if s >= 60 else f"{s}s")


# ---------------------------------------------------------------------------
# Events for the page (Server-Sent Events)
# ---------------------------------------------------------------------------
class EventHub:
    def __init__(self):
        self.cv = threading.Condition()
        self.seq = 0
        self.buf: list[tuple[int, dict]] = []
        self._last: dict[str, float] = {}
        self.listeners = 0
        self.last_seen = time.time()

    def emit(self, ev: dict, throttle: str | None = None):
        if throttle:
            now = time.time()
            if now - self._last.get(throttle, 0) < 0.25:
                return
            self._last[throttle] = now
        with self.cv:
            self.seq += 1
            self.buf.append((self.seq, ev))
            del self.buf[:-200]
            self.cv.notify_all()

    def wait(self, after: int, timeout: float = 15.0):
        with self.cv:
            if self.seq <= after:
                self.cv.wait(timeout)
            return [(s, e) for s, e in self.buf if s > after], self.seq


# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
WEB_PRE_RE = r" ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"


def web_tokenizer(kind: str, vocab: list[str], merges: list[list[int]]):
    """Rebuilds the web page's tokenizer as a Hugging Face tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, Regex, AddedToken
    v = {}
    for i, s in enumerate(vocab):
        v.setdefault(s, i)
    if len(v) != len(vocab):
        raise ValueError("This model's vocabulary has repeated tokens, so it cannot be imported.")
    mg = [(vocab[a], vocab[b]) for a, b in merges]
    tok = Tokenizer(models.BPE(vocab=v, merges=mg, unk_token=vocab[0]))
    if kind == "char":
        tok.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    else:
        tok.pre_tokenizer = pre_tokenizers.Split(Regex(WEB_PRE_RE), behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens([AddedToken(EOT, special=True)])
    return tok


def import_web_model(path: Path, name: str | None) -> str:
    import base64
    meta = json.loads(path.read_text("utf-8"))
    if meta.get("format") != "anything-to-llm/gpt/1":
        raise ValueError("This is not a model file from the Anything to LLM web page.")
    cfg = meta["cfg"]
    params = np.frombuffer(base64.b64decode(meta["params"]), dtype=np.float32)
    V, T, L, C, NH = cfg["V"], cfg["T"], cfg["L"], cfg["C"], cfg["NH"]
    sizes = [("wte", V * C), ("wpe", T * C), ("ln1w", L * C), ("ln1b", L * C), ("qkvw", L * 3 * C * C), ("qkvb", L * 3 * C),
             ("attprojw", L * C * C), ("attprojb", L * C), ("ln2w", L * C), ("ln2b", L * C), ("fcw", L * 4 * C * C), ("fcb", L * 4 * C),
             ("fcprojw", L * C * 4 * C), ("fcprojb", L * C), ("lnfw", C), ("lnfb", C)]
    if sum(n for _, n in sizes) != len(params):
        raise ValueError("The model file is damaged (wrong number of weights).")
    P, off = {}, 0
    for k, n in sizes:
        P[k] = torch.from_numpy(params[off:off + n].copy()); off += n
    t = meta["tokenizer"]
    tok = web_tokenizer(t["kind"], t["vocab"], t["merges"])
    # The web tokenizer has no end-of-text token: it is added at the end, with an embedding of zeros.
    V2 = tok.get_vocab_size()
    c = GPTConfig(vocab_size=V2, n_ctx=T, n_layer=L, n_head=NH, n_embd=C)
    model = GPT(c)
    sd = {"wte.weight": torch.cat([P["wte"].view(V, C), torch.zeros(V2 - V, C)]), "wpe.weight": P["wpe"].view(T, C),
          "ln_f.weight": P["lnfw"], "ln_f.bias": P["lnfb"]}
    for i in range(L):
        p = f"h.{i}."
        sd[p + "ln_1.weight"] = P["ln1w"].view(L, C)[i]; sd[p + "ln_1.bias"] = P["ln1b"].view(L, C)[i]
        sd[p + "c_attn.weight"] = P["qkvw"].view(L, 3 * C, C)[i]; sd[p + "c_attn.bias"] = P["qkvb"].view(L, 3 * C)[i]
        sd[p + "attn_proj.weight"] = P["attprojw"].view(L, C, C)[i]; sd[p + "attn_proj.bias"] = P["attprojb"].view(L, C)[i]
        sd[p + "ln_2.weight"] = P["ln2w"].view(L, C)[i]; sd[p + "ln_2.bias"] = P["ln2b"].view(L, C)[i]
        sd[p + "c_fc.weight"] = P["fcw"].view(L, 4 * C, C)[i]; sd[p + "c_fc.bias"] = P["fcb"].view(L, 4 * C)[i]
        sd[p + "mlp_proj.weight"] = P["fcprojw"].view(L, C, 4 * C)[i]; sd[p + "mlp_proj.bias"] = P["fcprojb"].view(L, C)[i]
    with torch.no_grad():
        sd["wte.weight"][V:] = -0.5   # makes the new end-of-text token unlikely
    model.load_state_dict({k: v.contiguous() for k, v in sd.items()})
    dst = unique_dir(name or path.stem)
    dst.mkdir(parents=True)
    md = ModelDir(dst)
    tok.save(str(md.tokenizer_json))
    md.save_meta({"name": dst.name, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "arch": asdict(c), "params": count_params(c),
                  "step": int(meta.get("step", 0)), "tokens_seen": 0, "tokenizer": {"kind": "web-" + t["kind"], "vocab": V2},
                  "origin": "web page"})
    _write_folder(md, model, tok)
    return dst.name


def import_hf_folder(src: Path, name: str | None) -> str:
    import zipfile, tempfile
    tmp = None
    if src.is_file() and src.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp())
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        cands = [p.parent for p in tmp.rglob("config.json")]
        if not cands:
            raise ValueError("No config.json in the zip file.")
        src = cands[0]
    try:
        cfg = json.loads((src / "config.json").read_text("utf-8"))
        if cfg.get("model_type") != "gpt2":
            raise ValueError("Only GPT-2 style models can be imported.")
        c = GPTConfig(vocab_size=cfg["vocab_size"], n_ctx=cfg.get("n_positions", cfg.get("n_ctx", 1024)),
                      n_layer=cfg["n_layer"], n_head=cfg["n_head"], n_embd=cfg["n_embd"])
        model = GPT(c)
        from safetensors.torch import load_file
        if (src / "model.safetensors").exists():
            from_hf_state(model, load_file(str(src / "model.safetensors")))
        else:
            from_hf_state(model, torch.load(src / "pytorch_model.bin", map_location="cpu", weights_only=True))
        dst = unique_dir(name or src.name)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.bin", "*.safetensors"))
        md = ModelDir(dst)
        old = ModelDir(src).meta()
        tok = load_tokenizer(md.tokenizer_json)
        meta = {**old, "name": dst.name, "arch": asdict(c), "params": count_params(c), "origin": old.get("origin", "imported")}
        meta.setdefault("created", time.strftime("%Y-%m-%d %H:%M:%S"))
        meta.setdefault("step", 0)
        meta.setdefault("tokenizer", {"kind": "bpe", "vocab": tok.get_vocab_size()})
        md.save_meta(meta)
        _write_folder(md, model, tok)
        return dst.name
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def _write_folder(md: ModelDir, model: GPT, tok):
    e = Engine.__new__(Engine)
    e.md, e.model, e.tok, e.history = md, model, tok, {"train": [], "val": []}
    Engine.save(e)


MODEL_README = """# {name}

This folder is a small GPT-2 style language model, trained with *Anything to LLM*.

| File | What it is |
|---|---|
| `model.safetensors` | the weights |
| `config.json` | the network's size (a Hugging Face GPT-2 config) |
| `tokenizer.json` | the tokenizer |
| `anything_llm.json` | training details for the Anything to LLM app |
| `training_state.pt` | the optimiser state, to continue training later |
| `data/`, `sources/` | your text and its tokens |

## Use it in Python

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("path/to/{name}")
model = AutoModelForCausalLM.from_pretrained("path/to/{name}")
ids = tok("Once upon a time", return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=100, do_sample=True, temperature=0.8, top_p=0.95)
print(tok.decode(out[0]))
```

## Use it in llama.cpp, LM Studio or Ollama

In the app, use **Export → GGUF**. Or convert it yourself with llama.cpp's `convert_hf_to_gguf.py`.
"""


# ---------------------------------------------------------------------------
# GGUF export, for llama.cpp, LM Studio, Ollama, GPT4All and Jan
# ---------------------------------------------------------------------------
def export_gguf(name: str, out_type: str = "f32") -> Path:
    import gguf
    from safetensors.torch import load_file
    md = ModelDir(models_dir() / name)
    c = md.gpt_config()
    tj = json.loads(md.tokenizer_json.read_text("utf-8"))
    if not isinstance(tj.get("pre_tokenizer"), dict) or tj["pre_tokenizer"].get("type") != "ByteLevel":
        raise ValueError("GGUF export needs a byte-level tokenizer. Models imported from the web page cannot be exported to GGUF.")
    model = GPT(c)
    from_hf_state(model, load_file(str(md.weights)))
    vocab = tj["model"]["vocab"]
    added = {t["content"]: t["id"] for t in tj.get("added_tokens", [])}
    size = max(list(vocab.values()) + list(added.values())) + 1
    tokens = [""] * size
    types = [gguf.TokenType.NORMAL] * size
    for t, i in vocab.items():
        tokens[i] = t
    for t, i in added.items():
        tokens[i] = t; types[i] = gguf.TokenType.CONTROL
    merges = [m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]]
    eot = added.get(EOT, 0)
    out_dir = home_dir() / "exports"; out_dir.mkdir(exist_ok=True)
    dst = out_dir / f"{name}-{out_type}.gguf"
    w = gguf.GGUFWriter(str(dst), "gpt2")
    w.add_name(name)
    w.add_context_length(c.n_ctx); w.add_embedding_length(c.n_embd); w.add_feed_forward_length(4 * c.n_embd)
    w.add_block_count(c.n_layer); w.add_head_count(c.n_head); w.add_layer_norm_eps(1e-5)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if out_type == "f16" else gguf.LlamaFileType.ALL_F32)
    w.add_tokenizer_model("gpt2")
    if hasattr(w, "add_tokenizer_pre"):
        w.add_tokenizer_pre("gpt-2")
    w.add_token_list(tokens); w.add_token_types(types); w.add_token_merges(merges)
    w.add_bos_token_id(eot); w.add_eos_token_id(eot)
    if hasattr(w, "add_add_bos_token"):
        w.add_add_bos_token(False)
    sd = {k: v.float().numpy() for k, v in model.state_dict().items()}

    def put(n, a):
        a = np.ascontiguousarray(a)
        if out_type == "f16" and a.ndim == 2:
            a = a.astype(np.float16)
        w.add_tensor(n, a)
    put("token_embd.weight", sd["wte.weight"])
    put("position_embd.weight", sd["wpe.weight"])
    for i in range(c.n_layer):
        p, q = f"h.{i}.", f"blk.{i}."
        put(q + "attn_norm.weight", sd[p + "ln_1.weight"]); put(q + "attn_norm.bias", sd[p + "ln_1.bias"])
        put(q + "attn_qkv.weight", sd[p + "c_attn.weight"]); put(q + "attn_qkv.bias", sd[p + "c_attn.bias"])
        put(q + "attn_output.weight", sd[p + "attn_proj.weight"]); put(q + "attn_output.bias", sd[p + "attn_proj.bias"])
        put(q + "ffn_norm.weight", sd[p + "ln_2.weight"]); put(q + "ffn_norm.bias", sd[p + "ln_2.bias"])
        put(q + "ffn_up.weight", sd[p + "c_fc.weight"]); put(q + "ffn_up.bias", sd[p + "c_fc.bias"])
        put(q + "ffn_down.weight", sd[p + "mlp_proj.weight"]); put(q + "ffn_down.bias", sd[p + "mlp_proj.bias"])
    put("output_norm.weight", sd["ln_f.weight"]); put("output_norm.bias", sd["ln_f.bias"])
    put("output.weight", sd["wte.weight"])
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return dst
