# Anything to LLM: desktop app

Train your own GPT-style language model on your own computer. It is the offline version of the website's
**Train a neural LLM** page, with no size limits, and it is much faster because it uses PyTorch (and your
graphics card, if you have one).

## Install

Go to the [Releases page](https://github.com/Hardy02/Anything-to-llm/releases/latest) and download the file for your computer:

| Computer | File | What to do |
|---|---|---|
| Windows 10 or 11 (64-bit) | `AnythingToLLM-Setup-Windows-x64.exe` | Run it and click **Next** until it finishes. If Windows SmartScreen says "Windows protected your PC", click **More info**, then **Run anyway** (the app is not signed). |
| Mac with Apple silicon (M1 or newer) | `AnythingToLLM-macOS-AppleSilicon.dmg` | Open it, drag the app into **Applications**, then read *READ ME FIRST* (the first time, right-click the app and pick **Open**). |
| Linux (64-bit) | `AnythingToLLM-Linux-x64.tar.gz` | Unpack it and run `./install.sh`. |

The installer contains everything it needs (its own Python and PyTorch). No administrator password is needed.
After you install it, the app does not need the internet.

The app opens in your web browser, but it runs only on your computer: nothing is uploaded.
Click **Quit** at the top right to close it. (It also closes by itself a few minutes after you close its tab, unless it is training.)

## What you can do

1. **New model.** Add text files, a whole folder of them, or pasted text, of any size. Pick a tokenizer
   (byte-level BPE like GPT-2, with any vocabulary size, or single bytes) and the network size: any number of
   layers, width, heads and context length. Presets go from *Tiny* to *GPT-2 medium size* (350 million weights).
2. **Train.** Set the steps, batch size, gradient accumulation, learning rate and schedule, weight decay,
   gradient clipping, device and precision (fp32, bf16, fp16). A live chart shows the training and validation
   loss. Training saves the model every few hundred steps and when you press **Pause**, and you can continue
   later, also after you close the app. You can add more text to a model and keep training it.
3. **Generate.** Temperature, **top-p**, top-k, min-p, repetition penalty, any length, and a seed. Click a piece
   of the output to see what else the model considered.
4. **Keep your weights.** Every model is a folder in `Anything to LLM/models` in your user folder, in the
   standard Hugging Face GPT-2 format (`model.safetensors`, `config.json`, `tokenizer.json`). **Export** makes:
   - a `.zip` of the model, to back it up, share it, or import it on another computer;
   - a **GGUF** file, to use the model in LM Studio, Ollama, llama.cpp, GPT4All or Jan.
5. **Import** a model file downloaded from the website's *Train a neural LLM* page, and keep training it here.

## Speed

| Hardware | What happens |
|---|---|
| NVIDIA graphics card | Open **Settings & GPU** and click **Install NVIDIA GPU support** (a one-time 2.5 GB download). Training is then often 10 to 100 times faster than on the CPU, and uses bf16 automatically on new cards. |
| Mac with Apple silicon | Uses the Mac's GPU (Metal) automatically. |
| Any other computer | Uses every CPU core. Small and medium models train well. |

If the graphics card runs out of memory, lower the batch size and raise *gradient accumulation*: the result is the same.

## Use a model in other programs

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
path = "C:/Users/you/Anything to LLM/models/My model"      # your model's folder
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path)
ids = tok("Once upon a time", return_tensors="pt").input_ids
print(tok.decode(model.generate(ids, max_new_tokens=100, do_sample=True, top_p=0.95)[0]))
```

For LM Studio or Ollama, use **Export → GGUF** and load the `.gguf` file. In Ollama, make a file called `Modelfile`
with the line `FROM ./My model-f16.gguf`, then run `ollama create mymodel -f Modelfile`.

## For developers

```bash
cd desktop
pip install -e .                 # PyTorch, tokenizers, safetensors, gguf
python -m anything_llm           # starts the app and opens a browser tab
python -m anything_llm.selftest  # a 10-second check that everything works
```

| File | What it does |
|---|---|
| `anything_llm/engine.py` | the model (GPT-2 in PyTorch), tokenizers, data preparation, training, sampling, saving, import and GGUF export |
| `anything_llm/server.py` | a small local web server (127.0.0.1 only) with a JSON API and live updates (Server-Sent Events) |
| `anything_llm/static/` | the app's page |
| `anything_llm/gpu_setup.py` | installs the CUDA build of PyTorch |
| `build/build.py` | builds the installer for the computer it runs on: it downloads a standalone Python, installs PyTorch and the app into it, runs the self-test, and packages it (Inno Setup on Windows, a `.dmg` on macOS, a `.tar.gz` on Linux) |

The GitHub Actions workflow `.github/workflows/desktop.yml` builds all three installers on every change to
`desktop/`. On the default branch, it also publishes them as a release named `desktop-v<version>`.
To make a new release, raise `__version__` in `anything_llm/__init__.py`.
