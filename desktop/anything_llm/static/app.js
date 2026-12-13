// Anything to LLM (desktop): the page. It talks to the local Python server.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const S = { info: null, models: [], state: null, job: null, hist: { train: [], val: [] }, newFiles: [], view: "models", gen: null };

  // ---------------------------------------------------------------- helpers
  async function api(path, body) {
    const r = await fetch("/api/" + path, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? {} : { "Content-Type": "application/json", "X-App": "1" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const j = await r.json().catch(() => ({ error: "Bad reply from the app." }));
    if (!r.ok || j.error) throw new Error(j.error || r.statusText);
    return j;
  }
  async function upload(file, name) {
    const r = await fetch("/api/upload?name=" + encodeURIComponent(name || file.name || "text.txt"), {
      method: "POST", headers: { "X-App": "1", "Content-Type": "application/octet-stream" }, body: file,
    });
    const j = await r.json();
    if (!r.ok || j.error) throw new Error(j.error || "Upload failed");
    return j.path;
  }
  const esc = (s) => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const fmtN = (n) => n == null ? "–" : Math.round(n).toLocaleString();
  const fmtB = (b) => b == null ? "–" : b < 1024 ? b + " B" : b < 1 << 20 ? (b / 1024).toFixed(1) + " KB" : b < 1 << 30 ? (b / 2 ** 20).toFixed(1) + " MB" : (b / 2 ** 30).toFixed(2) + " GB";
  const fmtBig = (n) => n == null ? "–" : n >= 1e9 ? (n / 1e9).toFixed(2) + " B" : n >= 1e6 ? (n / 1e6).toFixed(1) + " M" : n >= 1e3 ? (n / 1e3).toFixed(1) + " K" : String(n);
  const fmtT = (s) => { if (s == null || !isFinite(s)) return "–"; s = Math.round(s); return s >= 3600 ? `${Math.floor(s / 3600)}h ${Math.floor(s % 3600 / 60)}m` : s >= 60 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${s}s`; };
  const fmt = (x, d = 3) => x == null ? "–" : (+x).toFixed(d);
  const int = (el, min, d) => { const n = Math.floor(+el.value); return Number.isFinite(n) && n >= min ? n : d; };
  const num = (el, min, d) => { const n = +el.value; return el.value !== "" && Number.isFinite(n) && n >= min ? n : d; };
  let toastT;
  function toast(msg, ms = 3500) { const t = $("toast"); t.textContent = msg; t.classList.remove("hidden"); clearTimeout(toastT); toastT = setTimeout(() => t.classList.add("hidden"), ms); }
  function fail(e) { console.error(e); toast("⚠ " + (e.message || e), 7000); }

  // ---------------------------------------------------------------- views
  function go(view) {
    S.view = view;
    document.querySelectorAll(".nav").forEach(b => b.classList.toggle("active", b.dataset.view === view));
    document.querySelectorAll(".view").forEach(v => v.classList.toggle("hidden", v.id !== "view-" + view));
    if (view === "train") drawChart();
    if (view === "models") refreshModels();
  }
  document.querySelectorAll(".nav").forEach(b => b.addEventListener("click", () => go(b.dataset.view)));
  document.querySelectorAll("[data-go]").forEach(b => b.addEventListener("click", () => go(b.dataset.go)));

  // ---------------------------------------------------------------- state
  async function refreshInfo() {
    const j = await api("info");
    S.info = j; S.models = j.models; setState(j.state);
    $("version").textContent = "v" + j.version;
    renderSystem(); renderModels(); fillDevices();
  }
  async function refreshModels() {
    try { S.models = (await api("models")).models; renderModels(); } catch (e) { fail(e); }
  }
  function setState(st) {
    S.state = st;
    S.job = st.job;
    if (st.history) S.hist = { train: st.history.train.slice(), val: st.history.val.slice() };
    const m = st.model;
    $("current-pill").textContent = m ? "Open: " + m.name : "No model open";
    $("device-pill").textContent = m ? m.device : (S.info ? S.info.system.devices[0].name : "");
    $("train-model-name").textContent = m ? "· " + m.name : "";
    $("gen-model-name").textContent = m ? "· " + m.name : "";
    $("train-empty").classList.toggle("hidden", !!m); $("train-body").classList.toggle("hidden", !m);
    $("gen-empty").classList.toggle("hidden", !!m); $("gen-body").classList.toggle("hidden", !m);
    renderJob(); renderTiles(); drawChart();
  }

  // Live updates from the app (Server-Sent Events).
  function connect() {
    const es = new EventSource("/api/events");
    es.onmessage = (e) => {
      const ev = JSON.parse(e.data);
      if (ev.type === "job") { S.job = ev.job; renderJob(); }
      else if (ev.type === "train") {
        S.job = ev.job;
        merge(S.hist.train, ev.train); merge(S.hist.val, ev.val);
        renderJob(); renderTiles(); drawSoon();
      } else if (ev.type === "state") {
        const wasPrepare = S.job && S.job.kind === "prepare";
        setState(ev.state);
        refreshModels();
        if (wasPrepare && !ev.state.job.error && ev.state.model && S.view === "new") { go("train"); toast(ev.state.job.status, 6000); }
      }
    };
    es.onerror = () => { $("device-pill").textContent = "Reconnecting…"; };
    es.onopen = () => refreshInfo().catch(fail);
  }
  function merge(arr, pts) {
    const last = arr.length ? arr[arr.length - 1][0] : -1;
    for (const p of pts || []) if (p[0] > last) arr.push(p);
  }

  // Re-draw every second while a job runs, so the "running for" time keeps moving.
  setInterval(() => { if (S.job && S.job.running) renderJob(); }, 1000);
  function renderJob() {
    const j = S.job, running = !!(j && j.running);
    if (running && !S.jobStart) S.jobStart = Date.now();
    if (!running) S.jobStart = null;
    $("side-job").classList.toggle("hidden", !running);
    if (running) {
      $("side-job-label").textContent = (j.kind === "train" ? "Training: " : "Preparing: ") + j.status;
      $("side-job-fill").style.width = (100 * (j.progress || 0)).toFixed(1) + "%";
    }
    for (const id of ["create-job", "more-job"]) {
      const box = $(id);
      if (j && j.kind === "prepare") {
        box.classList.remove("hidden");
        box.innerHTML = `<div>${esc(j.status)}</div>${j.error ? `<div class="err">${esc(j.error)}</div>` : ""}` +
          (running ? `<div class="bar"><div class="fill" style="width:${(100 * (j.progress || 0)).toFixed(1)}%"></div></div><button class="btn small ghost" style="margin-top:8px" data-stop>Stop</button>` : "");
        const b = box.querySelector("[data-stop]"); if (b) b.onclick = () => api("stop", {});
      }
    }
    const training = running && j.kind === "train";
    $("train-btn").classList.toggle("hidden", training);
    $("stop-btn").classList.toggle("hidden", !training);
    $("train-btn").disabled = running;
    $("create-btn").disabled = running;
    $("train-bar").classList.toggle("hidden", !training);
    if (training) $("train-fill").style.width = (100 * (j.progress || 0)).toFixed(2) + "%";
    if (j && j.kind === "train") {
      if (j.error) {
        $("train-note").innerHTML = `<span class="warn">Training stopped with an error: ${esc(j.error)}</span> <button class="btn small" data-logs>Open the logs folder</button>`;
      } else {
        const secs = training && S.jobStart ? Math.round((Date.now() - S.jobStart) / 1000) : null;
        $("train-note").innerHTML = esc(j.status) + (training && j.eta_s != null ? ` · about ${fmtT(j.eta_s)} left` : "") +
          (secs != null ? ` <span class="muted">(running for ${fmtT(secs)})</span>` : "") +
          (j.warning ? `<div class="warn small">${esc(j.warning)}</div>` : "");
      }
      const lb = $("train-note").querySelector("[data-logs]"); if (lb) lb.onclick = () => api("open_folder", { logs: true }).catch(fail);
    }
    const m = S.state && S.state.model;
    $("train-btn").textContent = m && m.step > 0 ? "Train more" : "Start training";
  }

  // ---------------------------------------------------------------- models list
  function renderModels() {
    const open = S.state && S.state.model ? S.state.model.name : null;
    const el = $("model-list");
    if (!S.models.length) { el.innerHTML = `<div class="empty">No models yet. Make one with <b>New model</b>.</div>`; return; }
    el.innerHTML = S.models.map(m => {
      const a = m.arch || {};
      return `<div class="model ${m.name === open ? "open" : ""}" data-name="${esc(m.name)}">
        <h3>${esc(m.name)} ${m.name === open ? '<span class="pill">open</span>' : ""}</h3>
        <div class="facts">
          <div>Weights <b>${fmtBig(m.params)}</b></div><div>Steps <b>${fmtN(m.step)}</b></div>
          <div>Layers × width <b>${a.n_layer} × ${a.n_embd}</b></div><div>Context <b>${fmtN(a.n_ctx)}</b></div>
          <div>Vocabulary <b>${fmtN(a.vocab_size)}</b></div><div>Val. loss <b>${m.last_val != null ? fmt(m.last_val) + " bits" : "–"}</b></div>
          <div>Text <b>${m.data ? fmtBig(m.data.train_tokens) + " tokens" : "–"}</b></div><div>On disk <b>${fmtB(m.disk_bytes)}</b></div>
        </div>
        <div class="row">
          <button class="btn small primary" data-a="open">${m.name === open ? "Train" : "Open"}</button>
          <button class="btn small" data-a="gen">Generate</button>
          <select class="btn small" data-a="export" style="width:auto">
            <option value="">Export…</option>
            <option value="zip">Model (.zip, Hugging Face format)</option>
            <option value="zip_all">Model + text and optimiser (.zip)</option>
            <option value="gguf_f16">GGUF f16 (LM Studio, Ollama, llama.cpp)</option>
            <option value="gguf_f32">GGUF f32</option>
          </select>
          <button class="btn small" data-a="folder">Folder</button>
          <button class="btn small" data-a="rename">Rename</button>
          <button class="btn small" data-a="dup">Copy</button>
          <button class="btn small danger" data-a="del">Delete</button>
        </div></div>`;
    }).join("");
  }
  $("model-list").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-a]"); if (!b || b.tagName === "SELECT") return;
    const name = b.closest(".model").dataset.name, a = b.dataset.a;
    try {
      if (a === "open" || a === "gen") {
        const open = S.state && S.state.model && S.state.model.name === name;
        if (!open) { b.disabled = true; setState(await api("open", { name })); }
        go(a === "gen" ? "generate" : "train");
      } else if (a === "folder") await api("open_folder", { name });
      else if (a === "rename") { const n = prompt("New name:", name); if (n && n !== name) { await api("rename", { name, new: n }); await refreshInfo(); } }
      else if (a === "dup") { await api("duplicate", { name }); await refreshModels(); toast("Copied."); }
      else if (a === "del") { if (confirm(`Delete "${name}" and all its files? This cannot be undone.`)) { await api("delete", { name }); await refreshInfo(); } }
    } catch (err) { fail(err); refreshModels(); }
  });
  $("model-list").addEventListener("change", async (e) => {
    const s = e.target.closest("select[data-a=export]"); if (!s || !s.value) return;
    const name = s.closest(".model").dataset.name, kind = s.value;
    s.value = ""; s.disabled = true;
    toast("Exporting…", 60000);
    try {
      const r = await api("export", { name, kind });
      toast(`Saved ${fmtB(r.bytes)} in ${r.path}`, 9000);
      const a = document.createElement("a"); a.href = "/api/download?path=" + encodeURIComponent(r.path); a.download = "";
      document.body.appendChild(a); a.click(); a.remove();
    } catch (err) { fail(err); }
    s.disabled = false;
  });
  $("open-home").addEventListener("click", () => api("open_folder", {}).catch(fail));
  $("import-file").addEventListener("change", async (e) => {
    const f = e.target.files[0]; e.target.value = ""; if (!f) return;
    toast("Importing…", 60000);
    try { const path = await upload(f); const r = await api("import", { path }); await refreshInfo(); toast(`Imported "${r.name}".`); }
    catch (err) { fail(err); }
  });

  // ---------------------------------------------------------------- new model
  const PRESETS = [
    { n: "Tiny", d: "seconds per step on any computer", L: 2, C: 128, H: 4, T: 128 },
    { n: "Small", d: "good for one book", L: 6, C: 384, H: 6, T: 256 },
    { n: "Medium", d: "a GPU helps", L: 8, C: 512, H: 8, T: 512 },
    { n: "GPT-2 size", d: "124 M weights, needs a GPU", L: 12, C: 768, H: 12, T: 1024 },
    { n: "GPT-2 medium size", d: "350 M weights", L: 24, C: 1024, H: 16, T: 1024 },
  ];
  PRESETS.forEach((p, i) => {
    const b = document.createElement("button");
    b.className = "preset" + (i === 1 ? " active" : "");
    b.innerHTML = `<strong>${p.n}</strong><span>${p.L} layers · width ${p.C} · ${p.d}</span>`;
    b.onclick = () => {
      document.querySelectorAll(".preset").forEach(x => x.classList.toggle("active", x === b));
      $("a-layer").value = p.L; $("a-embd").value = p.C; $("a-head").value = p.H; $("a-ctx").value = p.T; archSum();
    };
    $("presets").appendChild(b);
  });
  function arch() {
    return { n_layer: int($("a-layer"), 1, 6), n_embd: int($("a-embd"), 1, 384), n_head: int($("a-head"), 1, 6), n_ctx: int($("a-ctx"), 1, 256), dropout: num($("a-drop"), 0, 0) };
  }
  function archSum() {
    const a = arch(), V = $("tok-kind").value === "bytes" ? 257 : int($("tok-vocab"), 258, 8192);
    const C = a.n_embd, n = V * C + a.n_ctx * C + a.n_layer * (12 * C * C + 13 * C) + 2 * C;
    const bad = C % a.n_head !== 0;
    $("arch-sum").innerHTML = bad ? `<span class="warn">The width (${C}) must divide evenly by the number of heads (${a.n_head}).</span>` :
      `<b>${n.toLocaleString()}</b> weights (${fmtB(n * 4)} on disk). Training needs about <b>${fmtB(n * 16)}</b> of memory for the weights and optimiser, plus memory for the batch.`;
    $("create-btn").disabled = bad || !!(S.job && S.job.running);
  }
  ["a-layer", "a-embd", "a-head", "a-ctx", "a-drop", "tok-vocab", "tok-kind"].forEach(id => $(id).addEventListener("input", () => {
    if (id.startsWith("a-")) document.querySelectorAll(".preset").forEach(x => x.classList.remove("active"));
    $("tok-vocab-field").classList.toggle("hidden", $("tok-kind").value === "bytes");
    archSum();
  }));
  archSum();

  function addNewFiles(list) {
    for (const f of list) if (f.size > 0 && !/^\./.test(f.name)) S.newFiles.push(f);
    renderNewFiles();
  }
  function renderNewFiles() {
    const total = S.newFiles.reduce((a, f) => a + f.size, 0);
    $("new-total").textContent = S.newFiles.length ? `${S.newFiles.length} files · ${fmtB(total)}` : "";
    $("new-file-list").innerHTML = S.newFiles.map((f, i) => `<li><span>${esc(f.webkitRelativePath || f.name)} <span class="muted">${fmtB(f.size)}</span></span><button data-i="${i}" title="Remove">✕</button></li>`).join("");
    if (S.newFiles.length && $("new-name").value === "My model") $("new-name").value = S.newFiles[0].name.replace(/\.[^.]+$/, "");
  }
  $("new-file-list").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { S.newFiles.splice(+b.dataset.i, 1); renderNewFiles(); } });
  $("new-files").addEventListener("change", e => { addNewFiles(e.target.files); e.target.value = ""; });
  $("new-folder").addEventListener("change", e => { addNewFiles([...e.target.files].filter(f => /\.(txt|md|csv|srt|py|js|html?|xml|tex|rst|log|json)$/i.test(f.name) || !/\./.test(f.name))); e.target.value = ""; });
  const drop = $("new-drop");
  ["dragenter", "dragover"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => addNewFiles(e.dataTransfer.files));

  async function uploadAll(files, extraText, box) {
    const paths = [];
    for (let i = 0; i < files.length; i++) {
      box.classList.remove("hidden");
      box.textContent = `Copying file ${i + 1} of ${files.length}: ${files[i].name}…`;
      paths.push(await upload(files[i], (files[i].webkitRelativePath || files[i].name).replace(/[\\/]/g, "_")));
    }
    if (extraText && extraText.trim()) paths.push(await upload(new Blob([extraText], { type: "text/plain" }), "pasted text.txt"));
    return paths;
  }

  $("create-btn").addEventListener("click", async () => {
    const paste = $("new-paste").value;
    if (!S.newFiles.length && !paste.trim()) return toast("Add some text first.");
    const btn = $("create-btn"); btn.disabled = true;
    try {
      const files = await uploadAll(S.newFiles, paste, $("create-job"));
      await api("create", {
        name: $("new-name").value || "My model", files, arch: arch(),
        tokenizer: { kind: $("tok-kind").value, vocab_size: int($("tok-vocab"), 258, 8192) },
        val_fraction: num($("val-frac"), 0, 0.05), gutenberg: $("new-gutenberg").checked,
      });
      S.newFiles = []; renderNewFiles(); $("new-paste").value = "";
    } catch (e) { fail(e); $("create-job").textContent = "⚠ " + e.message; }
    btn.disabled = false;
  });

  // ---------------------------------------------------------------- training
  function fillDevices() {
    const sel = $("t-device"), cur = sel.value;
    sel.innerHTML = `<option value="auto">Automatic (fastest)</option>` + S.info.system.devices.map(d => `<option value="${d.id}">${esc(d.name)}</option>`).join("");
    if (cur) sel.value = cur;
  }
  function trainSettings() {
    return {
      steps: int($("t-steps"), 1, 2000), batch_size: int($("t-batch"), 1, 32), grad_accum: int($("t-accum"), 1, 1),
      lr: num($("t-lr"), 0, 1e-3), min_lr_ratio: num($("t-minlr"), 0, 0.1), warmup: int($("t-warmup"), 0, 100),
      weight_decay: num($("t-wd"), 0, 0.1), grad_clip: num($("t-clip"), 0, 1), eval_every: int($("t-eval"), 1, 100),
      save_every: int($("t-save"), 1, 500), device: $("t-device").value, precision: $("t-prec").value,
    };
  }
  $("train-btn").addEventListener("click", async () => {
    S.jobStart = Date.now();
    $("train-note").textContent = "Starting…";
    try { await api("train", { settings: trainSettings() }); } catch (e) { fail(e); $("train-note").innerHTML = `<span class="warn">${esc(e.message)}</span>`; }
  });
  $("stop-btn").addEventListener("click", () => { api("stop", {}).catch(fail); $("train-note").textContent = "Saving…"; });
  $("more-files").addEventListener("change", async (e) => {
    const files = [...e.target.files]; e.target.value = ""; if (!files.length) return;
    try { const paths = await uploadAll(files, "", $("more-job")); await api("add_text", { files: paths, replace: $("more-replace").checked }); }
    catch (err) { fail(err); }
  });

  function tile(v, label) { return `<div class="tile"><b>${v}</b><span>${label}</span></div>`; }
  function renderTiles() {
    const m = S.state && S.state.model, j = S.job && S.job.kind === "train" ? S.job : null;
    if (!m) { $("tiles").innerHTML = ""; return; }
    const lastT = S.hist.train.length ? S.hist.train[S.hist.train.length - 1][1] : null;
    const lastV = S.hist.val.length ? S.hist.val[S.hist.val.length - 1][1] : m.last_val;
    $("tiles").innerHTML =
      tile(fmtN(j && j.step != null ? j.step : m.step), "steps trained") +
      tile(fmt(j && j.ema != null ? j.ema : lastT), "training loss (bits/token)") +
      tile(fmt(lastV), "validation loss (bits/token)") +
      tile(fmtBig(j && j.tokens_seen != null ? j.tokens_seen : m.tokens_seen), "tokens seen") +
      tile(j && j.running ? fmtBig(j.tok_per_s) : "–", "tokens per second") +
      tile(fmtBig(m.params), "weights") +
      tile(j && j.lr != null ? j.lr.toExponential(2) : "–", "learning rate now") +
      tile(j && j.device ? esc(j.device) + " · " + esc(j.precision) : esc(m.device), "device");
  }

  let drawPending = false;
  function drawSoon() { if (!drawPending) { drawPending = true; requestAnimationFrame(() => { drawPending = false; drawChart(); }); } }
  function drawChart() {
    const cv = $("chart"); if (!cv || cv.offsetParent === null) return;
    const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
    cv.width = w * dpr; cv.height = h * dpr;
    const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
    const css = getComputedStyle(document.documentElement);
    const muted = css.getPropertyValue("--muted"), border = css.getPropertyValue("--border");
    const cT = css.getPropertyValue("--c-train"), cV = css.getPropertyValue("--c-val");
    const tr = S.hist.train, va = S.hist.val;
    const pad = { l: 48, r: 12, t: 10, b: 30 }, pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
    ctx.font = "11px system-ui"; ctx.fillStyle = muted; ctx.strokeStyle = border;
    if (!tr.length && !va.length) { ctx.textAlign = "center"; ctx.fillText("The loss curve appears here when training starts.", w / 2, h / 2); return; }
    // Smooth the training curve so it is easy to read.
    const sm = []; let e = null;
    for (const [x, y] of tr) { e = e == null ? y : 0.9 * e + 0.1 * y; sm.push([x, e]); }
    const ys = sm.map(p => p[1]).concat(va.map(p => p[1]));
    const xMax = Math.max(1, ...tr.map(p => p[0]), ...va.map(p => p[0]), S.job && S.job.end_step || 0);
    let yMax = Math.max(...ys), yMin = Math.min(...ys);
    const span = Math.max(0.5, yMax - yMin); yMax += span * 0.08; yMin = Math.max(0, yMin - span * 0.08);
    const X = x => pad.l + pw * x / xMax, Y = y => pad.t + ph * (1 - (y - yMin) / (yMax - yMin));
    const step = niceStep((yMax - yMin) / 6);
    for (let y = Math.ceil(yMin / step) * step; y <= yMax; y += step) {
      ctx.beginPath(); ctx.moveTo(pad.l, Y(y)); ctx.lineTo(w - pad.r, Y(y)); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(+y.toFixed(2), pad.l - 6, Y(y));
    }
    const xs = niceStep(xMax / 6); ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (let x = 0; x <= xMax; x += xs) ctx.fillText(x.toLocaleString(), X(x), h - pad.b + 6);
    const line = (pts, c, wd, a) => { if (!pts.length) return; ctx.strokeStyle = c; ctx.lineWidth = wd; ctx.globalAlpha = a; ctx.beginPath(); pts.forEach(([x, y], i) => i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))); ctx.stroke(); ctx.globalAlpha = 1; };
    line(tr, cT, 1, 0.18); line(sm, cT, 2, 1); line(va, cV, 2, 1);
    if (va.length < 80) { ctx.fillStyle = cV; for (const [x, y] of va) { ctx.beginPath(); ctx.arc(X(x), Y(y), 2.5, 0, 7); ctx.fill(); } }
  }
  function niceStep(raw) { const p = Math.pow(10, Math.floor(Math.log10(Math.max(raw, 1e-9)))); const f = raw / p; return (f > 5 ? 10 : f > 2 ? 5 : f > 1 ? 2 : 1) * p; }
  window.addEventListener("resize", drawSoon);

  // ---------------------------------------------------------------- generation
  function link(range, numIn, scale, label) {
    const sync = (from) => {
      if (from === "r") numIn.value = (+range.value / scale).toFixed(2); else range.value = Math.round(+numIn.value * scale);
      label.textContent = (+numIn.value).toFixed(2);
    };
    range.addEventListener("input", () => sync("r")); numIn.addEventListener("input", () => sync("n")); sync("n");
  }
  link($("g-temp"), $("g-temp-n"), 100, $("g-temp-v"));
  link($("g-topp"), $("g-topp-n"), 100, $("g-topp-v"));

  $("gen-btn").addEventListener("click", generate);
  $("gen-prompt").addEventListener("keydown", e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) generate(); });
  $("gen-stop").addEventListener("click", () => api("stop_generate", {}).catch(fail));
  $("gen-clear").addEventListener("click", () => { $("gen-out").innerHTML = ""; $("gen-stats").textContent = ""; });
  $("gen-copy").addEventListener("click", () => { navigator.clipboard.writeText($("gen-out").innerText); toast("Copied."); });
  $("gen-color").addEventListener("change", () => $("gen-out").classList.toggle("color", $("gen-color").checked));

  let lastGen = [];
  async function generate() {
    if (S.gen) return;
    const out = $("gen-out"), prompt = $("gen-prompt").value;
    out.innerHTML = ""; const p = document.createElement("span"); p.className = "prompt"; p.textContent = prompt; out.appendChild(p);
    $("gen-btn").classList.add("hidden"); $("gen-stop").classList.remove("hidden");
    const body = {
      prompt, temperature: num($("g-temp-n"), 0, 0.8), top_p: num($("g-topp-n"), 0, 1), top_k: int($("g-topk"), 0, 0),
      min_p: num($("g-minp"), 0, 0), repetition_penalty: num($("g-rep"), 0.01, 1), max_tokens: int($("g-len"), 0, 300),
      seed: $("g-seed").value, stop_at_eot: $("g-eot").checked,
    };
    S.gen = { n: 0, bits: 0, t0: performance.now(), tokens: [] };
    lastGen = S.gen.tokens;   // the inspector reads the tokens of the latest generation
    try {
      const r = await fetch("/api/generate", { method: "POST", headers: { "Content-Type": "application/json", "X-App": "1" }, body: JSON.stringify(body) });
      if (!r.ok) throw new Error((await r.json()).error);
      const reader = r.body.getReader(), dec = new TextDecoder(); let buf = "";
      for (;;) {
        const { value, done } = await reader.read(); if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, i); buf = buf.slice(i + 1);
          if (!line.trim()) continue;
          const d = JSON.parse(line);
          if (d.error) throw new Error(d.error);
          if (d.done) continue;
          addTok(out, d);
        }
      }
    } catch (e) { fail(e); }
    S.gen = null;
    $("gen-btn").classList.remove("hidden"); $("gen-stop").classList.add("hidden");
  }
  function addTok(out, d) {
    const g = S.gen; g.n++; g.bits += d.bits; g.tokens.push(d);
    const s = document.createElement("span"); s.className = "tk"; s.textContent = d.t; s.dataset.i = g.tokens.length - 1;
    s.style.setProperty("--s", Math.min(1, d.bits / 10).toFixed(2));
    const atBottom = out.scrollHeight - out.scrollTop - out.clientHeight < 40;
    out.appendChild(s); if (atBottom) out.scrollTop = out.scrollHeight;
    const secs = (performance.now() - g.t0) / 1000;
    $("gen-stats").textContent = `${g.n} tokens · ${(g.n / secs).toFixed(1)} tokens/s · ${(g.bits / g.n).toFixed(2)} bits/token`;
  }
  $("gen-out").addEventListener("click", e => {
    const s = e.target.closest(".tk"); if (!s) return;
    const d = lastGen[+s.dataset.i] || null;
    document.querySelectorAll(".tk.sel").forEach(x => x.classList.remove("sel")); s.classList.add("sel");
    if (!d) return;
    const max = Math.max(...d.top.map(t => t[1]), 1e-9);
    $("inspect").innerHTML = `<div>Picked <code>${esc(JSON.stringify(d.t))}</code>: chance ${(100 * d.p).toFixed(1)}%, ${d.bits.toFixed(2)} bits.</div><div class="muted small" style="margin:6px 0 4px">The model's top choices:</div>` +
      d.top.map(([t, p]) => `<div class="opt ${t === d.t ? "chosen" : ""}"><code>${esc(JSON.stringify(t))}</code><div class="b" style="width:${(100 * p / max).toFixed(1)}%"></div><span>${(100 * p).toFixed(1)}%</span></div>`).join("");
  });

  // ---------------------------------------------------------------- settings
  function renderSystem() {
    const s = S.info.system;
    $("sys-card").innerHTML = `<h2>This computer</h2><div class="sys">
      <div>Devices</div><div>${s.devices.map(d => esc(d.name)).join("<br>")}</div>
      <div>PyTorch</div><div>${esc(s.torch)}${s.cuda_build ? " (CUDA " + esc(s.cuda_build) + ")" : ""}</div>
      <div>Python</div><div>${esc(s.python)}</div>
      <div>CPU threads used</div><div>${s.threads}</div>
      <div>Models folder</div><div><code>${esc(s.home)}</code> <button class="btn small" id="sys-open">Open</button></div>
    </div>`;
    $("sys-open").onclick = () => api("open_folder", {}).catch(fail);
    const gpu = s.devices.some(d => d.gpu), last = S.info.gpu_install;
    let html = `<h2>GPU acceleration</h2>`;
    if (gpu) html += `<p>✅ Training uses your graphics card: <b>${esc(s.devices[0].name)}</b>. This is often 10 to 100 times faster than the CPU.</p>`;
    else if (s.can_install_gpu) html += `<p>An NVIDIA graphics card was found, but this copy of PyTorch only uses the CPU. Install GPU support to train much faster (often 10 to 100 times). It downloads about 2.5 GB once. The app closes, installs in a new window, and opens again.</p>
      <button class="btn primary" id="gpu-install">Install NVIDIA GPU support</button>`;
    else if (s.platform === "darwin") html += `<p>On a Mac with Apple silicon (M1 or newer), training uses the GPU automatically. This Mac's GPU was not found, so the CPU is used.</p>`;
    else html += `<p>No NVIDIA graphics card was found, so training uses the CPU (all ${s.threads} threads). That is fine for small and medium models. If you add an NVIDIA card later, come back here to install GPU support.</p>
      <button class="btn ghost" id="gpu-install">Try to install NVIDIA GPU support anyway</button>`;
    if (last) html += `<p class="hint">Last GPU install: ${esc(last.time)}: ${last.ok && last.gpu ? "worked" : "did not work (see the logs folder)"}.</p>`;
    $("gpu-card").innerHTML = html;
    const b = $("gpu-install");
    if (b) b.onclick = async () => {
      if (!confirm("The app will close, download PyTorch with CUDA (about 2.5 GB) in a new window, then open again. Continue?")) return;
      try { const r = await api("install_gpu", {}); toast(r.message, 15000); } catch (e) { fail(e); }
    };
  }

  $("quit-btn").addEventListener("click", async () => {
    if (S.job && S.job.running && !confirm("A job is running. Save it and quit?")) return;
    try { await api("quit", {}); } catch (e) { /* the app is closing */ }
    document.body.innerHTML = `<div class="empty" style="margin:60px">Anything to LLM has closed. Your models are saved. You can close this tab.</div>`;
  });

  connect();
})();
