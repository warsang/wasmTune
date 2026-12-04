import { TEMPLATE } from "./sitechat-template.mjs";
import { stripThinkingInline, stripToolMarkers, toolCallIn } from "./sitechat-text.mjs";
import { groundQuestion, citedSources } from "./sitechat-rag.mjs";

let defineDefaults = null;

function mkButton(label, fn) {
  const b = document.createElement("button");
  b.textContent = label;
  b.style.cssText = "padding:6px 10px;border:1px solid #666;border-radius:6px;background:#1a1a1a;color:#eee;cursor:pointer;font-size:12px";
  b.onclick = fn;
  return b;
}

function normalizeDefineOptions({
  model,
  gguf = null,
  onnx = null,
  allowForce = false,
  workerUrl = null,
  title = "Site assistant",
  cloudUrl = null,
  systemPrompt = null,
  temperature,
  repetitionPenalty,
  presencePenalty,
  frequencyPenalty,
  maxTokens,
  topP,
  templateKwargs,
} = {}) {
  return {
    model,
    gguf,
    onnx,
    allowForce,
    workerUrl,
    title,
    cloudUrl,
    chatOpts: { systemPrompt, temperature, repetitionPenalty, presencePenalty, frequencyPenalty, maxTokens, topP, templateKwargs },
  };
}

function field(el, prop, attr, fallback) {
  return el[prop] || el.getAttribute(attr) || fallback;
}

const buildSiteChat = function () {
  const defaults = defineDefaults;
  return class SiteChat extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this.shadowRoot.innerHTML = TEMPLATE;
    this.shadowRoot.querySelector(".title").textContent = this.getAttribute("title") || defaults.title;
    this._model = this.getAttribute("model") || defaults.model;
    this._gguf = this.getAttribute("gguf") || defaults.gguf;
    this._onnx = this.getAttribute("onnx") || defaults.onnx;
    this._baseModel = this.getAttribute("base-model") || null;
    this._cloudUrl = this.getAttribute("cloud-url") || defaults.cloudUrl;
    this._workerUrl = this.getAttribute("worker-url") || defaults.workerUrl;
    this._allowForce = defaults.allowForce || this.hasAttribute("allow-force");
    this._chatOpts = defaults.chatOpts;
    this._readyFired = false;
    this._loadBlocked = false;
    this._hwShown = false;
    this._forceHw = false;
    this._smallerTiers = [];
  }

  connectedCallback() {
    const $ = (s) => this.shadowRoot.querySelector(s);
    this._log = $(".log");
    this._status = $(".status");
    this._engine = $(".engine");
    this._model = field(this, "model", "model", this._model);
    this._gguf = field(this, "gguf", "gguf", this._gguf);
    this._onnx = field(this, "onnx", "onnx", this._onnx);
    this._onnxDtype = field(this, "onnxDtype", "onnx-dtype", this._onnxDtype);
    this._onnxRevision = field(this, "onnxRevision", "onnx-revision", this._onnxRevision);
    this._transformersUrl = field(this, "transformersUrl", "transformers-url", this._transformersUrl);
    if (this.appConfig !== undefined) this._appConfig = this.appConfig;
    this._appConfig = this._appConfig ?? null;
    if (this.chatOptsPatch) this._chatOpts = { ...this._chatOpts, ...this.chatOptsPatch };
    this._baseModel = field(this, "baseModel", "base-model", this._baseModel);
    this._siteName = field(this, "siteName", "site-name", this._siteName);
    this._workerUrl = field(this, "workerUrl", "worker-url", this._workerUrl);
    this._cloudUrl = field(this, "cloudUrl", "cloud-url", this._cloudUrl);
    if (this.getAttribute("allow-force") != null) this._allowForce = true;
    for (const name of ["rag", "tools", "entryId", "entryRequirements", "hwMismatch", "forceTier"]) {
      if (this[name]) this[`_${name}`] = this[name];
    }
    if (this.smallerTiers?.length) this._smallerTiers = [...this.smallerTiers];
    if (this.getAttribute("title")) this.shadowRoot.querySelector(".title").textContent = this.getAttribute("title");
    $("form").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = $("input");
      const text = input.value.trim();
      if (!text) return;
      input.value = "";
      this.say("u", text);
      this._showPending();
      void this._ask(text);
    });
    this._historyCache = [];
    if (this._hwMismatch) this._showHwMismatch(this._hwMismatch);
    else this._worker = this._spawnWorker();
  }

  _history() {
    return this._historyCache.slice(-12);
  }

  ask(text) {
    const input = this.shadowRoot?.querySelector("input");
    if (!input) return false;
    input.value = String(text ?? "");
    this.shadowRoot.querySelector("form")?.requestSubmit();
    return true;
  }

  async _ask(text) {
    let passages = [];
    if (this._rag?.retrieve) {
      try {
        passages = await this._rag.retrieve(text);
      } catch (err) {
        this._status.textContent = `retrieval failed: ${err?.message ?? err}`;
      }
    }
    this._passages = passages;
    const messages = this._history().slice(0, -1);
    messages.push({ role: "user", content: groundQuestion(text, passages) });
    this._post(messages);
  }

  _post(messages = null) {
    this._worker?.postMessage({
      type: "chat",
      messages: messages ?? this._history(),
      model: this._model,
      onnx: this._onnx,
      cloudUrl: this._cloudUrl,
      chatOpts: this._chatOpts,
      siteName: this._siteName,
    });
  }

  setRagScope(scope) {
    this._rag?.setScope?.(scope);
    return this._rag?.scope ?? null;
  }

  purgeRag(scope) {
    return this._rag?.purgeScope?.(scope) ?? null;
  }

  async _afterAnswer(answer) {
    const call = this._tools ? toolCallIn(answer) : null;
    if (!call) {
      this._showSources(answer);
      return;
    }
    let result;
    try {
      result = await this._tools.run(call.name, call.args, {
        element: this,
        siteName: this._siteName,
      });
    } catch (err) {
      result = { ok: false, name: call.name, error: String(err?.message ?? err) };
    }
    this._showToolResult(call, result);
    this._showSources(answer);
    this.dispatchEvent(new CustomEvent("site-chat-tool", { bubbles: true, detail: { ...call, result } }));
  }

  _showSources(answer) {
    const sources = citedSources(answer, this._passages ?? []);
    if (!sources.length) return;
    const div = document.createElement("div");
    div.className = "row sources";
    div.style.cssText = "font-size:11px;opacity:.8";
    div.append(document.createTextNode("sources: "));
    sources.forEach((source, i) => {
      if (i) div.append(document.createTextNode(" · "));
      const link = document.createElement("a");
      link.href = source.url;
      link.textContent = source.title ?? source.url;
      link.style.color = "inherit";
      div.append(link);
    });
    this._log.append(div);
    this._log.scrollTop = this._log.scrollHeight;
  }

  _showToolResult(call, result) {
    const div = document.createElement("div");
    div.className = "row tool";
    div.dataset.tool = call.name;
    div.style.cssText = "font-size:12px;opacity:.9";
    const summary = result?.ok
      ? typeof result.result === "string"
        ? result.result
        : result.result?.message ?? "done"
      : result?.error ?? "failed";
    div.textContent = `${result?.ok ? "✓" : "✕"} ${call.name}: ${summary}`;
    this._log.append(div);
    this._log.scrollTop = this._log.scrollHeight;
  }

  get readyState() {
    if (this._loadBlocked) return "load-failed";
    if (this._readyFired) return "ready";
    if (this._hwShown) return "hw-mismatch";
    return "loading";
  }

  say(who, text) {
    const div = document.createElement("div");
    div.className = "row";
    div.innerHTML = `<span class="${who}">${who === "u" ? "you" : "assistant"}:</span> `;
    div.append(document.createTextNode(text));
    this._log.append(div);
    this._log.scrollTop = this._log.scrollHeight;
    this._historyCache.push({ role: who === "u" ? "user" : "assistant", content: text });
  }

  _showPending() {
    this._clearPending();
    const div = document.createElement("div");
    div.className = "row pending";
    div.dataset.pending = "1";
    div.innerHTML = `<span class="a">assistant:</span> <span class="dots"></span> `;
    const hint = document.createElement("span");
    hint.className = "hint";
    hint.textContent = this._readyFired
      ? "generating…"
      : "waiting for the model to load…";
    div.append(hint);
    this._log.append(div);
    this._log.scrollTop = this._log.scrollHeight;
  }

  _clearPending() {
    this.shadowRoot.querySelector('[data-pending="1"]')?.remove();
  }

  _loadTier(tier, { forceHw = false } = {}) {
    this._dismissHwError();
    this._dismissLoadError();
    this._loadBlocked = false;
    this._readyFired = false;
    if ("model" in tier) this._model = tier.model;
    if ("gguf" in tier) this._gguf = tier.gguf;
    if ("onnx" in tier) this._onnx = tier.onnx;
    if ("appConfig" in tier) this._appConfig = tier.appConfig;
    this._forceHw = !!forceHw || this._allowForce;
    this._worker = this._spawnWorker();
  }

  _spawnWorker(initOverride = null) {
    try {
      if (this._worker) this._worker.terminate();
      const url = this._workerUrl || new URL("./worker.js", import.meta.url);
      const w = new Worker(url, { type: "module" });
      w.onmessage = (e) => this._onWorkerMessage(e.data || {});
      const init = initOverride ?? {
        model: this._model, gguf: this._gguf, onnx: this._onnx, onnxDtype: this._onnxDtype, onnxRevision: this._onnxRevision,
        transformersUrl: this._transformersUrl,
        appConfig: this._appConfig,
        chatOpts: this._tools?.instruction
          ? { ...this._chatOpts, systemPrompt: [this._chatOpts?.systemPrompt, this._tools.instruction()].filter(Boolean).join(" ") }
          : this._chatOpts,
        entryId: this._entryId,
        requirements: this._entryRequirements, forceHw: !!this._forceHw,
      };
      this._initParams = init;
      this._wantsArtifact = !!(init.gguf || init.appConfig);
      w.postMessage({ type: "init", ...init, strictArtifacts: this._wantsArtifact });
      return w;
    } catch (err) {
      this._status.textContent = `chat unavailable: ${err.message}`;
      return null;
    }
  }

  _onWorkerMessage(m) {
    if (m.type === "status") {
      this._status.textContent = m.text;
      return;
    }
    if (m.type === "engine") {
      this._engine.textContent = m.name;
      if (!this._readyFired) {
        this._readyFired = true;
        this.dispatchEvent(new CustomEvent("site-chat-ready", { bubbles: true, detail: { engine: m.name } }));
      }
      return;
    }
    if (m.type === "token") {
      this._appendToken(m.text);
      return;
    }
    if (m.type === "retract") {
      this._retractStream(m.text, m.fallback);
      return;
    }
    if (m.type === "loadFailed") {
      this._onArtifactFailed(m);
      return;
    }
    if (m.type === "hwMismatch") {
      this._onHwMismatch(m);
      return;
    }
    if (m.type === "done") {
      this._clearPending();
      if (!m.looped) this._historyCache.push({ role: "assistant", content: m.full });
      void this._afterAnswer(m.full);
      return;
    }
    if (m.type === "error") {
      this._clearPending();
      this._status.textContent = m.message;
      if (m.fallback) this.say("a", m.fallback);
      this.dispatchEvent(new CustomEvent("site-chat-error", { bubbles: true, detail: { message: m.message } }));
    }
  }

  _onArtifactFailed(m) {
    if (m.fatal && this._cloudUrl) {
      this._readyFired = true;
      this._engine.textContent = "cloud";
      this._status.textContent = "using the cloud fallback";
      this.dispatchEvent(new CustomEvent("site-chat-ready", { bubbles: true, detail: { engine: "cloud" } }));
      return;
    }
    if (!this._wantsArtifact && !m.fatal) return;
    this._loadBlocked = true;
    this._showLoadError({ kind: m.kind, url: m.url, error: m.error, fatal: !!m.fatal });
    this.dispatchEvent(new CustomEvent("site-chat-load-failed", {
      bubbles: true, detail: { kind: m.kind, url: m.url, error: m.error, fatal: !!m.fatal },
    }));
  }

  _onHwMismatch(m) {
    this._showHwMismatch({
      reasons: m.reasons ?? [],
      required: m.required ?? null,
      detected: m.detected ?? null,
    });
  }

  _showHwMismatch(detail) {
    this._clearPending();
    this._dismissHwError();
    const div = document.createElement("div");
    div.className = "row";
    div.dataset.hwError = "1";
    const title = document.createElement("div");
    title.innerHTML = `<span class="a">assistant:</span> `;
    const b = document.createElement("b");
    b.textContent = "This device can't run the local chat model — hardware is below its requirements.";
    title.append(b);
    div.append(title);

    const d = detail?.detected ?? {};
    const bits = [
      d.webgpu
        ? `WebGPU: yes${d.adapter?.vendor ? ` (${d.adapter.vendor}${d.adapter.architecture ? `/${d.adapter.architecture}` : ""})` : ""}`
        : "WebGPU: no",
      d.budgetGB ? `memory: ~${d.budgetGB} GB` : null,
      d.cores ? `${d.cores} cores` : null,
      d.mobile ? "mobile device" : null,
    ].filter(Boolean).join(" · ");
    const detailEl = document.createElement("div");
    detailEl.style.cssText = "font-size:12px;opacity:.85;margin:4px 0";
    detailEl.textContent = `${(detail?.reasons ?? ["requirements not met"]).join("; ")}${bits ? ` — detected: ${bits}` : ""}`;
    div.append(detailEl);

    const row = document.createElement("div");
    row.style.cssText = "display:flex;gap:8px;margin-top:4px";
    row.append(mkButton("Try anyway", () => {
      const tier = this._forceTier ?? {
        model: this._model, gguf: this._gguf, onnx: this._onnx, appConfig: this._appConfig,
      };
      this._loadTier(tier, { forceHw: true });
    }));
    if (this._baseModel) {
      row.append(mkButton("Use base model instead", () => {
        this._dismissHwError();
        this._loadBlocked = false;
        this._wantsArtifact = false;
        this._forceHw = false;
        this._worker = this._spawnWorker({ model: this._baseModel, chatOpts: this._chatOpts, onnxDtype: this._onnxDtype, onnxRevision: this._onnxRevision });
      }));
    }
    div.append(row);
    this._log.append(div);
    this._log.scrollTop = this._log.scrollHeight;
    this._engine.textContent = "(hardware mismatch)";
    this._status.textContent = "hardware below model requirements — try anyway or a smaller model";
    this._hwShown = true;
    this.dispatchEvent(new CustomEvent("site-chat-hw-mismatch", { bubbles: true, detail }));
  }

  _dismissHwError() {
    this.shadowRoot.querySelector('[data-hw-error="1"]')?.remove();
    this._hwShown = false;
  }

  _showLoadError({ kind, url, error, fatal }) {
    this._clearPending();
    this._dismissLoadError();
    const div = document.createElement("div");
    div.className = "row";
    div.dataset.loadError = "1";
    const title = document.createElement("div");
    title.innerHTML = `<span class="a">assistant:</span> `;
    const b = document.createElement("b");
    b.textContent = fatal
      ? "Chat model failed to load."
      : "Site model failed to load - NOT using a fallback.";
    title.append(b);
    div.append(title);
    const detail = document.createElement("div");
    detail.style.cssText = "font-size:12px;opacity:.85;margin:4px 0";
    detail.textContent = `${kind ?? "model"}${url ? ` · ${url}` : ""} — ${error ?? "unknown error"}`;
    div.append(detail);
    const row = document.createElement("div");
    row.style.cssText = "display:flex;gap:8px;margin-top:4px";
    row.append(mkButton("↻ Retry site model", () => {
      this._dismissLoadError();
      this._loadBlocked = false;
      this._worker = this._spawnWorker();
    }));
    if (this._smallerTiers.length) {
      row.append(mkButton(`Load smaller model (${this._smallerTiers[0].entryId})`, () => {
        const next = this._smallerTiers.shift();
        this._loadTier(next);
      }));
    }
    if (this._baseModel) {
      row.append(mkButton("Use base model instead", () => {
        this._dismissLoadError();
        this._loadBlocked = false;
        this._wantsArtifact = false;
        this._forceHw = false;
        this._worker = this._spawnWorker({ model: this._baseModel, chatOpts: this._chatOpts, onnxDtype: this._onnxDtype, onnxRevision: this._onnxRevision });
      }));
    }
    div.append(row);
    this._log.append(div);
    this._log.scrollTop = this._log.scrollHeight;
    this._engine.textContent = "(load failed)";
    this._status.textContent = "site model failed — see banner above";
  }

  _dismissLoadError() {
    this.shadowRoot.querySelector('[data-load-error="1"]')?.remove();
  }

  _appendToken(t) {
    this._clearPending();
    let last = this._log.lastChild;
    if (!last || !last.dataset || last.dataset.stream !== "1") {
      last = document.createElement("div");
      last.className = "row";
      last.dataset.stream = "1";
      last.dataset.raw = "";
      last.innerHTML = `<span class="a">assistant:</span> `;
      const span = document.createElement("span");
      last.append(span);
      this._log.append(last);
    }
    last.dataset.raw += t;
    last.lastChild.textContent = stripToolMarkers(stripThinkingInline(last.dataset.raw).text);
    this._log.scrollTop = this._log.scrollHeight;
  }

  _retractStream(cleanText, fallback) {
    this._clearPending();
    const last = this._log.lastChild;
    if (last?.dataset?.stream === "1") last.remove();
    const div = document.createElement("div");
    div.className = "row";
    const shown = [cleanText, fallback].filter(Boolean).join("\n\n");
    div.innerHTML = `<span class="a">assistant:</span> `;
    div.append(document.createTextNode(shown));
    this._log.append(div);
    this._log.scrollTop = this._log.scrollHeight;
    this._historyCache.push({ role: "assistant", content: shown });
  }
  };
};

export function defineSiteChat(options = {}) {
  if (typeof window === "undefined" || typeof customElements === "undefined") {
    throw new Error("<site-chat> needs a browser DOM");
  }
  if (customElements.get("site-chat")) return;
  defineDefaults = normalizeDefineOptions(options);
  customElements.define("site-chat", buildSiteChat());
}
