// wasmtune — one-call chat mounting (generic).
//
// mountAssistant() is the whole consumer integration: fetch the manifest
// the `wasmtune convert` step wrote, detect this device's hardware, pick the
// highest model tier that fits, mount a <site-chat> element, and surface
// hardware/load failures as a blocking banner (never a silent model swap).
// Framework adapters delegate to it.

import { defineSiteChat } from "./SiteChat.js";
import { resolveChatOptions } from "./options.mjs";
import { detectHardware, manifestEntries, pickModel, resolveRequirements, smallerEntries } from "./hardware.mjs";
import { createRag, loadIndex } from "../rag/index.mjs";
import { resolveEmbedder } from "../rag/embed.mjs";
import { loadIndex as loadStoredIndex, saveIndex } from "../rag/store.mjs";

/**
 * Build the retrieval context from an `indexUrl`, or pass through a context the
 * caller already built (which is what a host with session data wants, because it
 * has to add and purge scopes itself).
 *
 * Cached in IndexedDB under the embedder id plus the index URL, so a returning
 * visitor re-reads nothing. The key is deliberately (url, embedder) and not a
 * hash of the index: a hash would require fetching the index to compute the key,
 * which is the download the cache exists to avoid. Re-publishing an index at the
 * same URL therefore needs a cache-busting query (`?v=2`) or `clearIndexes()` —
 * documented rather than guessed at.
 */
async function resolveRagContext(rag, { fetchImpl = fetch } = {}) {
  if (!rag) return null;
  if (typeof rag.retrieve === "function") return rag; // already built by the host
  if (!rag.indexUrl) throw new Error("rag needs either an indexUrl or a built context");
  const href = new URL(rag.indexUrl, currentBase()).href;
  const embedderSpec = rag.embedder ?? null;
  const key = `rag:${embedderSpec ?? "from-index"}:${href}`;

  let index;
  try {
    index = await loadStoredIndex(key);
  } catch {
    index = null; // no IndexedDB (private mode, a worker): fall through to the network
  }
  if (!index) {
    const res = await fetchImpl(href, { cache: "no-store" });
    if (!res.ok) throw new Error(`rag index fetch failed: ${href} (HTTP ${res.status})`);
    index = await res.json();
  }

  const loaded = await loadIndex(index, {
    resolveEmbedder,
    dtype: rag.dtype ?? "q8",
    transformersUrl: rag.transformersUrl ?? null,
  });
  await persistIndex(loaded.index, key);
  return createRag({
    index: loaded.index,
    embedder: loaded.embedder,
    ...(rag.topK !== undefined ? { topK: rag.topK } : {}),
    ...(rag.minScore !== undefined ? { minScore: rag.minScore } : {}),
  });
}

async function persistIndex(index, key) {
  try {
    await saveIndex(index, { key });
    return true;
  } catch {
    return false;
  }
}

function currentBase() {
  return globalThis.location?.href
    ?? globalThis.window?.location?.href
    ?? "http://localhost/";
}

export function resolveManifestUrl(manifestUrl, base = null) {
  return new URL(manifestUrl, base ?? currentBase()).href;
}

// Serializable subset of manifest/entry chat hints.
function chatHints(from) {
  return Object.fromEntries(
    Object.entries({
      systemPrompt: from?.systemPrompt,
      temperature: from?.temperature,
      repetitionPenalty: from?.repetitionPenalty,
      presencePenalty: from?.presencePenalty,
      frequencyPenalty: from?.frequencyPenalty,
      maxTokens: from?.maxTokens,
      topP: from?.topP,
      ...(from?.templateKwargs ? { templateKwargs: from.templateKwargs } : {}),
    }).filter(([, v]) => v !== undefined),
  );
}

// Entry artifacts -> loadable forms. URLs resolve against the manifest URL so
// /models can mount anywhere. `model` is the prebuilt WebLLM id when the entry
// is served without fine-tuning.
export function resolveEntryArtifacts(entry, manifestHref) {
  const a = entry?.artifacts ?? {};
  const rawGguf = typeof a.gguf === "string" ? a.gguf : a.gguf?.url;
  const gguf = rawGguf ? new URL(rawGguf, manifestHref).href : null;
  const onnx = typeof a.onnx === "string" ? a.onnx : (a.onnx?.id ?? a.onnx?.repo ?? null);
  // The commit the publish landed in. transformers.js caches a model by
  // "<repo>/<path>@<revision>", so without one a replaced file at the same path
  // is served from cache to every returning visitor. Accept both shapes.
  const onnxRevision = (typeof a.onnx === "object" ? a.onnx?.revision : null)
    ?? a.onnxRevision ?? null;
  // transformers.js picks onnx/model_<dtype>.onnx, and the dtype strings do not
  // map 1:1 to filenames (q8 is served as model_quantized.onnx). A tier
  // therefore has to say which dtype it actually has, or the loader asks for a
  // graph that is not there. Accept both shapes: a sibling `onnxDtype` (what
  // `wasmtune convert` writes, since it is the only step that knows what it
  // produced) and `onnx: { id, dtype }` (what a hand-written manifest looks
  // like).
  const onnxDtype = (typeof a.onnx === "object" ? a.onnx?.dtype : null)
    ?? a.onnxDtype ?? null;
  const model = a.webllm ?? null;
  let appConfig = null;
  if (a.mlc?.config && a.mlc?.lib) {
    appConfig = {
      model_list: [{
        model: new URL(a.mlc.config, manifestHref).href,
        model_lib: new URL(a.mlc.lib, manifestHref).href,
      }],
    };
  }
  return { gguf, onnx, onnxDtype, onnxRevision, model, appConfig, chat: entry?.chat ?? {} };
}

// Pure manifest -> load plan (unit-testable, no DOM): resolves artifact URLs
// against the manifest URL and merges manifest chat hints under explicit
// caller options. With `hw` provided, picks the best-fitting model tier;
// without it (legacy callers/tests) the primary entry is used ungated.
export function planFromManifest(manifest, manifestHref, overrides = {}, { hw = null, allowForce = false, preferId = null } = {}) {
  const o = overrides ?? {};
  const entries = manifestEntries(manifest);
  let chosen = null;
  let pick;
  let hwMismatch = null;
  let forceTier = null;
  let smaller = [];

  if (entries.length) {
    if (hw) {
      pick = pickModel(manifest, hw, { allowForce, preferId });
      if (pick.entry) {
        chosen = pick.entry;
        smaller = smallerEntries(manifest, pick.entryId, hw)
          .map(({ entry }) => ({ entryId: entry.id, ...resolveEntryArtifacts(entry, manifestHref) }));
        if (pick.forced) {
          hwMismatch = {
            forced: true,
            reasons: pick.reasons,
            required: pick.req,
            detected: detectedOf(hw, pick.budget),
            smallestId: pick.entryId,
          };
        }
      } else {
        hwMismatch = {
          forced: false,
          reasons: pick.reasons,
          required: pick.required,
          detected: detectedOf(hw, pick.budget),
          smallestId: pick.smallestId,
        };
        if (pick.smallest) {
          forceTier = { entryId: pick.smallestId, ...resolveEntryArtifacts(pick.smallest, manifestHref) };
        }
      }
    } else {
      chosen = entries[0];
    }
  }

  const resolved = chosen
    ? resolveEntryArtifacts(chosen, manifestHref)
    : { gguf: null, onnx: null, onnxDtype: null, onnxRevision: null, model: null, appConfig: null, chat: {} };
  const fromManifest = chatHints(manifest?.chat ?? {});
  const fromEntry = chatHints(chosen?.chat ?? {});
  const chatOpts = resolveChatOptions({ ...fromManifest, ...fromEntry, ...o });

  // NOTE: manifest.base (an HF id) is informational only — never pass it as
  // `model`. `model` only carries an explicit caller value or a prebuilt
  // WebLLM id from a pretrained entry's artifacts.
  const model = o.model ?? resolved.model ?? null;
  return {
    gguf: resolved.gguf,
    appConfig: resolved.appConfig,
    onnx: resolved.onnx,
    onnxDtype: resolved.onnxDtype,
    onnxRevision: resolved.onnxRevision,
    // The site name the workers were trained with. mountAssistant prefers this
    // over its own siteName argument so the prompt the widget sends matches the
    // prompt the fine-tune was trained on.
    siteName: manifest?.dataset?.siteName ?? null,
    model,
    chatOpts,
    manifest,
    entries,
    entry: chosen,
    entryId: chosen?.id ?? null,
    entryRequirements: chosen ? resolveRequirements(chosen) : null,
    hw: hw ?? null,
    hwMismatch,
    forceTier,
    smaller,
  };
}

function detectedOf(hw, budget) {
  return {
    budgetGB: budget,
    webgpu: !!hw?.webgpu,
    deviceMemoryGB: hw?.deviceMemoryGB ?? null,
    cores: hw?.cores ?? null,
    mobile: hw?.mobile ?? null,
    adapter: hw?.adapter ?? null,
  };
}

export async function fetchManifest(manifestUrl, { fetchImpl = fetch } = {}) {
  const href = resolveManifestUrl(manifestUrl);
  const res = await fetchImpl(href, { cache: "no-store" });
  if (!res.ok) throw new Error(`manifest fetch failed: ${href} (HTTP ${res.status})`);
  return { manifest: await res.json(), href };
}

/**
 * Mount a fully-wired <site-chat> into `target`.
 *
 * @param {object} args
 * @param {HTMLElement|string} args.target container (element or selector, required)
 * @param {string} [args.manifestUrl="/models/model-manifest.json"]
 * @param {string|null} [args.baseModel] prebuilt id for the explicit opt-in base button
 * @param {string} [args.title="Site assistant"]
 * @param {string} [args.siteName] default system-prompt scope
 * @param {string|null} [args.workerUrl] custom worker build
 * @param {object|null} [args.hardware] override detected hardware (tests / advanced)
 * @param {boolean} [args.allowForce=false] auto-pick the smallest tier even if it doesn't fit
 * @param {string|null} [args.preferModel] force a specific manifest entry id
 * @param {function|null} [args.onEvent] (event) => {} for site-chat-* DOM events
 * @param {...} [args.*] chat options (temperature, maxTokens, templateKwargs, …; win over manifest)
 * @returns {Promise<{element: HTMLElement, ready: Promise<string>, plan: object}>} ready resolves with engine name
 */
export async function mountAssistant({
  target,
  manifestUrl = "/models/model-manifest.json",
  baseModel = null,
  title = "Site assistant",
  siteName = null,
  workerUrl = null,
  transformersUrl = null,
  hardware = null,
  allowForce = false,
  preferModel = null,
  rag = null,
  tools = null,
  onEvent = null,
  ...chatOpts
} = {}) {
  if (typeof window === "undefined" || typeof document === "undefined" || typeof customElements === "undefined") {
    throw new Error("mountAssistant needs a browser DOM");
  }
  const host = typeof target === "string" ? document.querySelector(target) : target;
  if (!host) throw new Error("mountAssistant: target container not found");
  defineSiteChat();

  let hw = hardware;
  if (!hw) {
    try {
      hw = await detectHardware();
    } catch {
      hw = null;
    }
  }

  let plan;
  try {
    const { manifest, href } = await fetchManifest(manifestUrl);
    plan = planFromManifest(manifest, href, chatOpts, { hw, allowForce, preferId: preferModel });
  } catch (err) {
    // No manifest (pre-training state): mount an unconfigured element and
    // let the worker report; surface the cause for adapters/debugging.
    plan = {
      gguf: null, appConfig: null, onnx: null, onnxRevision: null, model: chatOpts.model ?? null,
      chatOpts: resolveChatOptions(chatOpts), manifest: null,
      entry: null, entryId: null, entryRequirements: null,
      hw, hwMismatch: null, forceTier: null, smaller: [],
      manifestError: String(err?.message ?? err),
    };
  }

  const el = document.createElement("site-chat");
  if (title) el.setAttribute("title", title);
  if (plan.model) el.setAttribute("model", plan.model);
  if (plan.gguf) el.setAttribute("gguf", plan.gguf);
  if (plan.onnx) el.setAttribute("onnx", plan.onnx);
  if (plan.onnxDtype) el.setAttribute("onnx-dtype", plan.onnxDtype);
  // The publish commit. Without it transformers.js caches by path alone, so a
  // replaced model at the same path is served from cache to returning visitors.
  if (plan.onnxRevision) el.setAttribute("onnx-revision", plan.onnxRevision);
  // transformersUrl is a caller option, not a manifest field: which CDN or
  // self-hosted copy to use is a deployment decision, not a property of a tier.
  if (transformersUrl) el.setAttribute("transformers-url", transformersUrl);
  if (baseModel) el.setAttribute("base-model", baseModel);
  if (workerUrl) el.setAttribute("worker-url", workerUrl);
  if (allowForce) el.setAttribute("allow-force", "");
  el.appConfig = plan.appConfig;
  el.chatOptsPatch = chatOpts;
  // siteName has one source of truth: the manifest's dataset.siteName, which is
  // the same string `wasmtune train` rendered into every training example. A
  // caller passing a *different* siteName would prime the model on a prompt it
  // never saw in training — so the manifest wins and the caller's value only
  // fills in when the manifest does not name one.
  const resolvedSiteName = plan.siteName ?? siteName ?? null;
  el.siteName = resolvedSiteName;
  if (resolvedSiteName) el.setAttribute("site-name", resolvedSiteName);
  el.baseModel = baseModel;
  el.entryId = plan.entryId;
  el.entryRequirements = plan.entryRequirements;
  el.hw = plan.hw;
  if (plan.hwMismatch) {
    el.hwMismatch = plan.hwMismatch;
    el.forceTier = plan.forceTier;
  }
  if (plan.smaller?.length) el.smallerTiers = plan.smaller;
  if (tools) el.tools = tools;
  // Retrieval is resolved before the element is connected, because `tools` and
  // `rag` are read when the worker starts — but a failure here is *reported*
  // after `host.append(el)`, further down. Dispatching on a detached element
  // cannot bubble anywhere: the caller's own `onEvent` on the element would see
  // it, and a listener they put on the target container would not, which is the
  // difference between a diagnosable failure and a silent one.
  let ragError = null;
  if (rag) {
    try {
      const context = await resolveRagContext(
        typeof rag === "string" ? { indexUrl: rag } : rag,
        { fetchImpl: chatOpts.fetchImpl ?? fetch },
      );
      el.rag = context;
    } catch (err) {
      // A broken index is not a broken widget: the chat still answers, from the
      // model alone, and the reason goes on the event stream once it can travel.
      ragError = `retrieval unavailable: ${err?.message ?? err}`;
    }
  }
  if (onEvent) {
    el.addEventListener("site-chat-ready", onEvent);
    el.addEventListener("site-chat-error", onEvent);
    el.addEventListener("site-chat-load-failed", onEvent);
    el.addEventListener("site-chat-hw-mismatch", onEvent);
  }
  const ready = new Promise((resolve, reject) => {
    const to = setTimeout(() => reject(new Error("site-chat: timed out waiting for engine ready")), 10 * 60 * 1000);
    to.unref?.();
    el.addEventListener("site-chat-ready", (e) => {
      clearTimeout(to);
      resolve(e.detail?.engine ?? "unknown");
    }, { once: true });
    el.addEventListener("site-chat-load-failed", () => {
      // Banner is up; ready may still come via explicit opt-in. Do not reject.
    });
  });
  host.append(el);
  // Now that the element is in the tree the event can travel: the caller's
  // `onEvent` on the element sees it, and so does anything listening on the
  // container they passed as `target`.
  if (ragError) {
    el.dispatchEvent(new CustomEvent("site-chat-error", { bubbles: true, detail: { message: ragError } }));
  }
  return { element: el, ready, plan };
}
