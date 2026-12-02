import { defineSiteChat } from "./SiteChat.js";
import { resolveChatOptions } from "./options.mjs";
import { detectHardware, manifestEntries, pickModel, resolveRequirements, smallerEntries } from "./hardware.mjs";
import { resolveRagContext } from "./rag-context.mjs";
import { fetchManifest, resolveManifestUrl } from "./manifest-io.mjs";

export { fetchManifest, resolveManifestUrl };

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

export function resolveEntryArtifacts(entry, manifestHref) {
  const a = entry?.artifacts ?? {};
  const rawGguf = typeof a.gguf === "string" ? a.gguf : a.gguf?.url;
  const gguf = rawGguf ? new URL(rawGguf, manifestHref).href : null;
  const onnx = typeof a.onnx === "string" ? a.onnx : (a.onnx?.id ?? a.onnx?.repo ?? null);
  const onnxRevision = (typeof a.onnx === "object" ? a.onnx?.revision : null)
    ?? a.onnxRevision ?? null;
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

  const model = o.model ?? resolved.model ?? null;
  return {
    gguf: resolved.gguf,
    appConfig: resolved.appConfig,
    onnx: resolved.onnx,
    onnxDtype: resolved.onnxDtype,
    onnxRevision: resolved.onnxRevision,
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

async function hardwareOrNull() {
  try {
    return await detectHardware();
  } catch {
    return null;
  }
}

function unconfiguredPlan(chatOpts, hw, err) {
  return {
    gguf: null, appConfig: null, onnx: null, onnxRevision: null, model: chatOpts.model ?? null,
    chatOpts: resolveChatOptions(chatOpts), manifest: null,
    entry: null, entryId: null, entryRequirements: null,
    hw, hwMismatch: null, forceTier: null, smaller: [],
    manifestError: String(err?.message ?? err),
  };
}

async function loadMountPlan(manifestUrl, chatOpts, options) {
  try {
    const { manifest, href } = await fetchManifest(manifestUrl);
    return planFromManifest(manifest, href, chatOpts, options);
  } catch (err) {
    return unconfiguredPlan(chatOpts, options.hw, err);
  }
}

function applyPlan(el, plan, options) {
  const { chatOpts, baseModel, workerUrl, transformersUrl, allowForce, siteName, tools } = options;
  if (plan.model) el.setAttribute("model", plan.model);
  if (plan.gguf) el.setAttribute("gguf", plan.gguf);
  if (plan.onnx) el.setAttribute("onnx", plan.onnx);
  if (plan.onnxDtype) el.setAttribute("onnx-dtype", plan.onnxDtype);
  if (plan.onnxRevision) el.setAttribute("onnx-revision", plan.onnxRevision);
  if (transformersUrl) el.setAttribute("transformers-url", transformersUrl);
  if (baseModel) el.setAttribute("base-model", baseModel);
  if (workerUrl) el.setAttribute("worker-url", workerUrl);
  if (allowForce) el.setAttribute("allow-force", "");
  el.appConfig = plan.appConfig;
  el.chatOptsPatch = chatOpts;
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
}

async function attachRag(el, rag, fetchImpl) {
  if (!rag) return null;
  try {
    el.rag = await resolveRagContext(
      typeof rag === "string" ? { indexUrl: rag } : rag,
      { fetchImpl },
    );
    return null;
  } catch (err) {
    return `retrieval unavailable: ${err?.message ?? err}`;
  }
}

function bindEvents(el, onEvent) {
  if (!onEvent) return;
  el.addEventListener("site-chat-ready", onEvent);
  el.addEventListener("site-chat-error", onEvent);
  el.addEventListener("site-chat-load-failed", onEvent);
  el.addEventListener("site-chat-hw-mismatch", onEvent);
}

function waitForReady(el) {
  return new Promise((resolve, reject) => {
    const to = setTimeout(() => reject(new Error("site-chat: timed out waiting for engine ready")), 10 * 60 * 1000);
    to.unref?.();
    el.addEventListener("site-chat-ready", (e) => {
      clearTimeout(to);
      resolve(e.detail?.engine ?? "unknown");
    }, { once: true });
  });
}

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

  const hw = hardware ?? await hardwareOrNull();
  const plan = await loadMountPlan(manifestUrl, chatOpts, { hw, allowForce, preferId: preferModel });
  const el = document.createElement("site-chat");
  if (title) el.setAttribute("title", title);
  applyPlan(el, plan, { chatOpts, baseModel, workerUrl, transformersUrl, allowForce, siteName, tools });
  const ragError = await attachRag(el, rag, chatOpts.fetchImpl ?? fetch);
  bindEvents(el, onEvent);
  const ready = waitForReady(el);
  host.append(el);
  if (ragError) {
    el.dispatchEvent(new CustomEvent("site-chat-error", { bubbles: true, detail: { message: ragError } }));
  }
  return { element: el, ready, plan };
}
