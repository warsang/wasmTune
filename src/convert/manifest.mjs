import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { slugifyModel } from "../models.mjs";

export function chatHints(chat) {
  if (!chat || typeof chat !== "object") return null;
  const { templateKwargs, temperature, repetitionPenalty, presencePenalty, frequencyPenalty, maxTokens, topP } = chat;
  const out = {};
  if (templateKwargs && typeof templateKwargs === "object") out.templateKwargs = templateKwargs;
  for (const [k, v] of Object.entries({ temperature, repetitionPenalty, presencePenalty, frequencyPenalty, maxTokens, topP })) {
    if (Number.isFinite(Number(v))) out[k] = Number(v);
  }
  return Object.keys(out).length ? out : null;
}

export function modelEntry({ modelId, label = null, siteName = null, source = "tuned", requirements = null, chat = {} }) {
  return {
    id: slugifyModel(modelId),
    label: label ?? modelId,
    base: modelId,
    source,
    ...(siteName ? { siteName } : {}),
    artifacts: {},
    ...(chatHints(chat) ? { chat: chatHints(chat) } : {}),
    ...(requirements ? { requirements } : {}),
  };
}

export function pretrainedEntry({ model, label = null, gguf = null, chat = null, requirements = null, onnx = null, onnxDtype = null, webllm = null }) {
  const artifacts = {};
  if (webllm) artifacts.webllm = webllm;
  if (onnx) artifacts.onnx = onnx;
  if (onnxDtype) artifacts.onnxDtype = onnxDtype;
  if (gguf) artifacts.gguf = gguf;
  return {
    id: slugifyModel(model),
    label: label ?? model,
    base: model,
    source: "pretrained",
    artifacts,
    ...(chatHints(chat) ? { chat: chatHints(chat) } : {}),
    ...(requirements ? { requirements } : {}),
  };
}

export function manifestVersion(entry) {
  return entry.artifacts.gguf?.sha256?.slice(0, 8)
    ?? entry.artifacts.mlc?.buildId
    ?? new Date().toISOString().replace(/[-:.]/g, "").slice(0, 15);
}

export function buildManifest({ modelId, entry, notes }) {
  const manifest = {
    base: modelId,
    created: new Date().toISOString(),
    version: manifestVersion(entry),
    models: [entry],
    artifacts: entry.artifacts,
    notes,
  };
  if (entry.siteName) manifest.dataset = { siteName: entry.siteName };
  if (entry.chat) manifest.chat = entry.chat;
  return manifest;
}

export async function writeModelsManifest({ webDir, entries, notes = [] }) {
  await mkdir(webDir, { recursive: true });
  const primary = entries.find((e) => e.source === "tuned") ?? entries[0] ?? null;
  const version = primary?.artifacts?.gguf?.sha256?.slice(0, 8)
    ?? primary?.artifacts?.mlc?.buildId
    ?? new Date().toISOString().replace(/[-:.]/g, "").slice(0, 15);
  const manifest = {
    version,
    created: new Date().toISOString(),
    models: entries,
    ...(primary ? { base: primary.base ?? null, artifacts: primary.artifacts, ...(primary.chat ? { chat: primary.chat } : {}) } : {}),
    ...(primary?.siteName ? { dataset: { siteName: primary.siteName } } : {}),
    notes,
  };
  const manifestPath = path.join(webDir, "model-manifest.json");
  await writeFile(manifestPath, JSON.stringify(manifest, null, 2));
  return { manifestPath, manifest };
}
