import { DEFAULT_RAG, defaultConfig } from "./defaults.mjs";

function normalizeModels(models) {
  if (!Array.isArray(models) || !models.length) return null;
  return models.map((m) => ({
    model: m.model,
    label: m.label ?? null,
    trained: m.trained !== false,
    gguf: m.gguf ?? null,
    onnx: m.onnx ?? null,
    webllm: m.webllm ?? null,
    chat: { ...(m.chat ?? {}) },
    requirements: m.requirements ?? null,
  }));
}

export function normalizeConfig(raw = {}) {
  if (raw === null) raw = {};
  const d = defaultConfig();
  const models = normalizeModels(raw.models);
  return {
    dataDir: raw.dataDir ?? d.dataDir,
    model: raw.model ?? models?.[0]?.model ?? d.model,
    models,
    method: String(raw.method ?? d.method).toLowerCase(),
    training: {
      ...d.training,
      ...(raw.training ?? {}),
      lora: { ...d.training.lora, ...(raw.training?.lora ?? {}) },
    },
    dpo: { ...d.dpo, ...(raw.dpo ?? {}) },
    grpo: { ...d.grpo, ...(raw.grpo ?? {}) },
    dataset: { ...(raw.dataset ?? {}) },
    eval: { failOnRegression: true, ...(raw.eval ?? {}) },
    chat: { ...(raw.chat ?? {}) },
    rag: { ...DEFAULT_RAG, ...(raw.rag ?? {}) },
    output: { ...d.output, ...(raw.output ?? {}) },
  };
}

export function configModels(config) {
  const list = Array.isArray(config.models) && config.models.length
    ? config.models
    : [{ model: config.model, trained: true }];
  return list.map((e) => ({
    model: e.model,
    label: e.label ?? null,
    trained: e.trained !== false,
    gguf: e.gguf ?? null,
    onnx: e.onnx ?? null,
    webllm: e.webllm ?? null,
    chat: { ...(config.chat ?? {}), ...(e.chat ?? {}) },
    requirements: e.requirements ?? null,
  }));
}
