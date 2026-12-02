// wasmtune — config load + validate. Generic: no site-specific defaults.

import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { assertAllowedModel } from "./models.mjs";

export const CONFIG_NAMES = [
  "wasmtune.config.json",
  "wasmtune.config.js",
  "wasmtune.config.mjs",
  "finetune.config.json",
  "finetune.config.js",
  "finetune.config.mjs",
];

export const VALID_METHODS = new Set(["sft", "dpo", "orpo", "grpo"]);
export const VALID_BACKENDS = new Set(["auto", "unsloth", "mlx"]);

/** Retrieval defaults. See docs/rag.md. */
export const DEFAULT_RAG = {
  enabled: false,
  // The embedder must be identical at index and query time; the index records
  // which one produced it and a query embedded with anything else is refused.
  embedder: "lexical",
  // A multilingual sentence model, because a four-language site should not
  // miss a French question about English copy.
  transformersModel: "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
  dtype: "q8",
  topK: 4,
  minScore: 0.05,
  maxChars: 1200,
  overlap: 150,
  minChars: 200,
  // Written relative to output.webDir, so it ships with the rest of the model
  // assets and needs no second host.
  indexFile: "rag-index.json",
  // "public" is the corpus anyone may read; anything else is session data,
  // retrievable only while the caller's scope list includes it.
  scope: "public",
};

export function defaultConfig() {
  return {
    dataDir: "./docs",
    model: "Qwen/Qwen2.5-1.5B-Instruct",
    method: "sft",
    training: {
      backend: "auto",
      lora: { r: 16, alpha: 16, dropout: 0.05, targetModules: "auto" },
      quantization: "q4",
      epochs: 2,
      batchSize: 2,
      gradAccum: 4,
      lr: 0.0002,
      maxSeqLen: 2048,
      seed: 42,
      maxSteps: 0,
    },
    dpo: { pairsFile: "./.finetune/dpo_pairs.jsonl", beta: 0.1 },
    grpo: { rewardFile: "./rewards.py", numGenerations: 4 },
    output: { dir: "./.finetune", webDir: "./public/models" },
  };
}

export async function findConfig(cwd = process.cwd(), explicit = null) {
  if (explicit) return path.resolve(cwd, explicit);
  for (const name of CONFIG_NAMES) {
    const p = path.resolve(cwd, name);
    if (existsSync(p)) return p;
  }
  return null;
}

export async function loadConfig(cwd = process.cwd(), explicit = null) {
  const found = await findConfig(cwd, explicit);
  if (!found) {
    throw new Error(
      `no config found (looked for ${CONFIG_NAMES.join(", ")}). Run "wasmtune init" first.`,
    );
  }
  let raw;
  if (found.endsWith(".json")) {
    raw = JSON.parse(await readFile(found, "utf8"));
  } else {
    const mod = await import(pathToFileURL(found).href);
    raw = mod.default ?? mod.config ?? mod;
  }
  const cfg = normalizeConfig(raw);
  const errors = validateConfig(cfg, { cwd });
  if (errors.length) throw new Error(`invalid config ${found}:\n- ${errors.join("\n- ")}`);
  return { path: found, config: cfg };
}

// Build a config purely from CLI flags (no file). Only the essential knobs
// are flaggable; exotic settings (LoRA alpha, GRPO rewards, judge providers)
// still need a file. Throws if the two required knobs are missing.
export function configFromFlags(opts = {}, cwd = process.cwd()) {
  const o = opts ?? {};
  const missing = [];
  if (!o.dataDir) missing.push("--dataDir <dir>");
  if (!o.model) missing.push("--model <hf-id>");
  if (missing.length) {
    throw new Error(
      `no config file found and required flags missing: ${missing.join(", ")}.\n` +
        `Either run "wasmtune init" or pass --dataDir and --model.`,
    );
  }
  const raw = { dataDir: o.dataDir, model: o.model };
  if (o.method) raw.method = o.method;
  const training = {};
  if (o.backend) training.backend = o.backend;
  if (o.epochs !== undefined) training.epochs = Number(o.epochs);
  if (o.lr !== undefined) training.lr = Number(o.lr);
  if (o.batchSize !== undefined) training.batchSize = Number(o.batchSize);
  if (o.quant) training.quantization = o.quant;
  if (Object.keys(training).length) raw.training = training;
  const output = {};
  if (o.outDir) output.dir = o.outDir;
  if (o.webDir) output.webDir = o.webDir;
  if (Object.keys(output).length) raw.output = output;
  const cfg = normalizeConfig(raw);
  const errors = validateConfig(cfg, { cwd, allowLarge: !!o.allowLarge });
  if (errors.length) throw new Error(`invalid flag-built config:\n- ${errors.join("\n- ")}`);
  return { path: "<flags>", config: cfg };
}

// Resolve configuration with precedence: explicit --config file >
// auto-discovered file > CLI flags. Merges flag overrides for the essential
// knobs on top of any file: flags > file > defaults.
export async function resolveConfig(opts = {}, cwd = process.cwd()) {
  const o = opts ?? {};
  const found = await findConfig(cwd, o.config ?? null);
  if (!found) return configFromFlags(o, cwd);
  const { path: p, config: fileCfg } = await loadConfig(cwd, o.config ?? null);
  const overrides = {};
  if (o.dataDir) overrides.dataDir = o.dataDir;
  if (o.model) {
    overrides.model = o.model;
    overrides.models = null; // an explicit --model replaces the tier list
  }
  if (o.method) overrides.method = o.method;
  const training = {};
  if (o.backend) training.backend = o.backend;
  if (o.epochs !== undefined) training.epochs = Number(o.epochs);
  if (o.lr !== undefined) training.lr = Number(o.lr);
  if (o.batchSize !== undefined) training.batchSize = Number(o.batchSize);
  if (o.quant) training.quantization = o.quant;
  if (Object.keys(training).length) {
    overrides.training = { ...fileCfg.training, ...training };
  }
  const output = {};
  if (o.outDir) output.dir = o.outDir;
  if (o.webDir) output.webDir = o.webDir;
  if (Object.keys(output).length) {
    overrides.output = { ...fileCfg.output, ...output };
  }
  if (!Object.keys(overrides).length) return { path: p, config: fileCfg };
  const merged = normalizeConfig({ ...fileCfg, ...overrides });
  const errors = validateConfig(merged, { cwd, allowLarge: !!o.allowLarge });
  if (errors.length) throw new Error(`invalid merged config (${p} + flags):\n- ${errors.join("\n- ")}`);
  return { path: `${p} + flags`, config: merged };
}

export function normalizeConfig(raw = {}) {
  if (raw === null) raw = {};
  const d = defaultConfig();
  const models = Array.isArray(raw.models) && raw.models.length
    ? raw.models.map((m) => ({
        model: m.model,
        label: m.label ?? null,
        trained: m.trained !== false,
        gguf: m.gguf ?? null,
        onnx: m.onnx ?? null,
        webllm: m.webllm ?? null,
        chat: { ...(m.chat ?? {}) },
        requirements: m.requirements ?? null,
      }))
    : null;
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

// Normalized serving/training entries. Single-model configs yield one
// implicit trained entry so every consumer has one code path.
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

export function validateConfig(cfg, { cwd = process.cwd(), allowLarge = false } = {}) {
  const errors = [];
  const dirs = Array.isArray(cfg.dataDir) ? cfg.dataDir : [cfg.dataDir];
  if (!dirs.length || !dirs.every((d) => typeof d === "string" && d)) {
    errors.push("dataDir must be a folder path string or array of folder paths");
  } else {
    for (const d of dirs) {
      if (!existsSync(path.resolve(cwd, d))) {
        errors.push(`dataDir not found: ${d} (resolved from ${cwd})`);
      }
    }
  }
  if (!cfg.model || typeof cfg.model !== "string") {
    errors.push("model must be a Hugging Face id string");
  } else {
    try {
      assertAllowedModel(cfg.model, { allowLarge });
    } catch (e) {
      errors.push(e.message.split("\n")[0]);
    }
  }
  // Multi-model serving tiers: every entry must be allowlisted and unique.
  if (cfg.models) {
    const seen = new Set();
    cfg.models.forEach((m, i) => {
      if (!m?.model || typeof m.model !== "string") {
        errors.push(`models[${i}].model must be a Hugging Face id string`);
        return;
      }
      try {
        assertAllowedModel(m.model, { allowLarge });
      } catch (e) {
        errors.push(`models[${i}]: ${e.message.split("\n")[0]}`);
      }
      const key = m.model.toLowerCase();
      if (seen.has(key)) errors.push(`models[${i}]: duplicate model ${m.model}`);
      seen.add(key);
      if (m.gguf !== null && m.gguf !== undefined && typeof m.gguf !== "string") {
        errors.push(`models[${i}].gguf must be a URL string`);
      }
    });
  }
  if (!VALID_METHODS.has(cfg.method)) {
    errors.push(`method must be one of ${[...VALID_METHODS].join("|")}`);
  }
  if (!VALID_BACKENDS.has(cfg.training?.backend)) {
    errors.push(`training.backend must be one of ${[...VALID_BACKENDS].join("|")}`);
  }
  const t = cfg.training ?? {};
  for (const k of ["epochs", "batchSize", "gradAccum", "maxSeqLen", "seed"]) {
    if (t[k] !== undefined && !(Number.isFinite(Number(t[k])) && Number(t[k]) >= 0)) {
      errors.push(`training.${k} must be a non-negative number`);
    }
  }
  if (cfg.method === "dpo" && !cfg.dpo?.pairsFile) errors.push("dpo.pairsFile is required for method=dpo");
  // grpo.rewardFile is optional: the CLI falls back to python/reward.py (recall
  // + brevity) and writes it to <outDir>/default_reward.py. It used to be
  // required and pointed at a .mjs the python trainer could never import, which
  // made GRPO unusable out of the box.
  if (cfg.method === "grpo" && cfg.grpo?.rewardFile && !cfg.grpo.rewardFile.endsWith(".py")) {
    errors.push("grpo.rewardFile must be a .py module (imported by the python trainer)");
  }
  const rag = cfg.rag ?? {};
  if (rag.enabled) {
    if (!["lexical"].includes(String(rag.embedder)) && !String(rag.embedder).startsWith("transformers")) {
      errors.push('rag.embedder must be "lexical" or "transformers:<hf-model-id>"');
    }
    for (const k of ["topK", "minChars"]) {
      if (!(Number.isFinite(Number(rag[k])) && Number(rag[k]) >= 1)) {
        errors.push(`rag.${k} must be a positive number`);
      }
    }
    for (const k of ["minScore", "maxChars"]) {
      if (!(Number.isFinite(Number(rag[k])) && Number(rag[k]) > 0)) {
        errors.push(`rag.${k} must be a positive number`);
      }
    }
    if (!rag.indexFile || typeof rag.indexFile !== "string") {
      errors.push("rag.indexFile must be a file name (written under output.webDir)");
    }
  }
  return errors;
}
