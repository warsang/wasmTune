import { existsSync } from "node:fs";
import path from "node:path";
import { assertAllowedModel } from "../models.mjs";
import { VALID_BACKENDS, VALID_METHODS } from "./defaults.mjs";

function validateDataDir(cfg, cwd, errors) {
  const dirs = Array.isArray(cfg.dataDir) ? cfg.dataDir : [cfg.dataDir];
  if (!dirs.length || !dirs.every((d) => typeof d === "string" && d)) {
    errors.push("dataDir must be a folder path string or array of folder paths");
    return;
  }
  for (const d of dirs) {
    if (!existsSync(path.resolve(cwd, d))) {
      errors.push(`dataDir not found: ${d} (resolved from ${cwd})`);
    }
  }
}

function validateModel(cfg, allowLarge, errors) {
  if (!cfg.model || typeof cfg.model !== "string") {
    errors.push("model must be a Hugging Face id string");
    return;
  }
  try {
    assertAllowedModel(cfg.model, { allowLarge });
  } catch (e) {
    errors.push(e.message.split("\n")[0]);
  }
}

function validateModels(cfg, allowLarge, errors) {
  if (!cfg.models) return;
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

function validateTraining(cfg, errors) {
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
  if (cfg.method === "grpo" && cfg.grpo?.rewardFile && !cfg.grpo.rewardFile.endsWith(".py")) {
    errors.push("grpo.rewardFile must be a .py module (imported by the python trainer)");
  }
}

function validateRag(cfg, errors) {
  const rag = cfg.rag ?? {};
  if (!rag.enabled) return;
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

export function validateConfig(cfg, { cwd = process.cwd(), allowLarge = false } = {}) {
  const errors = [];
  validateDataDir(cfg, cwd, errors);
  validateModel(cfg, allowLarge, errors);
  validateModels(cfg, allowLarge, errors);
  validateTraining(cfg, errors);
  validateRag(cfg, errors);
  return errors;
}
