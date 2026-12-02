import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { CONFIG_NAMES } from "./defaults.mjs";
import { normalizeConfig } from "./normalize.mjs";
import { validateConfig } from "./validate.mjs";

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

function flagTrainingOverrides(o) {
  const training = {};
  if (o.backend) training.backend = o.backend;
  if (o.epochs !== undefined) training.epochs = Number(o.epochs);
  if (o.lr !== undefined) training.lr = Number(o.lr);
  if (o.batchSize !== undefined) training.batchSize = Number(o.batchSize);
  if (o.quant) training.quantization = o.quant;
  return training;
}

function flagOutputOverrides(o) {
  const output = {};
  if (o.outDir) output.dir = o.outDir;
  if (o.webDir) output.webDir = o.webDir;
  return output;
}

function requireFlags(o) {
  const missing = [];
  if (!o.dataDir) missing.push("--dataDir <dir>");
  if (!o.model) missing.push("--model <hf-id>");
  if (missing.length) {
    throw new Error(
      `no config file found and required flags missing: ${missing.join(", ")}.\n` +
        `Either run "wasmtune init" or pass --dataDir and --model.`,
    );
  }
}

export function configFromFlags(opts = {}, cwd = process.cwd()) {
  const o = opts ?? {};
  requireFlags(o);
  const raw = { dataDir: o.dataDir, model: o.model };
  if (o.method) raw.method = o.method;
  const training = flagTrainingOverrides(o);
  if (Object.keys(training).length) raw.training = training;
  const output = flagOutputOverrides(o);
  if (Object.keys(output).length) raw.output = output;
  const cfg = normalizeConfig(raw);
  const errors = validateConfig(cfg, { cwd, allowLarge: !!o.allowLarge });
  if (errors.length) throw new Error(`invalid flag-built config:\n- ${errors.join("\n- ")}`);
  return { path: "<flags>", config: cfg };
}

function mergeOverrides(fileCfg, o) {
  const overrides = {};
  if (o.dataDir) overrides.dataDir = o.dataDir;
  if (o.model) {
    overrides.model = o.model;
    overrides.models = null;
  }
  if (o.method) overrides.method = o.method;
  const training = flagTrainingOverrides(o);
  if (Object.keys(training).length) overrides.training = { ...fileCfg.training, ...training };
  const output = flagOutputOverrides(o);
  if (Object.keys(output).length) overrides.output = { ...fileCfg.output, ...output };
  return overrides;
}

export async function resolveConfig(opts = {}, cwd = process.cwd()) {
  const o = opts ?? {};
  const found = await findConfig(cwd, o.config ?? null);
  if (!found) return configFromFlags(o, cwd);
  const { path: p, config: fileCfg } = await loadConfig(cwd, o.config ?? null);
  const overrides = mergeOverrides(fileCfg, o);
  if (!Object.keys(overrides).length) return { path: p, config: fileCfg };
  const merged = normalizeConfig({ ...fileCfg, ...overrides });
  const errors = validateConfig(merged, { cwd, allowLarge: !!o.allowLarge });
  if (errors.length) throw new Error(`invalid merged config (${p} + flags):\n- ${errors.join("\n- ")}`);
  return { path: `${p} + flags`, config: merged };
}
