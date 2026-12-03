import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { writeFile, mkdir } from "node:fs/promises";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { DEFAULT_ENDPOINT } from "./publish/hub.mjs";

export { DTYPE_SUFFIX, graphsIn, externalDataRefs, sha256File } from "./publish/graphs.mjs";
export { ensureRepo, verifyUploaded } from "./publish/hub.mjs";
export { inlineChatTemplate } from "./publish/tokenizer.mjs";

const PKG_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function venvPython(outDir) {
  if (!outDir) return null;
  const bin = process.platform === "win32" ? "Scripts" : "bin";
  const exe = process.platform === "win32" ? "python.exe" : "python";
  let dir = path.resolve(outDir);
  for (;;) {
    const candidate = path.join(dir, ".finetune-venv", bin, exe);
    if (existsSync(candidate)) return candidate;
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return null;
}

export function tokenFor(explicit = null, env = process.env) {
  return explicit ?? env.HF_TOKEN ?? env.HUGGING_FACE_HUB_TOKEN ?? null;
}

export async function uploadFile({
  repoId, token, localPath, pathInRepo, summary = null,
  endpoint = DEFAULT_ENDPOINT, outDir = null, python = null,
}) {
  if (!existsSync(localPath)) {
    throw new Error(`upload ${pathInRepo} failed: ${localPath} does not exist`);
  }
  const venvPy = venvPython(outDir);
  const py = python ?? (venvPy && existsSync(venvPy) ? venvPy
    : (existsSync("/usr/bin/python3") ? "/usr/bin/python3" : "python3"));
  const script = path.join(PKG_ROOT, "python", "hf_upload.py");
  let stdout = "";
  const child = spawn(py, [
    script,
    "--file", localPath,
    "--repo", repoId,
    "--path-in-repo", pathInRepo,
    "--token", token ?? "",
    "--commit-message", summary ?? `wasmtune: publish ${pathInRepo}`,
  ], { stdio: ["ignore", "pipe", "inherit"] });
  child.stdout.setEncoding("utf8");
  child.stdout.on("data", (d) => { stdout += d; });
  const code = await new Promise((resolve, reject) => {
    child.on("error", reject);
    child.on("close", resolve);
  });
  if (code !== 0) {
    throw new Error(`upload ${pathInRepo} failed (python exit ${code})`);
  }
  const oid = /^OID (\S+)$/m.exec(stdout)?.[1] ?? null;
  return { pathInRepo, bytes: statSync(localPath).size, oid };
}

function slugifyOnnxRepo(repoId) {
  return String(repoId).split("/").pop()
    ?.replace(/[^a-z0-9.-]+/gi, "-").replace(/^-+|-+$/g, "").toLowerCase() ?? "onnx-tier";
}

function chatHints(chat) {
  if (!chat) return null;
  const keys = ["temperature", "maxTokens", "repetitionPenalty",
    "presencePenalty", "frequencyPenalty", "topP"];
  const out = Object.fromEntries(
    keys.filter((k) => chat[k] !== undefined).map((k) => [k, chat[k]]));
  return Object.keys(out).length ? out : null;
}

export function writeOnnxManifestEntry({
  manifestPath = "public/models/model-manifest.json",
  repoId,
  dtype = null,
  siteName = null,
  label = null,
  base = null,
  chat = null,
  revision = null,
}) {
  const target = path.resolve(manifestPath);
  let manifest = { version: "0", models: [], notes: [] };
  if (existsSync(target)) {
    try { manifest = JSON.parse(readFileSync(target, "utf8")); } catch { manifest = { version: "0", models: [], notes: [] }; }
  }
  if (!Array.isArray(manifest.models)) manifest.models = [];

  const entry = {
    id: slugifyOnnxRepo(repoId),
    label: label ?? `${repoId.split("/").pop()} (published ONNX)`,
    base: base ?? repoId,
    source: "tuned",
    ...(siteName ? { siteName } : {}),
    artifacts: { onnx: repoId, ...(dtype ? { onnxDtype: dtype } : {}) },
    ...(chatHints(chat) ? { chat: chatHints(chat) } : {}),
  };
  if (siteName) manifest.dataset = { ...(manifest.dataset ?? {}), siteName };

  const at = manifest.models.findIndex((m) => {
    if (m.id === entry.id) return true;
    const onnx = m?.artifacts?.onnx;
    const repo = typeof onnx === "string" ? onnx : (onnx?.id ?? onnx?.repo ?? null);
    return repo === repoId;
  });
  if (at === -1) manifest.models.unshift(entry);
  else {
    const existing = manifest.models[at];
    const existingOnnx = existing?.artifacts?.onnx;
    const nested = typeof existingOnnx === "object" && existingOnnx !== null;
    manifest.models[at] = {
      ...entry,
      ...existing,
      artifacts: {
        ...existing.artifacts,
        onnx: nested
          ? { ...existingOnnx, id: repoId, ...(dtype ? { dtype } : {}), ...(revision ? { revision } : {}) }
          : repoId,
      },
    };
  }

  manifest.created = new Date().toISOString();
  mkdirSync(path.dirname(target), { recursive: true });
  writeFileSync(target, JSON.stringify(manifest, null, 2));
  return { path: target, entry };
}

export async function writeModelCard({ dir, siteName, baseModel, dtype, repoId = null, evalReport = null }) {
  const lines = [
    "---",
    "library_name: transformers.js",
    ...(baseModel ? ["base_model: " + baseModel] : []),
    "tags:",
    "  - wasmtune",
    "  - onnx",
    "---",
    "",
    `# ${siteName} assistant (fine-tuned ${path.basename(baseModel ?? "site model")})`,
    "",
    "Fine-tuned with [wasmtune](https://github.com/warsang/wasmTune) on the pages of",
    `the content folder behind \`${siteName}\`, then exported to ONNX for in-browser`,
    "inference with transformers.js.",
    "",
    "```js",
    'import { pipeline } from "@huggingface/transformers";',
    `const gen = await pipeline("text-generation", "${repoId ?? "org/repo"}", { dtype: "${dtype ?? "q8"}" });`,
    "```",
    "",
    "Inference runs entirely on the visitor's device. The weights here are a",
    "static download; no inference server is involved.",
    "",
  ];
  if (evalReport) {
    lines.push(
      "## Eval",
      "",
      "```",
      `base   avg=${evalReport.base?.avg ?? "?"}`,
      `tuned  avg=${evalReport.tuned?.avg ?? "?"}`,
      `delta  ${evalReport.delta ?? "?"}`,
      "```",
      "",
      "Keyword recall only: a passing gate means training moved the model, not",
      "that the answers are correct. Check `faithfulness` and `untraced` in",
      "`eval.report.json` before relying on it.",
      "",
    );
  }
  const cardDir = process.env.WASMTUNE_CARD_DIR
    ?? path.join(dir, ".finetune", "model-card");
  await mkdir(cardDir, { recursive: true });
  const out = path.join(cardDir, "README.md");
  await writeFile(out, lines.join("\n"));
  return out;
}
