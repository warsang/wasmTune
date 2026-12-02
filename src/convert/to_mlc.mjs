import { existsSync } from "node:fs";
import { mkdir, writeFile, rename, rm } from "node:fs/promises";
import path from "node:path";
import { runPython } from "../train/venv.mjs";
import { which, execAsync } from "./tools.mjs";
import { modelEntry, buildManifest } from "./manifest.mjs";
import { convertMlc } from "./mlc.mjs";
import { convertGguf } from "./gguf.mjs";

export { hashAndRename } from "./tools.mjs";
export { pretrainedEntry, writeModelsManifest } from "./manifest.mjs";

function rel(webDir, p) {
  return "/" + path.relative(webDir, p).split(path.sep).join("/");
}

async function exportOnnx(optimum, mergedDir, out, notes) {
  let exportError = null;
  try {
    await execAsync(optimum, [
      "export", "onnx",
      "--model", mergedDir,
      "--task", "text-generation-with-past",
      out,
    ]);
  } catch (e) {
    exportError = e;
  }
  const onnxGraph = path.join(out, "model.onnx");
  if (!existsSync(onnxGraph)) {
    throw exportError ?? new Error("optimum-cli produced no model.onnx");
  }
  if (exportError) {
    notes.push(
      `onnx: optimum-cli exited non-zero but wrote a loadable model.onnx ` +
      `(its cleanup expects model.onnx.data; this torch wrote model.onnx_data) - proceeding`,
    );
  }
}

async function quantizeOnnx(out, finetuneOut, entry) {
  const onnxDtypes = await runPython({
    outDir: finetuneOut, script: "python/quantize_onnx.py",
    args: ["--onnx-dir", out, "--dtypes", "q4f16 q4 q8"],
  }).then(() => {
    const found = [];
    for (const [dtype, file] of [["q4", "model_q4.onnx"], ["q8", "model_quantized.onnx"]]) {
      if (existsSync(path.join(out, file))) found.push(dtype);
    }
    return found;
  }).catch(() => []);

  if (onnxDtypes.length) entry.artifacts.onnxDtype = onnxDtypes[0];
}

async function dedupeOnnx(out, finetuneOut, notes) {
  for (const f of [
    "model_quantized.onnx", "model_q4.onnx", "model_fp16.onnx", "model.onnx",
  ]) {
    const src = path.join(out, f);
    if (!existsSync(src)) continue;
    const tmp = path.join(out, `${path.basename(f, ".onnx")}.dedup.onnx`);
    try {
      await runPython({
        outDir: finetuneOut, script: "python/dedupe_onnx.py",
        args: ["--model", src, "--out", tmp, "--data-name", `${f}_data`],
      });
      if (existsSync(tmp)) await rename(tmp, src);
    } catch (e) {
      notes.push(`onnx dedupe skipped for ${f}: ${e.message}`);
      await rm(tmp, { force: true }).catch(() => {});
    }
  }
}

async function convertOnnx(entry, { mergedDir, outDir, webDir, venvOutDir, source, notes }) {
  const optimum = await which("optimum-cli");
  if (!(optimum && mergedDir && existsSync(mergedDir))) {
    if (source !== "pretrained") {
      notes.push("onnx skipped: optimum-cli not installed (pip install optimum[onnxruntime] for Transformers.js output)");
    }
    return;
  }
  try {
    const out = path.join(outDir, "onnx");
    await exportOnnx(optimum, mergedDir, out, notes);
    const finetuneOut = venvOutDir
      ? path.resolve(venvOutDir)
      : path.resolve(mergedDir, "..", "..");
    await quantizeOnnx(out, finetuneOut, entry);
    await dedupeOnnx(out, finetuneOut, notes);
    entry.artifacts.onnx = rel(webDir, out);
  } catch (e) {
    const partial = existsSync(path.join(outDir, "onnx", "model.onnx"));
    notes.push(partial ? `onnx partial: ${e.message}` : `onnx skipped: ${e.message}`);
  }
}

export async function convertModel({
  mergedDir,
  webDir,
  modelId,
  quantization = "q4f16_1",
  device = "webgpu",
  convTemplate = "auto",
  chat = {},
  subdir = null,
  label = null,
  siteName = null,
  source = "tuned",
  requirements = null,
  writeManifest = true,
  venvOutDir = null,
} = {}) {
  await mkdir(webDir, { recursive: true });
  const outDir = subdir ? path.join(webDir, subdir) : webDir;
  const entry = modelEntry({ modelId, label, siteName, source, requirements, chat });
  const notes = [];

  const mlc = await convertMlc({ mergedDir, outDir, webDir, quantization, device, convTemplate, source, notes });
  if (mlc) entry.artifacts.mlc = mlc;

  const gguf = await convertGguf({ mergedDir, outDir, webDir, source, notes });
  if (gguf) entry.artifacts.gguf = gguf;

  await convertOnnx(entry, { mergedDir, outDir, webDir, venvOutDir, source, notes });

  const manifest = buildManifest({ modelId, entry, notes });
  let manifestPath = null;
  if (writeManifest) {
    manifestPath = path.join(webDir, "model-manifest.json");
    await writeFile(manifestPath, JSON.stringify(manifest, null, 2));
  }
  return { manifestPath, manifest, entry, notes };
}
