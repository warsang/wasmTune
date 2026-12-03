import { existsSync } from "node:fs";
import { mkdir } from "node:fs/promises";
import path from "node:path";
import { execAsync, which, pythonHasMlc } from "./tools.mjs";

export async function convertMlc({ mergedDir, outDir, webDir, quantization, device, convTemplate, source, notes }) {
  const mlc = (await which("mlc_llm")) ?? (await pythonHasMlc());
  if (!(mlc && mergedDir && existsSync(mergedDir))) {
    if (source !== "pretrained") {
      notes.push("mlc skipped: mlc_llm not installed (pip install --pre -f https://mlc.ai/wheels mlc_llm_nightly_cpu mlc_ai_nightly_cpu)");
    }
    return null;
  }
  const mlcDir = path.join(outDir, "mlc");
  try {
    await mkdir(mlcDir, { recursive: true });
    const run = typeof mlc === "string" && mlc !== "python-mlc"
      ? (args) => execAsync(mlc, args)
      : (args) => execAsync(process.execPath, ["-m", "mlc_llm", ...args]);
    await run(["convert_weight", mergedDir, "--quantization", quantization, "-o", mlcDir]);
    const genArgs = ["gen_config", mergedDir, "--quantization", quantization, "-o", mlcDir];
    if (convTemplate !== "auto") genArgs.push("--conv-template", convTemplate);
    await run(genArgs);
    const cfgPath = path.join(mlcDir, "mlc-chat-config.json");
    const libOut = path.join(mlcDir, "lib.wasm");
    await run(["compile", cfgPath, "--device", device, "-o", libOut]);
    const buildId = new Date().toISOString().replace(/[-:.]/g, "").slice(0, 15);
    return {
      config: rel(webDir, cfgPath),
      lib: rel(webDir, libOut),
      quantization,
      device,
      buildId,
    };
  } catch (e) {
    notes.push(`mlc failed: ${String(e.message ?? e).slice(0, 300)}`);
    return null;
  }
}

function rel(webDir, p) {
  return "/" + path.relative(webDir, p).split(path.sep).join("/");
}
