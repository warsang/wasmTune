import { existsSync } from "node:fs";
import { rm } from "node:fs/promises";
import path from "node:path";
import { execAsync, which, hashAndRename } from "./tools.mjs";

export async function convertGguf({ mergedDir, outDir, webDir, source, notes }) {
  const quantize = await which("llama-quantize");
  const converter = process.env.LLAMA_CPP_DIR
    ? path.join(process.env.LLAMA_CPP_DIR, "convert_hf_to_gguf.py")
    : null;
  if (!(quantize && converter && existsSync(converter) && mergedDir && existsSync(mergedDir))) {
    if (source !== "pretrained") {
      notes.push("gguf skipped: need llama-quantize on PATH and LLAMA_CPP_DIR pointing at a llama.cpp checkout");
    }
    return null;
  }
  try {
    const f16 = path.join(outDir, "model.f16.gguf");
    await execAsync("python3", [converter, mergedDir, "--outfile", f16, "--outtype", "f16"]);
    const out = path.join(outDir, "model.Q4_K_M.gguf");
    await execAsync(quantize, [f16, out, "Q4_K_M"]);
    await rm(f16, { force: true });
    const g = await hashAndRename(out, webDir);
    return { url: g.url, sha256: g.sha256, bytes: g.bytes };
  } catch (e) {
    notes.push(`gguf failed: ${String(e.message ?? e).slice(0, 300)}`);
    return null;
  }
}
