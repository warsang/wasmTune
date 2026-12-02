import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import crypto from "node:crypto";

export const DTYPE_SUFFIX = {
  q4: "model_q4.onnx",
  q4f16: "model_q4.onnx",
  fp16: "model_fp16.onnx",
  fp32: "model.onnx",
  int8: "model_int8.onnx",
  uint8: "model_uint8.onnx",
  q8: "model_quantized.onnx",
};

export function graphsIn(onnxDir) {
  if (!existsSync(onnxDir)) return [];
  let files;
  try { files = readdirSync(onnxDir); } catch { return []; }
  const found = [];
  const seen = new Set();
  for (const [dtype, file] of Object.entries(DTYPE_SUFFIX)) {
    if (seen.has(file) || !files.includes(file)) continue;
    seen.add(file);
    const abs = path.join(onnxDir, file);
    const size = statSync(abs).size;
    const total = size + externalDataRefs(abs)
      .filter((ref) => files.includes(ref))
      .reduce((sum, ref) => sum + statSync(path.join(onnxDir, ref)).size, 0);
    found.push({ dtype, file, bytes: size, totalBytes: total, selfContained: total === size });
  }
  const dtypeRank = { q8: 0, q4: 1, q4f16: 2, int8: 3, uint8: 4, fp16: 5, fp32: 6 };
  return found.sort((a, b) => {
    if (a.selfContained !== b.selfContained) return a.selfContained ? -1 : 1;
    if (a.dtype !== b.dtype) {
      return (dtypeRank[a.dtype] ?? 99) - (dtypeRank[b.dtype] ?? 99);
    }
    return a.totalBytes - b.totalBytes;
  });
}

export function externalDataRefs(graphPath) {
  const ascii = readFileSync(graphPath).toString("latin1");
  return [...new Set([...ascii.matchAll(/[\w.\-/]{1,120}\.(?:onnx_data|bin\d*|data)\b/g)].map((m) => m[0]))];
}

export function sha256File(p) {
  const h = crypto.createHash("sha256");
  h.update(readFileSync(p));
  return h.digest("hex");
}
