import { existsSync, createReadStream } from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

export const SINGLE_FILE_WARN_BYTES = 2 * 1024 ** 3;
export const GIANT_TENSOR_ERROR_BYTES = 2 * 1024 ** 3;
export const GIANT_TENSOR_WARN_BYTES = 1 * 1024 ** 3;

export async function wasmSupportsArch(wasmPath, arch) {
  const needle = Buffer.from(String(arch));
  let tail = Buffer.alloc(0);
  for await (const chunk of createReadStream(wasmPath, { highWaterMark: 1 << 20 })) {
    const hay = Buffer.concat([tail, chunk]);
    if (hay.includes(needle)) return true;
    tail = hay.subarray(Math.max(0, hay.length - needle.length + 1));
  }
  return false;
}

export function resolveWllamaWasm(cwd = process.cwd()) {
  try {
    const require = createRequire(import.meta.url);
    const pkgPath = require.resolve("@wllama/wllama/package.json", { paths: [cwd] });
    const wasm = path.join(path.dirname(pkgPath), "esm", "wasm", "wllama.wasm");
    return existsSync(wasm) ? wasm : null;
  } catch {
    return null;
  }
}

export function shardSiblings(filePath) {
  const m = path.basename(filePath).match(/^(.*)-(\d{5})-of-(\d{5})(\.[^.]+)$/);
  if (!m) return null;
  return { stem: m[1], index: m[2], total: m[3], ext: m[4] };
}

export function shardName(split, index) {
  return `${split.stem}-${String(index).padStart(5, "0")}-of-${split.total}${split.ext}`;
}
