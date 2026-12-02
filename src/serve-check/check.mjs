import { existsSync, statSync } from "node:fs";
import path from "node:path";
import { manifestEntries } from "../chat/hardware.mjs";
import { readGgufArchitecture, largestGgufTensors } from "./gguf.mjs";
import {
  SINGLE_FILE_WARN_BYTES, GIANT_TENSOR_ERROR_BYTES, GIANT_TENSOR_WARN_BYTES,
  resolveWllamaWasm, shardSiblings, shardName, wasmSupportsArch,
} from "./artifacts.mjs";

function artifactKey(a, base) {
  return a.first ? base : `${base}#${a.entryId}`;
}

function collectArtifacts(entries, details, errors) {
  const multi = entries.length > 1;
  const artifacts = [];
  entries.forEach((entry, i) => {
    const a = entry.artifacts ?? {};
    const tag = multi ? `[${entry.id ?? `model-${i}`}] ` : "";
    const hasAny = ["gguf", "mlc", "onnx", "webllm"].some((k) => a[k]);
    if (!hasAny) {
      errors.push(`${tag}entry "${entry.id ?? i}" has no browser artifacts (gguf/mlc/onnx/webllm) — this tier can never load`);
    }
    if (a.gguf) {
      const g = a.gguf;
      artifacts.push({ kind: "gguf", tag, first: i === 0, entryId: entry.id, url: typeof g === "string" ? g : g?.url });
    }
    if (a.mlc) artifacts.push({ kind: "mlc", tag, first: i === 0, entryId: entry.id, url: a.mlc.config });
    if (a.onnx) {
      const id = typeof a.onnx === "string" ? a.onnx : (a.onnx?.id ?? a.onnx?.repo ?? null);
      const remoteId = !!id && !id.startsWith("/") && !/^https?:\/\//.test(id);
      artifacts.push({ kind: "onnx", tag, first: i === 0, entryId: entry.id, url: id, remoteId });
    }
    if (a.webllm) details[`webllm${i ? `#${entry.id}` : ""}`] = a.webllm;
  });
  return artifacts;
}

async function checkRemoteUrl(a, fetchImpl, errors, details) {
  try {
    const res = await fetchImpl(a.url, { method: "HEAD" });
    if (!res.ok) errors.push(`${a.tag ?? ""}${a.kind} URL does not resolve: ${a.url} (HTTP ${res.status})`);
    else details[artifactKey(a, `${a.kind}Url`)] = "remote-ok";
  } catch (e) {
    errors.push(`${a.tag ?? ""}${a.kind} URL fetch failed: ${a.url} (${e.message})`);
  }
}

function resolveLocalArtifact(a, cwd, webDir, errors) {
  const segs = a.url.split("?")[0].split("/").filter(Boolean);
  const candidates = [path.join(cwd, segs.join(path.sep))];
  for (let i = 0; i < segs.length; i++) {
    candidates.push(path.join(webDir, ...segs.slice(i)));
  }
  const local = candidates.find((c) => existsSync(c) && statSync(c).isFile()) ?? null;
  if (!local) {
    errors.push(`${a.tag ?? ""}${a.kind} URL does not resolve to a file: ${a.url} (tried ${candidates.join(", ")})`);
  }
  return local;
}

function inspectShards(local, a, errors, details) {
  const split = shardSiblings(local);
  if (!split) return { split: null, bytes: statSync(local).size };
  const dir = path.dirname(local);
  const missing = [];
  let total = 0;
  for (let i = 1; i <= Number(split.total); i++) {
    const fp = path.join(dir, shardName(split, i));
    if (!existsSync(fp)) missing.push(shardName(split, i));
    else total += statSync(fp).size;
  }
  details[artifactKey(a, "ggufShards")] = {
    present: Number(split.total) - missing.length,
    total: Number(split.total),
    bytes: total,
  };
  if (missing.length) {
    errors.push(`${a.tag ?? ""}gguf split missing ${missing.length} shard(s): ${missing.slice(0, 3).join(", ")}${missing.length > 3 ? "…" : ""}`);
  }
  return { split, bytes: statSync(local).size };
}

function checkGgufSize(local, a, shards, warnings) {
  if (shards.split || shards.bytes <= SINGLE_FILE_WARN_BYTES) return;
  warnings.push(
    `${a.tag ?? ""}gguf is ${(shards.bytes / 1e9).toFixed(2)} GB single-file — tab fetch/OOM risk; ` +
      `consider llama-gguf-split sharding (wllama loads *-00001-of-*.gguf natively)`,
  );
}

async function checkGgufArchitecture(local, a, wasmPath, errors, details) {
  let arch;
  try {
    arch = readGgufArchitecture(local);
    details[artifactKey(a, "ggufArch")] = arch;
  } catch (e) {
    errors.push(`${a.tag ?? ""}cannot read GGUF architecture from ${local}: ${e.message}`);
    return false;
  }
  if (!wasmPath) return true;
  const supported = await wasmSupportsArch(wasmPath, arch);
  details[artifactKey(a, "runtimeSupportsArch")] = supported;
  if (!supported) {
    errors.push(
      `${a.tag ?? ""}runtime mismatch: GGUF architecture "${arch}" not found in installed wllama WASM — ` +
        `the model will fail to load in the browser (upgrade @wllama/wllama or pick a supported arch)`,
    );
  }
  return true;
}

function scanFilesFor(local, split) {
  if (!split) return [local];
  const dir = path.dirname(local);
  const files = [];
  for (let i = 1; i <= Number(split.total); i++) {
    const fp = path.join(dir, shardName(split, i));
    if (existsSync(fp)) files.push(fp);
  }
  return files;
}

function checkGiantTensors(local, a, split, errors, warnings, details) {
  try {
    const biggest = scanFilesFor(local, split)
      .flatMap((fp) => {
        try {
          return largestGgufTensors(fp, { top: 3 });
        } catch {
          return [];
        }
      })
      .sort((x, y) => y.bytes - x.bytes)
      .slice(0, 3);
    details[artifactKey(a, "largestTensors")] = biggest.map((t) => ({ name: t.name, bytes: t.bytes }));
    for (const t of biggest) {
      const gb = (t.bytes / 1e9).toFixed(2);
      if (t.bytes > GIANT_TENSOR_ERROR_BYTES) {
        errors.push(
          `${a.tag ?? ""}giant tensor "${t.name}" is ~${gb} GB in one tensor — ` +
            `no split can divide it and browser blob reads fail (saw NotReadableError). ` +
            `Requantize with: llama-quantize --tensor-type <name>=q2_k (or a smaller base model)`,
        );
      } else if (t.bytes > GIANT_TENSOR_WARN_BYTES) {
        warnings.push(`${a.tag ?? ""}large tensor "${t.name}" is ~${gb} GB — watch browser load memory`);
      }
    }
  } catch (e) {
    warnings.push(`${a.tag ?? ""}tensor scan skipped: ${e.message}`);
  }
}

async function checkLocalArtifact(a, { cwd, webDir, wasmPath, errors, warnings, details }) {
  const local = resolveLocalArtifact(a, cwd, webDir, errors);
  if (!local) return;
  details[artifactKey(a, `${a.kind}File`)] = local;
  if (a.kind !== "gguf") return;
  const shards = inspectShards(local, a, errors, details);
  details[artifactKey(a, "ggufBytes")] = shards.bytes;
  checkGgufSize(local, a, shards, warnings);
  if (!(await checkGgufArchitecture(local, a, wasmPath, errors, details))) return;
  checkGiantTensors(local, a, shards.split, errors, warnings, details);
}

async function checkArtifact(a, context) {
  if (!a.url) {
    context.errors.push(`${a.tag ?? ""}${a.kind} artifact has no URL`);
    return;
  }
  if (a.remoteId) {
    context.details[artifactKey(a, `${a.kind}Id`)] = a.url;
    return;
  }
  if (/^https?:\/\//.test(a.url)) {
    await checkRemoteUrl(a, context.fetchImpl, context.errors, context.details);
    return;
  }
  await checkLocalArtifact(a, context);
}

export async function checkServing({ cwd = process.cwd(), config, fetchImpl = globalThis.fetch } = {}) {
  const errors = [];
  const warnings = [];
  const details = {};
  const webDir = path.resolve(cwd, config?.output?.webDir ?? "./public/models");
  const manifestPath = path.join(webDir, "model-manifest.json");
  if (!existsSync(manifestPath)) {
    return { ok: false, errors: [`no model-manifest.json at ${manifestPath} — run "wasmtune convert" first`], warnings, details };
  }
  let manifest;
  try {
    const { readFile } = await import("node:fs/promises");
    manifest = JSON.parse(await readFile(manifestPath, "utf8"));
  } catch (e) {
    return { ok: false, errors: [`unreadable manifest: ${e.message}`], warnings, details };
  }
  details.manifest = manifestPath;
  details.version = manifest.version ?? null;

  const entries = manifestEntries(manifest);
  const artifacts = collectArtifacts(entries, details, errors);
  const wasmPath = resolveWllamaWasm(cwd);
  details.wllamaWasm = wasmPath;
  if (!wasmPath) warnings.push("@wllama/wllama not installed here — skipping arch-vs-runtime check");

  const context = { cwd, webDir, wasmPath, fetchImpl, errors, warnings, details };
  for (const a of artifacts) await checkArtifact(a, context);
  return { ok: errors.length === 0, errors, warnings, details };
}
