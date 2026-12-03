import { mkdir, readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import path from "node:path";
import { collectTexts } from "../dataset/collect.mjs";
import { chunkDocs } from "../dataset/chunk.mjs";
import { CONVERSE_PROBES } from "./score.mjs";
import { buildEvalPrompts, buildMemorizationPrompts } from "./prompts.mjs";

function siteNameOf(config, cwd) {
  return config.dataset?.siteName
    ?? (path.basename(path.resolve(cwd)) || "this website").replace(/[-_]+/g, " ");
}

async function sourceByKeyFor(config, cwd) {
  const { docs } = await collectTexts(config.dataDir, { cwd });
  const sourceByKey = new Map();
  for (const c of chunkDocs(docs)) {
    sourceByKey.set(`${c.source}::${c.ordinal ?? 0}`, c.text);
  }
  return sourceByKey;
}

async function buildPromptsSet(config, { cwd, maxPrompts, holdoutChunks, sftPairs }) {
  const siteName = siteNameOf(config, cwd);
  const sourceByKey = await sourceByKeyFor(config, cwd);
  const memoPrompts = buildMemorizationPrompts(sftPairs, { maxPrompts, sourceByKey });
  const genPrompts = (await buildEvalPrompts(holdoutChunks, {
    siteName,
    maxPrompts: Math.max(5, Math.floor(maxPrompts / 2)),
  })).map((p) => {
    const chunk = holdoutChunks.find((c) => c.source === p.source);
    return { ...p, sourceText: String(chunk?.text ?? "").slice(0, 4000) };
  });
  const convPrompts = CONVERSE_PROBES.map((p) => ({
    ...p, reference: "", source: "<converse>", kind: `conv-${p.kind}`,
  }));
  return { siteName, memoPrompts, genPrompts, convPrompts };
}

export async function prepareEvalInputs(config, { cwd = process.cwd(), maxPrompts = 30 } = {}) {
  const outDir = path.resolve(cwd, config.output?.dir ?? "./.finetune");
  await mkdir(outDir, { recursive: true });
  const holdoutPath = path.join(outDir, "dataset.holdout.json");
  if (!existsSync(holdoutPath)) {
    throw new Error(`no holdout found at ${holdoutPath} — run "wasmtune dataset" first (newer versions write dataset.holdout.json).`);
  }
  const holdoutChunks = JSON.parse(await readFile(holdoutPath, "utf8"));
  const sftPath = path.join(outDir, "dataset.sft.jsonl");
  if (!existsSync(sftPath)) {
    throw new Error(`no SFT dataset at ${sftPath} — run "wasmtune dataset" first.`);
  }
  const sftPairs = (await readFile(sftPath, "utf8")).split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));
  const prompts = await buildPromptsSet(config, { cwd, maxPrompts, holdoutChunks, sftPairs });
  if (!prompts.memoPrompts.length) throw new Error("no eval prompts could be built (corpus too small?).");
  const allPrompts = [...prompts.memoPrompts, ...prompts.genPrompts, ...prompts.convPrompts];
  const promptsPath = path.join(outDir, "eval.prompts.jsonl");
  await writeFile(promptsPath, allPrompts.map((r) => JSON.stringify(r)).join("\n") + "\n");
  return {
    outDir, promptsPath, allPrompts, ...prompts,
    byId: Object.fromEntries(allPrompts.map((p) => [p.id, p])),
  };
}
