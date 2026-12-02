import { readFile } from "node:fs/promises";
import path from "node:path";
import { parseJudgeSpec, judgeRows } from "./judge.mjs";

export async function runJudge({ judgeSpec, outDir, byId, memoPrompts, tuned = false }) {
  const { provider, model } = parseJudgeSpec(judgeSpec);
  console.error(`[wasmtune] judge: ${provider}:${model} (advisory, memorization rows)`);
  const memIds = new Set(memoPrompts.map((p) => p.id));
  const collectOutputs = async (label) => {
    const out = JSON.parse(await readFile(path.join(outDir, `eval.out.${label}.json`), "utf8"));
    return out.filter((r) => memIds.has(r.id)).map((r) => ({
      id: r.id, prompt: byId[r.id]?.prompt ?? "",
      reference: byId[r.id]?.reference ?? "", output: r.output ?? "",
    }));
  };
  const judgeOne = async (label) => judgeRows(await collectOutputs(label), {
    provider, model,
    onProgress: (p) => {
      if (p.done % 10 === 0 || p.done === p.total) console.error(`[wasmtune] judge ${label} ${p.done}/${p.total}`);
    },
  });
  const report = { spec: judgeSpec, base: await judgeOne("base") };
  if (tuned) report.tuned = await judgeOne("tuned");
  return report;
}
