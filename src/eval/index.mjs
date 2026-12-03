import { readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import path from "node:path";
import { evalLoopContrasts } from "../dataset/dpo.mjs";
import { resolveDecoding } from "./decoding.mjs";
import { ensureVenv, runPython } from "../train/venv.mjs";
import { defaultSystemPrompt } from "../chat/options.mjs";
import { DEFAULT_MAX_PROMPTS, DEFAULT_MAX_TOKENS } from "./prompts.mjs";
import { prepareEvalInputs } from "./inputs.mjs";
import { scoreRows, buildModelReport } from "./rows.mjs";
import { runJudge } from "./judge-run.mjs";

export { DEFAULT_MAX_PROMPTS, DEFAULT_MAX_TOKENS, MEMO_KINDS, buildMemorizationPrompts, buildEvalPrompts } from "./prompts.mjs";
export { formatEvalTable } from "./report.mjs";

function createRunner({ backend, outDir, promptsPath, decoding, modelForBackend, promptSiteName }) {
  return async (label, adapters) => {
    const outPath = path.join(outDir, `eval.out.${label}.json`);
    const args = ["--backend", backend === "mlx" ? "mlx" : "cuda",
      "--model", modelForBackend, "--prompts", promptsPath, "--out", outPath,
      "--max-tokens", String(decoding.maxTokens ?? 96)];
    args.push("--system-prompt", defaultSystemPrompt(promptSiteName));
    args.push(
      "--temperature", String(decoding.temperature ?? 0),
      "--top-p", String(decoding.topP ?? 1),
      "--repetition-penalty", String(decoding.repetitionPenalty ?? 1),
      "--presence-penalty", String(decoding.presencePenalty ?? 0),
      "--frequency-penalty", String(decoding.frequencyPenalty ?? 0),
    );
    if (adapters) args.push("--adapters", adapters);
    await runPython({ outDir, script: "python/eval_lm.py", args });
    return JSON.parse(await readFile(outPath, "utf8"));
  };
}

export async function runEval(config, { cwd = process.cwd(), backend = "mlx", maxPrompts = DEFAULT_MAX_PROMPTS, maxTokens = DEFAULT_MAX_TOKENS, skipTuned = false, python = "python3", judge = null } = {}) {
  const inputs = await prepareEvalInputs(config, { cwd, maxPrompts });
  const { outDir, promptsPath, byId, memoPrompts, genPrompts, convPrompts } = inputs;
  await ensureVenv({ outDir, backend, cwd, python });
  const modelForBackend = backend === "mlx" ? (config.training?.mlxModel ?? config.model) : config.model;
  const decoding = resolveDecoding(config, cwd);
  const promptSiteName = config.dataset?.siteName ?? path.basename(path.resolve(cwd, config.dataDir));
  const runOne = createRunner({ backend, outDir, promptsPath, decoding, modelForBackend, promptSiteName });

  const baseRows = scoreRows(await runOne("base", null), byId);
  const base = buildModelReport(modelForBackend, baseRows);

  let tuned = null;
  const adaptersDir = path.join(outDir, "run", "adapters");
  if (!skipTuned && existsSync(adaptersDir)) {
    const tunedRows = scoreRows(await runOne("tuned", adaptersDir), byId);
    tuned = buildModelReport(modelForBackend, tunedRows, { adapters: adaptersDir });
  }

  const memDelta = tuned ? Math.round((tuned.memorization.avg - base.memorization.avg) * 1000) / 1000 : null;
  const delta = tuned ? Math.round((tuned.avg - base.avg) * 1000) / 1000 : null;
  const failOnRegression = config.eval?.failOnRegression ?? true;
  const regression = tuned ? memDelta < 0 : false;

  const judgeSpec = judge ?? config.eval?.judge ?? null;
  const judgeReport = judgeSpec
    ? await runJudge({ judgeSpec, outDir, byId, memoPrompts, tuned: !!tuned })
    : null;

  const report = {
    created: new Date().toISOString(),
    prompts: promptsPath,
    memoPrompts: memoPrompts.length,
    genPrompts: genPrompts.length,
    convPrompts: convPrompts.length,
    base, tuned, delta, memDelta, regression, gate: failOnRegression ? !regression : true,
    judge: judgeReport,
  };
  const reportPath = path.join(outDir, "eval.report.json");
  await writeFile(reportPath, JSON.stringify(report, null, 2));

  const loops = evalLoopContrasts(report, byId, {});
  const loopsPath = path.join(outDir, "eval.dpo-loops.jsonl");
  await writeFile(loopsPath, loops.map((r) => JSON.stringify(r)).join("\n") + (loops.length ? "\n" : ""));
  report.dpoLoops = { count: loops.length, file: loopsPath };
  await writeFile(reportPath, JSON.stringify(report, null, 2));
  if (loops.length) console.error(`[wasmtune] eval: ${loops.length} loop contrasts -> ${loopsPath} (used by train --method dpo)`);
  return { reportPath, report };
}
