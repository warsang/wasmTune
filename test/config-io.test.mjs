import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  configFromFlags,
  findConfig,
  loadConfig,
  normalizeConfig,
  resolveConfig,
} from "../src/config.mjs";
import { ALLOWLIST } from "../src/models.mjs";
import { buildDataset } from "../src/dataset/index.mjs";

function site(root) {
  const dataDir = join(root, "docs");
  mkdirSync(dataDir, { recursive: true });
  writeFileSync(join(dataDir, "index.md"), `# Site\n\n${"A sentence about the product. ".repeat(120)}`);
  return dataDir;
}

test("configFromFlags builds a config from the required flags", () => {
  const root = mkdtempSync(join(tmpdir(), "wt-flags-"));
  try {
    const dataDir = site(root);
    assert.throws(() => configFromFlags({}, root), /required flags missing/);
    const { path, config } = configFromFlags({ dataDir, model: ALLOWLIST[0].hf, epochs: 1, batchSize: 2 }, root);
    assert.equal(path, "<flags>");
    assert.equal(config.training.epochs, 1);
    assert.equal(config.training.batchSize, 2);
    assert.equal(config.model, ALLOWLIST[0].hf);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("loadConfig and findConfig read a JSON config file", async () => {
  const root = mkdtempSync(join(tmpdir(), "wt-load-"));
  try {
    const dataDir = site(root);
    assert.equal(await findConfig(root), null);
    const file = join(root, "wasmtune.config.json");
    writeFileSync(file, JSON.stringify({ dataDir, model: ALLOWLIST[0].hf, method: "sft" }));
    assert.equal(await findConfig(root), file);
    const loaded = await loadConfig(root);
    assert.equal(loaded.path, file);
    assert.equal(loaded.config.model, ALLOWLIST[0].hf);
    await assert.rejects(loadConfig(root, join(root, "missing.json")), /ENOENT/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("loadConfig reads an ESM config module", async () => {
  const root = mkdtempSync(join(tmpdir(), "wt-module-"));
  try {
    const dataDir = site(root);
    const file = join(root, "wasmtune.config.mjs");
    writeFileSync(
      file,
      `export default ${JSON.stringify({ dataDir, model: ALLOWLIST[0].hf })};\n`,
    );
    const loaded = await loadConfig(root);
    assert.equal(loaded.path, file);
    assert.equal(loaded.config.dataDir, dataDir);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("resolveConfig layers flags over the file", async () => {
  const root = mkdtempSync(join(tmpdir(), "wt-merge-"));
  try {
    const dataDir = site(root);
    const file = join(root, "wasmtune.config.json");
    writeFileSync(file, JSON.stringify({ dataDir, model: ALLOWLIST[0].hf, method: "sft" }));
    const merged = await resolveConfig(
      { config: file, dataDir, model: ALLOWLIST[1].hf, method: "dpo", outDir: join(root, "out") },
      root,
    );
    assert.match(merged.path, /\+ flags$/);
    assert.equal(merged.config.model, ALLOWLIST[1].hf);
    assert.equal(merged.config.method, "dpo");
    assert.equal(merged.config.output.dir, join(root, "out"));

    rmSync(file);
    const fromFlags = await resolveConfig({ dataDir, model: ALLOWLIST[0].hf }, root);
    assert.equal(fromFlags.path, "<flags>");
    assert.ok(existsSync(join(dataDir, "index.md")));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("buildDataset writes the SFT, DPO, GRPO and holdout artifacts", async () => {
  const root = mkdtempSync(join(tmpdir(), "wt-dataset-"));
  try {
    const dataDir = site(root);
    const outDir = join(root, "out");
    const config = normalizeConfig({
      dataDir,
      model: ALLOWLIST[0].hf,
      output: { dir: outDir },
      dataset: { siteName: "Site", maxPairs: 20 },
    });
    const report = await buildDataset(config, { cwd: root });
    assert.ok(report.docs >= 1);
    assert.ok(report.chunks >= 1);
    assert.ok(report.sftPairs > 0);
    assert.ok(report.totalChars > 200);
    assert.equal(report.approxTokens, Math.ceil(report.totalChars / 4));
    for (const file of Object.values(report.files)) {
      assert.ok(existsSync(file), file);
    }
    const holdout = JSON.parse(readFileSync(report.files.holdout, "utf8"));
    assert.ok(Array.isArray(holdout));
    assert.ok(holdout.length > 0);
    const persisted = JSON.parse(readFileSync(join(outDir, "dataset.report.json"), "utf8"));
    assert.equal(persisted.sftPairs, report.sftPairs);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
