import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { detectHardware, resolveRequirements } from "../src/chat/hardware.mjs";
import { normalizeConfig, validateConfig } from "../src/config.mjs";
import { ALLOWLIST } from "../src/models.mjs";
import { collectTexts, cleanText } from "../src/dataset/collect.mjs";
import {
  swapEntities,
  sftToDpoSeed,
  evalLoopContrasts,
  loadDpoPairs,
} from "../src/dataset/dpo.mjs";
import {
  splitSentences,
  compressAnswer,
  commandDensity,
  extractCodeExamples,
} from "../src/dataset/qa.mjs";

test("detectHardware reads every signal and tolerates a missing adapter", async () => {
  const hw = await detectHardware({
    crossOriginIsolated: true,
    navigator: {
      deviceMemory: 8,
      hardwareConcurrency: 12,
      userAgentData: { mobile: true },
      userAgent: "Mobi",
      gpu: {
        requestAdapter: async () => ({
          info: { vendor: "v", architecture: "a", device: "d" },
          limits: { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 1024 },
        }),
      },
    },
  });
  assert.deepEqual(hw, {
    webgpu: true,
    adapter: { vendor: "v", architecture: "a", device: "d", maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 1024 },
    deviceMemoryGB: 8,
    cores: 12,
    mobile: true,
    crossOriginIsolated: true,
  });

  const legacy = await detectHardware({
    navigator: {
      deviceMemory: 0,
      hardwareConcurrency: 0,
      userAgent: "Mobi",
      gpu: { requestAdapter: async () => ({ requestAdapterInfo: async () => ({ vendor: "legacy" }) }) },
    },
  });
  assert.equal(legacy.webgpu, true);
  assert.equal(legacy.adapter.vendor, "legacy");
  assert.equal(legacy.deviceMemoryGB, null);
  assert.equal(legacy.cores, null);
  assert.equal(legacy.mobile, true);

  const denied = await detectHardware({
    navigator: {
      userAgentData: { mobile: false },
      gpu: {
        requestAdapter: async () => {
          throw new Error("denied");
        },
      },
    },
  });
  assert.equal(denied.webgpu, false);
  assert.equal(denied.mobile, false);

  const bare = await detectHardware({});
  assert.equal(bare.webgpu, false);
  assert.equal(bare.crossOriginIsolated, false);
});

test("normalizeConfig tolerates null and undefined", () => {
  assert.deepEqual(normalizeConfig(null), normalizeConfig({}));
  assert.deepEqual(normalizeConfig(undefined), normalizeConfig({}));
});

test("resolveRequirements has a total fallback for unknown entries", () => {
  const req = resolveRequirements({ id: "unknown-id", base: null });
  assert.equal(req.known, false);
  assert.equal(req.source, "unknown");
  assert.equal(req.minDeviceMemoryGB, 2);
  assert.equal(req.tier, "mid");
  assert.equal(req.needsWebGPU, false);
  assert.equal(req.mobileOk, true);
  assert.equal(req.cpuOk, true);
});

test("validateConfig reports every multi-model and method error", () => {
  const valid = ALLOWLIST[0].hf;
  const errors = validateConfig(
    normalizeConfig({
      method: "dpo",
      dataDir: [],
      dpo: { pairsFile: null },
      training: { epochs: -1, batchSize: "x", gradAccum: -2, maxSeqLen: "y", seed: -3 },
      models: [
        { model: "" },
        { model: "not/allowed" },
        { model: valid, gguf: 5 },
        { model: valid },
      ],
    }),
  );
  const joined = errors.join("\n");
  assert.match(joined, /dataDir must be a folder path/);
  assert.match(joined, /models\[0\]\.model must be/);
  assert.match(joined, /models\[1\]: .*not on the small-model allowlist/);
  assert.match(joined, /models\[2\]\.gguf must be a URL string/);
  assert.match(joined, /models\[3\]: duplicate model/);
  assert.match(joined, /training\.epochs must be a non-negative number/);
  assert.match(joined, /training\.batchSize must be a non-negative number/);
  assert.match(joined, /training\.gradAccum must be a non-negative number/);
  assert.match(joined, /training\.maxSeqLen must be a non-negative number/);
  assert.match(joined, /training\.seed must be a non-negative number/);
  assert.match(joined, /dpo\.pairsFile is required/);

  const grpo = validateConfig(normalizeConfig({ method: "grpo", grpo: { rewardFile: "rewards.mjs" } }));
  assert.match(grpo.join("\n"), /grpo\.rewardFile must be a \.py module/);

  const missing = validateConfig(normalizeConfig({ dataDir: "./does-not-exist-anywhere" }));
  assert.match(missing.join("\n"), /dataDir not found/);
});

test("collectTexts handles multiple roots, file roots and skipped trees", async () => {
  const root = mkdtempSync(join(tmpdir(), "wt-collect-"));
  try {
    const a = join(root, "a");
    const b = join(root, "b");
    mkdirSync(a);
    mkdirSync(b);
    writeFileSync(join(a, "one.md"), `# One\n\n${"word ".repeat(120)}`);
    writeFileSync(join(b, "two.html"), `<html><body><h1>Two</h1><p>${"text ".repeat(120)}</p></body></html>`);
    writeFileSync(join(a, "imports.js"), `import x from "y";\n${"export const z = 1;\n".repeat(40)}`);
    writeFileSync(join(a, "tiny.txt"), "too short");
    mkdirSync(join(a, "node_modules"));
    writeFileSync(join(a, "node_modules", "skip.md"), "should not be read ".repeat(30));
    const single = join(a, "one.md");

    const collected = await collectTexts([a, b, single], { cwd: root });
    assert.ok(collected.docs.length >= 2);
    assert.ok(collected.docs.some((doc) => doc.path.endsWith("two.html")));
    assert.ok(!collected.docs.some((doc) => doc.path.includes("node_modules")));

    const limited = await collectTexts(a, { cwd: root, maxBytes: 10 });
    assert.ok(limited.docs.length === 0);

    await assert.rejects(collectTexts(join(root, "missing"), { cwd: root }), /dataDir not found/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("cleanText strips imports, entities and keeps structure", () => {
  const html = cleanText("<h1>Title</h1><p>&amp; &lt;tag&gt;</p>", ".html");
  assert.match(html, /# Title/);
  assert.match(html, /& <tag>/);
  const js = cleanText('import x from "y";\nexport const z = 1;\n\n\nkept', ".js");
  assert.equal(js, "export const z = 1;\nkept");
  assert.equal(cleanText("a &lt; b", ".md"), "a < b");
});

test("swapEntities returns null without two entities and swaps otherwise", () => {
  assert.equal(swapEntities("nothing to swap"), null);
  assert.equal(swapEntities("one 42 only"), null);
  assert.equal(swapEntities("the code is 12 for Alpha users."), "the code is Alpha for 12 users.");
  assert.equal(swapEntities("use `a` before `b` now"), "use `b` before `a` now");
});

test("sftToDpoSeed produces concise, faithful and humble triplets", () => {
  const chunk = { source: "a.md", ordinal: 0, text: "source text ".repeat(80) };
  const sft = [
    {
      messages: [
        { role: "user", content: "what is the code?" },
        { role: "assistant", content: "the code is 12 for Alpha users on every machine." },
      ],
      meta: { kind: "fact-qa", source: "a.md", ordinal: 0 },
    },
    {
      messages: [
        { role: "user", content: "out of scope?" },
        { role: "assistant", content: "I don't have information about that." },
      ],
      meta: { kind: "converse", source: "x" },
    },
    {
      messages: [
        { role: "user", content: "explain it" },
        { role: "assistant", content: "long explanation ".repeat(50) },
      ],
      meta: { kind: "explain" },
    },
  ];
  const pairs = sftToDpoSeed(sft, { chunks: [chunk] });
  assert.ok(pairs.some((pair) => pair.meta.kind === "dpo-concise"));
  assert.ok(pairs.some((pair) => pair.meta.kind === "dpo-faithful"));
  assert.ok(pairs.some((pair) => pair.meta.kind === "dpo-humble"));
  assert.equal(sftToDpoSeed([], { chunks: [] }).length, 0);
  assert.equal(sftToDpoSeed([{ messages: [{ role: "user", content: "" }] }]).length, 0);
});

test("evalLoopContrasts keeps only usable looped rows", () => {
  const report = {
    tuned: {
      results: [
        { id: "1", repetition: true, output: "looped output" },
        { id: "2", repetition: false, output: "clean" },
        { id: "3", repetition: true, output: "no reference" },
      ],
    },
  };
  const prompts = { "1": { reference: "ref", prompt: "prompt", source: "s" }, "2": { reference: "r" } };
  const pairs = evalLoopContrasts(report, prompts);
  assert.equal(pairs.length, 1);
  assert.equal(pairs[0].meta.kind, "dpo-loop");
  assert.equal(pairs[0].chosen, "ref");
});

test("loadDpoPairs reads jsonl and tolerates a missing file", async () => {
  const root = mkdtempSync(join(tmpdir(), "wt-dpo-"));
  try {
    assert.deepEqual(await loadDpoPairs("missing.jsonl", root), []);
    assert.deepEqual(await loadDpoPairs(null, root), []);
    const file = join(root, "pairs.jsonl");
    writeFileSync(file, `${JSON.stringify({ prompt: "p", chosen: "c", rejected: "r" })}\n\n`);
    const pairs = await loadDpoPairs("pairs.jsonl", root);
    assert.equal(pairs.length, 1);
    assert.equal(pairs[0].prompt, "p");
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("qa helpers cover sentence, budget and code-fence edges", () => {
  assert.deepEqual(splitSentences("One. Two! Three?"), ["One.", "Two!", "Three?"]);
  assert.deepEqual(splitSentences(null), []);
  assert.equal(compressAnswer("A first sentence here. " + "Word ".repeat(400), { maxChars: 40, maxSentences: 2 }).length <= 40, true);
  assert.equal(commandDensity(""), 0);
  assert.equal(commandDensity("# Heading\n`run this`\nopen the page"), 1 / 3);

  const doc = [
    "# Install",
    "Run the installer from the terminal on your machine.",
    "```bash",
    "npm install wasmtune --save-dev --registry=$NPM_REGISTRY",
    "```",
    "```console",
    "npm install ignored",
    "```",
    "```",
    "too short",
    "```",
  ].join("\n");
  const examples = extractCodeExamples(doc);
  assert.equal(examples.length, 1);
  assert.match(examples[0].question, /bash code for Install/);

  const prose = [
    "A distinctive prose paragraph that explains the feature in enough detail.",
    "```js",
    "const value = compute(1, 2);",
    "```",
  ].join("\n");
  const fallback = extractCodeExamples(prose);
  assert.equal(fallback.length, 1);
  assert.match(fallback[0].question, /A distinctive prose paragraph/);
});
