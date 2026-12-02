import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, mkdir, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { scoreRows, splitRows, faithAvg, convRate, buildModelReport } from "../src/eval/rows.mjs";
import { formatEvalTable } from "../src/eval/report.mjs";
import { prepareEvalInputs } from "../src/eval/inputs.mjs";
import { convertModel } from "../src/convert/to_mlc.mjs";
import { ensureRepo, verifyUploaded } from "../src/publish/hub.mjs";
import { groundQuestion, citedSources } from "../src/chat/sitechat-rag.mjs";
import * as configDefaults from "../src/config/defaults.mjs";
import * as configNormalize from "../src/config/normalize.mjs";
import * as configLoad from "../src/config/load.mjs";
import * as configValidate from "../src/config/validate.mjs";
import * as convertTools from "../src/convert/tools.mjs";
import * as convertManifest from "../src/convert/manifest.mjs";
import * as convertMlc from "../src/convert/mlc.mjs";
import * as convertGguf from "../src/convert/gguf.mjs";
import * as manifestIo from "../src/chat/manifest-io.mjs";
import * as ragContext from "../src/chat/rag-context.mjs";
import * as sitechatTemplate from "../src/chat/sitechat-template.mjs";
import * as sitechatText from "../src/chat/sitechat-text.mjs";
import * as markdownRules from "../src/dataset/markdown-rules.mjs";
import * as markdownTables from "../src/dataset/markdown-tables.mjs";
import * as publishGraphs from "../src/publish/graphs.mjs";
import * as publishTokenizer from "../src/publish/tokenizer.mjs";
import * as serveCheck from "../src/serve-check/check.mjs";
import * as serveGguf from "../src/serve-check/gguf.mjs";
import * as serveArtifacts from "../src/serve-check/artifacts.mjs";
import * as judgeRun from "../src/eval/judge-run.mjs";

const BY_ID = {
  "mem-0": { id: "mem-0", prompt: "alpha?", reference: "alpha beta", sourceText: "alpha beta", kind: "fact-qa" },
  "gen-0": { id: "gen-0", prompt: "gamma?", reference: "gamma delta", sourceText: "gamma delta", kind: "qa" },
  "conv-0": { id: "conv-0", prompt: "Hi", reference: "", kind: "conv-greeting" },
};

const ROWS = [
  { id: "mem-0", output: "alpha beta" },
  { id: "gen-0", output: "gamma delta" },
  { id: "conv-0", output: "Hello, ask me about the docs." },
];

describe("eval row summaries", () => {
  it("scores, splits and reports memorization, generalization and conversation rows", () => {
    const scored = scoreRows(ROWS, BY_ID);
    assert.equal(scored.length, 3);
    assert.equal(scored[2].conversePass, true);
    const parts = splitRows(scored);
    assert.equal(parts.mem.length, 1);
    assert.equal(parts.gen.length, 1);
    assert.equal(parts.conv.length, 1);
    assert.equal(faithAvg(scored), 1);
    assert.equal(convRate(scored), 1);
    const report = buildModelReport("m", scored);
    assert.equal(report.model, "m");
    assert.equal(report.memorization.count, 1);
    assert.equal(report.conversation, undefined);
    assert.equal(report.converse.passRate, 1);
    const table = formatEvalTable({ base: report, tuned: report, memDelta: 0, regression: false, judge: null });
    assert.match(table, /base/);
    assert.match(table, /tuned/);
    assert.match(table, /memo-delta=\+0/);
    const judged = formatEvalTable({
      base: report, tuned: null, memDelta: null, regression: false,
      judge: { base: { avg: 3, count: 2 }, tuned: null },
    });
    assert.match(judged, /judge base=3 \(n=2\) tuned=-/);
  });

  it("handles empty subsets without dividing by zero", () => {
    assert.equal(faithAvg([]), null);
    assert.equal(convRate([]), null);
    const table = formatEvalTable({ base: buildModelReport("m", []), tuned: null, memDelta: null, regression: false, judge: null });
    assert.match(table, /no adapters found/);
    const unknown = scoreRows([{ id: "unknown", output: "plain text" }], {});
    assert.equal(unknown.length, 1);
  });
});

describe("site-chat retrieval mirrors", () => {
  it("grounds numbered passages and reports the cited sources", () => {
    assert.equal(groundQuestion("q", []), "q");
    const passages = [
      { title: "Pricing", url: "/pricing", text: "Plans cost money." },
      { url: "/docs", text: "Docs explain things." },
    ];
    assert.match(groundQuestion("q", passages), /\[1\] — Pricing \(\/pricing\)/);
    assert.deepEqual(citedSources("none", []), []);
    assert.deepEqual(citedSources("See [2].", passages), [{ url: "/docs", title: null }]);
    assert.deepEqual(
      citedSources("All of it.", passages),
      [{ url: "/pricing", title: "Pricing" }, { url: "/docs", title: null }],
    );
  });
});

describe("extracted module surfaces", () => {
  it("keeps the config, convert, chat, markdown and serving helpers callable", async () => {
    assert.equal(typeof configDefaults.defaultConfig, "function");
    assert.equal(typeof configNormalize.normalizeConfig, "function");
    assert.equal(typeof configLoad.configFromFlags, "function");
    assert.equal(typeof configValidate.validateConfig, "function");
    assert.equal(typeof convertTools.which, "function");
    assert.equal(typeof convertManifest.buildManifest, "function");
    assert.equal(typeof convertMlc.convertMlc, "function");
    assert.equal(typeof convertGguf.convertGguf, "function");
    assert.equal(manifestIo.resolveManifestUrl("/m.json", "https://x.test/"), "https://x.test/m.json");
    assert.equal(await ragContext.resolveRagContext(null), null);
    assert.match(sitechatTemplate.TEMPLATE, /site-chat|class="log"/);
    assert.equal(sitechatText.stripToolMarkers("<tool>go</tool>hello"), "hello");
    assert.equal(sitechatText.toolCallIn('<tool>go</tool>{"a":1}').name, "go");
    assert.equal(markdownRules.decodeEntities("&amp;"), "&");
    assert.equal(markdownTables.extractTable("<table><tr><th>A</th></tr></table>"), "| A |\n| --- |");
    assert.equal(publishGraphs.DTYPE_SUFFIX.q8, "model_quantized.onnx");
    assert.equal(typeof publishTokenizer.inlineChatTemplate, "function");
    assert.equal(typeof serveCheck.checkServing, "function");
    assert.equal(serveGguf.GGUF_TYPE_BPP[0], 4);
    assert.equal(serveArtifacts.shardSiblings("m-00001-of-00002.gguf").total, "00002");
    assert.equal(typeof judgeRun.runJudge, "function");
  });

  it("covers manifest, markdown and chat text edge branches", async () => {
    assert.equal(convertManifest.chatHints(null), null);
    assert.equal(convertManifest.chatHints("nope"), null);
    assert.deepEqual(convertManifest.chatHints({ temperature: "0.4", templateKwargs: { enable_thinking: false }, topP: "x" }), {
      templateKwargs: { enable_thinking: false },
      temperature: 0.4,
    });
    assert.equal(convertManifest.chatHints({}), null);
    assert.equal(convertManifest.manifestVersion({ artifacts: { mlc: { buildId: "build-1" } } }), "build-1");
    assert.match(convertManifest.manifestVersion({ artifacts: {} }), /^\d{8}T\d{6}$/);
    const pretrained = convertManifest.pretrainedEntry({
      model: "Qwen/Qwen2.5-0.5B-Instruct",
      webllm: "Qwen2.5-0.5B-Instruct-q4f16_1-MLC",
      onnx: "onnx-community/Qwen2.5-0.5B-Instruct",
      requirements: { minDeviceMemoryGB: 2 },
    });
    assert.equal(pretrained.source, "pretrained");
    assert.equal(pretrained.artifacts.webllm, "Qwen2.5-0.5B-Instruct-q4f16_1-MLC");
    assert.equal(pretrained.requirements.minDeviceMemoryGB, 2);
    const bareManifest = convertManifest.buildManifest({ modelId: "m", entry: pretrained, notes: [] });
    assert.equal(bareManifest.dataset, undefined);
    assert.equal(bareManifest.chat, undefined);

    assert.equal(markdownRules.decodeEntities("&#65;"), "A");
    assert.deepEqual(markdownRules.attrs('href="/a" title=\'b\' data-x=3'), {
      href: "/a",
      title: "b",
      "data-x": "3",
    });

    const hidden = sitechatText.stripThinkingInline("before <think>secret");
    assert.equal(hidden.text, "before");
    assert.equal(hidden.stripped, true);
    const marked = sitechatText.stripThinkingInline("answer [Start thinking]hmm[End thinking] done");
    assert.equal(marked.text, "answer  done");
    assert.equal(sitechatText.toolCallIn("<tool>x</tool>{bad}"), null);
    assert.equal(sitechatText.toolCallIn("<tool>a</tool><tool>b</tool>"), null);

    const built = { retrieve: () => [] };
    assert.equal(await ragContext.resolveRagContext(built), built);
    await assert.rejects(ragContext.resolveRagContext({}), /indexUrl/);
  });
});

describe("eval inputs", () => {
  it("builds prompt files from the holdout and SFT artifacts", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "eval-inputs-"));
    const dataDir = path.join(root, "docs");
    const outDir = path.join(root, "out");
    await mkdir(dataDir, { recursive: true });
    await mkdir(outDir, { recursive: true });
    await writeFile(path.join(dataDir, "page.html"), "<h1>Docs</h1><p>Alpha beta gamma delta epsilon zeta.</p>");
    await writeFile(path.join(outDir, "dataset.holdout.json"), JSON.stringify([
      { text: "Alpha beta gamma delta epsilon zeta.", source: "page.html", ordinal: 0 },
    ]));
    const sft = {
      messages: [
        { role: "user", content: "What is alpha?" },
        { role: "assistant", content: "Alpha beta." },
      ],
      meta: { kind: "fact-qa", source: "page.html", ordinal: 0 },
    };
    await writeFile(path.join(outDir, "dataset.sft.jsonl"), JSON.stringify(sft) + "\n");
    const inputs = await prepareEvalInputs(
      { output: { dir: outDir }, dataDir, dataset: { siteName: "Docs" } },
      { cwd: root, maxPrompts: 4 },
    );
    assert.ok(existsSync(inputs.promptsPath));
    assert.equal(inputs.byId["mem-0"].prompt, "What is alpha?");
    assert.equal(inputs.memoPrompts.length, 1);
  });

  it("rejects a missing holdout before doing any work", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "eval-inputs-missing-"));
    await assert.rejects(
      prepareEvalInputs({ output: { dir: path.join(root, "out") }, dataDir: root }, { cwd: root }),
      /no holdout found/,
    );
  });
});

describe("convert skip path", () => {
  it("writes a manifest when no optional converter can run", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "convert-skip-"));
    const webDir = path.join(root, "web");
    const result = await convertModel({
      mergedDir: path.join(root, "missing-merged"),
      webDir,
      modelId: "Qwen/Qwen2.5-0.5B-Instruct",
      source: "pretrained",
      chat: { temperature: 0.2 },
      siteName: "Docs",
    });
    assert.ok(existsSync(result.manifestPath));
    assert.equal(result.entry.artifacts.onnx, undefined);
    assert.equal(result.manifest.dataset.siteName, "Docs");
    assert.equal(result.manifest.chat.temperature, 0.2);
  });
});

describe("publish hub client", () => {
  it("creates a repo and verifies an uploaded file", async () => {
    const realFetch = globalThis.fetch;
    globalThis.fetch = async () => ({
      ok: true,
      status: 200,
      text: async () => "",
      json: async () => [{ path: "onnx/model_q8.onnx", size: 12, lfs: { oid: "abc123" } }],
    });
    try {
      assert.deepEqual(await ensureRepo({ repoId: "org/repo", token: "t" }), { created: true });
      const verified = await verifyUploaded({
        repoId: "org/repo", token: "t", localPath: "model.onnx",
        pathInRepo: "onnx/model_q8.onnx", sha256: "abc123",
      });
      assert.equal(verified.ok, true);
    } finally {
      globalThis.fetch = realFetch;
    }
  });

  it("treats an existing repo as created=false and a missing path as an error", async () => {
    const realFetch = globalThis.fetch;
    globalThis.fetch = async (url) => {
      if (String(url).endsWith("/api/repos/create")) {
        return { ok: false, status: 409, text: async () => "repo already exists" };
      }
      return { ok: true, status: 200, json: async () => [] };
    };
    try {
      assert.deepEqual(await ensureRepo({ repoId: "org/repo", token: "t" }), { created: false });
      await assert.rejects(
        verifyUploaded({ repoId: "org/repo", token: "t", localPath: "x", pathInRepo: "onnx/x.onnx", sha256: "s" }),
        /not present/,
      );
    } finally {
      globalThis.fetch = realFetch;
    }
  });

  it("reports a mismatched oid and a failed create", async () => {
    const realFetch = globalThis.fetch;
    globalThis.fetch = async (url) => {
      if (String(url).endsWith("/api/repos/create")) {
        return { ok: false, status: 500, text: async () => "boom" };
      }
      return { ok: true, status: 200, json: async () => [{ path: "onnx/x.onnx", size: 1, oid: "other" }] };
    };
    try {
      await assert.rejects(ensureRepo({ repoId: "org/repo", token: "t" }), /create repo failed/);
      const checked = await verifyUploaded({
        repoId: "org/repo", token: "t", localPath: "x",
        pathInRepo: "onnx/x.onnx", sha256: "expected",
      });
      assert.equal(checked.ok, false);
      assert.equal(checked.expected, "expected");
    } finally {
      globalThis.fetch = realFetch;
    }
  });
});
