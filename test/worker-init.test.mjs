import { test, after } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const dir = mkdtempSync(join(tmpdir(), "worker-init-"));
const fixturePath = join(dir, "transformers-pipeline.mjs");
writeFileSync(
  fixturePath,
  `export async function pipeline(task, model, options) {
     globalThis.__pipelineCalls.push({ task, model, options });
     if (globalThis.__pipelineFail) throw new Error("denied: " + model);
     globalThis.__loadedCount += 1;
     return async (messages) => [{ generated_text: [...messages, { role: "assistant", content: "ok" }] }];
   }
`,
);
const fixtureUrl = pathToFileURL(fixturePath).href;

globalThis.__pipelineCalls = [];
globalThis.__pipelineFail = false;
globalThis.__loadedCount = 0;
globalThis.__engineAtLoad = -1;

const messages = [];
globalThis.self = {
  navigator: {},
  postMessage(m) {
    messages.push(m);
    if (m.type === "engine") globalThis.__engineAtLoad = globalThis.__loadedCount;
  },
};

await import("../src/chat/worker.js");

async function init(overrides = {}) {
  messages.length = 0;
  globalThis.__pipelineCalls.length = 0;
  globalThis.__loadedCount = 0;
  globalThis.__engineAtLoad = -1;
  await globalThis.self.onmessage({
    data: { type: "init", forceHw: true, transformersUrl: fixtureUrl, ...overrides },
  });
  return messages.slice();
}

const byType = (out, type) => out.filter((m) => m.type === type);

after(() => rmSync(dir, { recursive: true, force: true }));

test("a WebLLM id resolves to the allowlist ONNX repo, never the MLC id", async () => {
  globalThis.__pipelineFail = false;
  const out = await init({ model: "SmolLM2-360M-Instruct-q4f16_1-MLC" });
  assert.equal(globalThis.__pipelineCalls.length, 1);
  assert.equal(
    globalThis.__pipelineCalls[0].model,
    "onnx-community/SmolLM2-360M-Instruct-ONNX",
  );
  assert.equal(byType(out, "engine").at(-1)?.name, "Transformers.js");
  assert.ok(byType(out, "status").some((m) => m.text === "ready (ONNX fallback)"));
});

test("a fallback without a manifest dtype asks for a quantized graph, not fp32", async () => {
  globalThis.__pipelineFail = false;
  await init({ model: "SmolLM2-360M-Instruct-q4f16_1-MLC" });
  const options = globalThis.__pipelineCalls[0].options ?? {};
  assert.ok(
    options.dtype === "q8" || options.dtype === "q4f16",
    `expected a quantized dtype, got ${JSON.stringify(options.dtype)}`,
  );
  assert.notEqual(options.dtype, "fp32");
});

test("a manifest dtype still wins over the resolved default", async () => {
  globalThis.__pipelineFail = false;
  await init({ model: "SmolLM2-360M-Instruct-q4f16_1-MLC", onnxDtype: "int8" });
  assert.equal(globalThis.__pipelineCalls[0].options.dtype, "int8");
});

test("ready is reported only after the pipeline has loaded", async () => {
  globalThis.__pipelineFail = false;
  const out = await init({ model: "Qwen3-0.6B-q4f16_1-MLC" });
  assert.equal(globalThis.__engineAtLoad, 1);
  assert.equal(byType(out, "engine").length, 1);
});

test("a failed ONNX load is a fatal loadFailed, never a ready claim", async () => {
  globalThis.__pipelineFail = true;
  const out = await init({ model: "SmolLM2-360M-Instruct-q4f16_1-MLC" });
  assert.equal(byType(out, "engine").length, 0);
  const failed = byType(out, "loadFailed");
  assert.equal(failed.length, 1);
  assert.equal(failed[0].kind, "onnx");
  assert.equal(failed[0].fatal, true);
  assert.match(failed[0].error, /denied/);
});

test("an unknown model with no ONNX build fails instead of loading MLC weights", async () => {
  globalThis.__pipelineFail = false;
  const out = await init({ model: "Mystery-7B-q4f16_1-MLC" });
  assert.equal(globalThis.__pipelineCalls.length, 0);
  assert.equal(byType(out, "engine").length, 0);
  const failed = byType(out, "loadFailed");
  assert.equal(failed.length, 1);
  assert.equal(failed[0].fatal, true);
  assert.match(failed[0].error, /no ONNX build/);
});

test("chat reuses the loaded pipeline instead of rebuilding it", async () => {
  globalThis.__pipelineFail = false;
  await init({ model: "SmolLM2-360M-Instruct-q4f16_1-MLC" });
  messages.length = 0;
  await globalThis.self.onmessage({
    data: { type: "chat", messages: [{ role: "user", content: "hi" }] },
  });
  assert.equal(globalThis.__pipelineCalls.length, 1);
  assert.equal(byType(messages, "done").at(-1)?.full, "ok");
});
