import { test } from "node:test";
import assert from "node:assert/strict";

import * as api from "../src/index.mjs";
import * as chat from "../src/chat/index.mjs";
import {
  detectCapabilities,
  ggufUrl,
  hasWebGPU,
  pickArtifact,
  pickArtifactForEntry,
} from "../src/chat/fallback.mjs";

test("the Node and chat entry points export the documented surface", () => {
  for (const name of [
    "loadConfig",
    "normalizeConfig",
    "validateConfig",
    "defaultConfig",
    "configModels",
    "buildDataset",
    "resolveBackend",
    "detectPlatform",
    "convertModel",
    "pretrainedEntry",
    "writeModelsManifest",
    "checkServing",
    "serve",
  ]) {
    assert.equal(typeof api[name], "function", name);
  }
  assert.ok(Array.isArray(api.ALLOWLIST));
  assert.equal(typeof api.lookupModel, "function");
  for (const name of [
    "defineSiteChat",
    "mountAssistant",
    "fetchManifest",
    "planFromManifest",
    "detectCapabilities",
    "hasWebGPU",
    "pickArtifact",
    "pickArtifactForEntry",
    "detectHardware",
    "memoryBudgetGB",
    "manifestEntries",
    "pickModel",
    "smallerEntries",
    "resolveChatOptions",
    "createLoopGuard",
  ]) {
    assert.equal(typeof chat[name], "function", name);
  }
});

test("pickArtifactForEntry follows the WebGPU and CPU preference order", () => {
  const all = { artifacts: { mlc: "m", webllm: "w", gguf: "g", onnx: "o" } };
  assert.equal(pickArtifactForEntry(all, { webgpu: true }).kind, "webllm");
  assert.equal(pickArtifactForEntry({ artifacts: { mlc: "m" } }, { webgpu: true }).kind, "webllm");
  assert.equal(pickArtifactForEntry({ artifacts: { webllm: "w" } }, { webgpu: true }).kind, "webllm-prebuilt");
  assert.equal(pickArtifactForEntry({ artifacts: { gguf: "g" } }, { webgpu: true }).kind, "wllama");
  assert.equal(pickArtifactForEntry({ artifacts: { onnx: "o" } }, { webgpu: true }).kind, "transformers");
  assert.equal(pickArtifactForEntry({ artifacts: {} }, { webgpu: true }).kind, "none");
  assert.equal(pickArtifactForEntry(all, { webgpu: false }).kind, "transformers");
  assert.equal(pickArtifactForEntry({ artifacts: { gguf: "g" } }, { webgpu: false }).kind, "wllama");
  assert.equal(pickArtifactForEntry({ artifacts: {} }, { webgpu: false }).kind, "none");

  assert.deepEqual(pickArtifact({ models: [all] }, { webgpu: true }), { kind: "webllm", ref: "m" });
  assert.equal(pickArtifact({}, { webgpu: false }).kind, "none");

  assert.equal(ggufUrl("path"), "path");
  assert.equal(ggufUrl({ url: "u" }), "u");
  assert.equal(ggufUrl({}), null);
  assert.equal(ggufUrl(null), null);
});

test("hasWebGPU and detectCapabilities read the browser scope", async () => {
  assert.equal(await hasWebGPU(), false);

  const savedNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const savedIsolated = Object.getOwnPropertyDescriptor(globalThis, "crossOriginIsolated");
  try {
    Object.defineProperty(globalThis, "navigator", {
      configurable: true,
      value: { userAgent: "test-agent", gpu: { requestAdapter: async () => ({}) } },
    });
    Object.defineProperty(globalThis, "crossOriginIsolated", { configurable: true, value: true });
    assert.equal(await hasWebGPU(), true);
    const capabilities = await detectCapabilities();
    assert.equal(capabilities.webgpu, true);
    assert.equal(capabilities.recommended, "webllm");
    assert.equal(capabilities.userAgent, "test-agent");
    assert.equal(capabilities.crossOriginIsolated, true);

    Object.defineProperty(globalThis, "navigator", {
      configurable: true,
      value: {
        userAgent: "no-gpu",
        gpu: {
          requestAdapter: async () => {
            throw new Error("denied");
          },
        },
      },
    });
    assert.equal(await hasWebGPU(), false);
  } finally {
    if (savedNavigator === undefined) delete globalThis.navigator;
    else Object.defineProperty(globalThis, "navigator", savedNavigator);
    if (savedIsolated === undefined) delete globalThis.crossOriginIsolated;
    else Object.defineProperty(globalThis, "crossOriginIsolated", savedIsolated);
  }
});
