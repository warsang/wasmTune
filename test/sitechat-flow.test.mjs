import { test, beforeEach, afterEach } from "node:test";
import assert from "node:assert/strict";
import { Window } from "happy-dom";

import { defineSiteChat } from "../src/chat/SiteChat.js";

class FakeWorker {
  static instances = [];

  constructor(url, options) {
    this.url = url;
    this.options = options;
    this.messages = [];
    this.terminated = false;
    FakeWorker.instances.push(this);
  }

  postMessage(message) {
    this.messages.push(message);
  }

  terminate() {
    this.terminated = true;
  }

  send(data) {
    this.onmessage?.({ data });
  }
}

let window;
const previous = {};

beforeEach(async () => {
  window = new Window({ url: "https://x.test/docs/" });
  for (const key of ["window", "document", "customElements", "HTMLElement", "CustomEvent", "Worker"]) {
    previous[key] = globalThis[key];
    globalThis[key] = key === "Worker" ? FakeWorker : window[key];
  }
  FakeWorker.instances.length = 0;
  await window.happyDOM.waitUntilComplete();
});

afterEach(async () => {
  for (const key of Object.keys(previous)) globalThis[key] = previous[key];
  await window.happyDOM.close();
});

function mount(attributes = {}, properties = {}) {
  defineSiteChat({ model: "Qwen3-0.6B-q4f16_1-MLC" });
  const element = document.createElement("site-chat");
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  Object.assign(element, properties);
  document.body.append(element);
  return element;
}

test("connectedCallback spawns the worker and forwards the init payload", () => {
  const element = mount({ model: "m", gguf: "g.gguf", "onnx-dtype": "q4" });
  const worker = FakeWorker.instances.at(-1);
  assert.ok(worker);
  assert.equal(worker.options.type, "module");
  assert.equal(worker.messages[0].type, "init");
  assert.equal(worker.messages[0].model, "m");
  assert.equal(worker.messages[0].gguf, "g.gguf");
  assert.equal(worker.messages[0].onnxDtype, "q4");
  assert.equal(worker.messages[0].strictArtifacts, true);
  assert.equal(element.readyState, "loading");
});

test("worker messages drive status, engine, tokens, done and errors", () => {
  const element = mount({ gguf: "g.gguf" });
  const worker = FakeWorker.instances.at(-1);
  const ready = [];
  const failures = [];
  element.addEventListener("site-chat-ready", (event) => ready.push(event.detail.engine));
  element.addEventListener("site-chat-error", (event) => failures.push(event.detail.message));

  worker.send({ type: "status", text: "booting" });
  assert.equal(element.shadowRoot.querySelector(".status").textContent, "booting");

  worker.send({ type: "engine", name: "webllm" });
  assert.equal(element.shadowRoot.querySelector(".engine").textContent, "webllm");
  assert.deepEqual(ready, ["webllm"]);
  assert.equal(element.readyState, "ready");

  element.ask("hello");
  assert.equal(worker.messages.at(-1).type, "chat");
  assert.deepEqual(worker.messages.at(-1).messages.at(-1), { role: "user", content: "hello" });

  worker.send({ type: "token", text: "Hel" });
  assert.match(element.shadowRoot.querySelector(".log").textContent, /Hel/);
  worker.send({ type: "done", full: "Hello" });

  worker.send({ type: "error", message: "boom", fallback: "sorry" });
  assert.equal(element.shadowRoot.querySelector(".status").textContent, "boom");
  assert.deepEqual(failures, ["boom"]);
  assert.match(element.shadowRoot.querySelector(".log").textContent, /sorry/);
});

test("a loop retraction replaces the streamed bubble", () => {
  const element = mount();
  const worker = FakeWorker.instances.at(-1);
  element.ask("hi");
  worker.send({ type: "token", text: "partial spiral" });
  worker.send({ type: "retract", text: "clean", fallback: "stopped" });
  assert.match(element.shadowRoot.querySelector(".log").textContent, /clean/);
  assert.match(element.shadowRoot.querySelector(".log").textContent, /stopped/);
});

test("an artifact failure blocks the tier and can be dismissed", () => {
  const element = mount({ gguf: "g.gguf" });
  const worker = FakeWorker.instances.at(-1);
  const failures = [];
  element.addEventListener("site-chat-load-failed", (event) => failures.push(event.detail));
  worker.send({ type: "loadFailed", kind: "gguf", url: "u", error: "missing" });
  assert.equal(element.readyState, "load-failed");
  assert.equal(failures.length, 1);
  assert.equal(element.shadowRoot.querySelector('[data-load-error="1"]') !== null, true);
  element._dismissLoadError();
  assert.equal(element.shadowRoot.querySelector('[data-load-error="1"]'), null);
});

test("a fatal engine failure blocks even without a site artifact", () => {
  const element = mount({ model: "Qwen3-0.6B-q4f16_1-MLC" });
  const worker = FakeWorker.instances.at(-1);
  const failures = [];
  element.addEventListener("site-chat-load-failed", (event) => failures.push(event.detail));
  worker.send({ type: "loadFailed", kind: "onnx", error: "no ONNX build", fatal: true });
  assert.equal(element.readyState, "load-failed");
  assert.equal(failures.length, 1);
  assert.equal(failures[0].fatal, true);
  assert.match(element.shadowRoot.querySelector(".log").textContent, /Chat model failed to load/);
});

test("a fatal engine failure yields to a configured cloud fallback", () => {
  const element = mount({ model: "Qwen3-0.6B-q4f16_1-MLC" }, { cloudUrl: "https://example.test/chat" });
  const worker = FakeWorker.instances.at(-1);
  worker.send({ type: "loadFailed", kind: "onnx", error: "no ONNX build", fatal: true });
  assert.equal(element.readyState, "ready");
  assert.match(element.shadowRoot.querySelector(".engine").textContent, /cloud/);
});

test("a hardware mismatch shows the gate and can be dismissed", () => {
  const element = mount();
  const worker = FakeWorker.instances.at(-1);
  worker.send({
    type: "hwMismatch",
    reasons: ["needs more memory"],
    required: { minDeviceMemoryGB: 8 },
    detected: { deviceMemoryGB: 2 },
  });
  assert.equal(element.readyState, "hw-mismatch");
  assert.match(element.shadowRoot.querySelector(".log").textContent, /needs more memory/);
  element._dismissHwError();
});

test("a pre-connect hardware mismatch skips the worker", () => {
  const element = mount({}, {
    hwMismatch: { reasons: ["too weak"], required: null, detected: null },
    forceTier: { id: "small" },
    smallerTiers: [{ entryId: "tiny" }],
    siteName: "Docs",
    baseModel: "base/model",
    chatOptsPatch: { temperature: 0.2 },
  });
  assert.equal(FakeWorker.instances.length, 0);
  assert.equal(element.readyState, "hw-mismatch");
});

test("a missing Worker implementation reports the failure instead of throwing", () => {
  const element = mount();
  const worker = FakeWorker.instances.at(-1);
  worker.terminate();
  assert.equal(worker.terminated, true);
  const saved = globalThis.Worker;
  globalThis.Worker = class {
    constructor() {
      throw new Error("no workers here");
    }
  };
  try {
    element._spawnWorker();
    assert.match(element.shadowRoot.querySelector(".status").textContent, /chat unavailable: no workers here/);
  } finally {
    globalThis.Worker = saved;
  }
});
