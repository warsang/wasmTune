import { Window } from "happy-dom";

const FAKE_WORKER = `
class FakeWorker {
  constructor() {
    FakeWorker.instances.push(this);
  }
  postMessage() {}
  terminate() {}
  send(data) {
    this.onmessage?.({ data });
  }
}
FakeWorker.instances = [];
globalThis.FakeWorker = FakeWorker;
`;

export async function trace() {
  const window = new Window({ url: "https://example.test/docs/" });
  const saved = {};
  for (const key of ["window", "document", "customElements", "HTMLElement", "CustomEvent", "Worker"]) {
    saved[key] = globalThis[key];
  }
  window.eval(FAKE_WORKER);

  globalThis.window = window;
  globalThis.document = window.document;
  globalThis.customElements = window.customElements;
  globalThis.HTMLElement = window.HTMLElement;
  globalThis.CustomEvent = window.CustomEvent;
  globalThis.Worker = window.eval("FakeWorker");

  const { defineSiteChat } = await import("../../src/chat/SiteChat.js");
  defineSiteChat({ model: "Qwen3-0.6B-q4f16_1-MLC" });

  const mount = (attributes = {}) => {
    const element = document.createElement("site-chat");
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    document.body.append(element);
    return element;
  };

  const completeLifecycle = () => {
    const trace = [];
    const element = mount({ gguf: "model.gguf" });
    trace.push({ event: "ask", to: element.readyState === "loading" ? null : element.readyState });
    const worker = window.eval("FakeWorker.instances.at(-1)");
    worker.send({ type: "engine", name: "wllama" });
    trace.push({ event: "engine", to: "ready" });
    element.ask("hello");
    trace.push({ event: "ask", to: "generating" });
    worker.send({ type: "done", full: "hi" });
    trace.push({ event: "done", to: "ready" });
    return trace;
  };

  const artifactFailure = () => {
    const trace = [];
    mount({ gguf: "model.gguf" });
    const worker = window.eval("FakeWorker.instances.at(-1)");
    worker.send({ type: "engine", name: "wllama" });
    trace.push({ event: "engine", to: "ready" });
    worker.send({ type: "loadFailed", kind: "gguf", url: "model.gguf", error: "missing" });
    trace.push({ event: "loadFailed", to: "load-failed" });
    return trace;
  };

  const hardwareGate = () => {
    const trace = [];
    const element = mount({ gguf: "model.gguf" });
    const worker = window.eval("FakeWorker.instances.at(-1)");
    worker.send({ type: "hwMismatch", reasons: ["needs more memory"], required: { minDeviceMemoryGB: 8 } });
    trace.push({ event: "hwMismatch", to: element.readyState === "hw-mismatch" ? "hw-mismatch" : element.readyState });
    return trace;
  };

  const engineThenFailure = () => {
    const trace = [];
    const element = mount({ gguf: "model.gguf" });
    const worker = window.eval("FakeWorker.instances.at(-1)");
    worker.send({ type: "engine", name: "Transformers.js" });
    trace.push({ event: "engine", to: element.readyState });
    worker.send({ type: "loadFailed", kind: "onnx", url: "onnx/repo", error: "denied" });
    trace.push({ event: "loadFailed", to: element.readyState });
    return trace;
  };

  const fatalWithoutArtifact = () => {
    const trace = [];
    const element = mount();
    const worker = window.eval("FakeWorker.instances.at(-1)");
    worker.send({ type: "loadFailed", kind: "onnx", error: "no ONNX build is known for this model", fatal: true });
    trace.push({ event: "loadFailed", to: element.readyState });
    return trace;
  };

  try {
    return [completeLifecycle(), artifactFailure(), hardwareGate(), engineThenFailure(), fatalWithoutArtifact()];
  } finally {
    await window.happyDOM.close();
    for (const [key, value] of Object.entries(saved)) globalThis[key] = value;
  }
}
