import { test } from "node:test";
import assert from "node:assert/strict";

import { onnxDtypeFor, onnxRepoFor } from "../src/models.mjs";

test("a WebLLM id maps to the allowlist ONNX repo", () => {
  assert.equal(
    onnxRepoFor("SmolLM2-360M-Instruct-q4f16_1-MLC"),
    "onnx-community/SmolLM2-360M-Instruct-ONNX",
  );
  assert.equal(onnxRepoFor("Qwen3-0.6B-q4f16_1-MLC"), "onnx-community/Qwen3-0.6B-ONNX");
});

test("a Hugging Face id maps to the same ONNX repo", () => {
  assert.equal(
    onnxRepoFor("HuggingFaceTB/SmolLM2-360M-Instruct"),
    "onnx-community/SmolLM2-360M-Instruct-ONNX",
  );
});

test("a model with no ONNX build resolves to null", () => {
  assert.equal(onnxRepoFor("nobody/Not-A-Model"), null);
  assert.equal(onnxRepoFor(null), null);
  assert.equal(onnxDtypeFor("nobody/Not-A-Model"), null);
});

test("WebGPU asks for a q4f16 graph", () => {
  assert.equal(onnxDtypeFor("SmolLM2-360M-Instruct-q4f16_1-MLC", { webgpu: true }), "q4f16");
});

test("no WebGPU asks for a q8 graph, never fp32", () => {
  const dtype = onnxDtypeFor("SmolLM2-360M-Instruct-q4f16_1-MLC", { webgpu: false });
  assert.equal(dtype, "q8");
  assert.notEqual(dtype, "fp32");
});

test("the default argument is the CPU path", () => {
  assert.equal(onnxDtypeFor("Qwen3-0.6B-q4f16_1-MLC"), "q8");
});

test("an explicit per-model dtype wins over the fallback", () => {
  assert.equal(onnxDtypeFor("HuggingFaceTB/SmolLM2-360M-Instruct", { webgpu: true }), "q4f16");
  assert.equal(onnxDtypeFor("HuggingFaceTB/SmolLM2-360M-Instruct", { webgpu: false }), "q8");
});
