// wasmtune — chat WebWorker: WebLLM primary, Transformers.js + wllama fallback.
// Peer deps (@mlc-ai/web-llm, @huggingface/transformers, wllama) are loaded
// lazily at runtime so `npm i wasmtune` stays dependency-free.

import { resolveChatOptions, defaultSystemPrompt, toWebLlmRequest, toWllamaRequest } from "./options.mjs";
import { createLoopGuard, truncateAtLoop, stripThinkingBlocks } from "./guard.mjs";
import { ggufUrl } from "./fallback.mjs";
import { detectHardware, fitRequirements } from "./hardware.mjs";
import { onnxDtypeFor, onnxRepoFor, requirementsFor } from "../models.mjs";

// Final text for history + done display: loop-truncated, thinking-stripped,
// thinking-leak flagged (eval + debugging signal).
function finalize(text) {
  const cut = truncateAtLoop(text);
  const { text: clean, stripped } = stripThinkingBlocks(cut);
  return { full: clean, thoughtOutLoud: stripped };
}

let engine = null;
let engineKind = "none";
let chatOpts = null;
// transformers.js resolves onnx/model_<dtype>.onnx and the published tier says
// which dtype it uploaded, so carry it from the manifest through to the load.
let onnxDtypeResolved = null;
let onnxRevisionResolved = null;
// Optional URL for transformers.js. Bundling it inlines onnxruntime-web's wasm
// (the worker chunk hit 72 MB), so a static host passes a CDN or self-hosted
// URL instead; consumers with a bundler leave it null and the bare specifier is
// resolved by their build, as before.
let transformersUrlResolved = null;

// Bare specifier by default (bundler users); an absolute URL when a host
// supplied one. @vite-ignore keeps the bundler from trying to inline the URL.
async function loadTransformers() {
  const spec = transformersUrlResolved ?? "@huggingface/transformers";
  return import(/* @vite-ignore */ spec);
}

self.onmessage = async (e) => {
  const msg = e.data || {};
  if (msg.type === "init") return init(msg);
  if (msg.type === "chat") return chat(msg);
};

let strictArtifacts = false;

async function init({ model, appConfig, modelId, gguf, onnx = null, onnxDtype = null, onnxRevision = null, transformersUrl = null, wasmUrl, chatOpts: opts, strictArtifacts: strict, entryId = null, requirements = null, forceHw = false }) {
  chatOpts = resolveChatOptions(opts);
  strictArtifacts = !!strict;
  onnxDtypeResolved = onnxDtype;
  // Pins the model's cache key. transformers.js caches "<repo>/<path>@<rev>";
  // with no revision it caches by path, so a re-published model at the same path
  // is served from cache to every returning visitor.
  onnxRevisionResolved = onnxRevision;
  transformersUrlResolved = transformersUrl;
  try {
    // Hardware gate: refuse tiers this device can't run. mountAssistant
    // already picks a fitting tier, but standalone <site-chat> usage and
    // manifest edits after mount land here. "Try anyway" sets forceHw.
    if (!forceHw) {
      const req = requirements ?? requirementsFor(entryId) ?? requirementsFor(model);
      if (req) {
        const hw = await detectHardware(self);
        const fit = fitRequirements(req, hw);
        if (!fit.ok) {
          post({
            type: "hwMismatch",
            reasons: fit.reasons,
            required: req,
            detected: {
              budgetGB: fit.budget, webgpu: !!hw.webgpu, deviceMemoryGB: hw.deviceMemoryGB,
              cores: hw.cores, mobile: hw.mobile, adapter: hw.adapter,
            },
          });
          post({ type: "status", text: "hardware below model requirements — see banner above" });
          return;
        }
      }
    }
    post({ type: "status", text: "checking WebGPU…" });
    const hasGpu = await hasWebGPU();
    if (hasGpu && (model || appConfig)) {
      try {
        const { CreateMLCEngine } = await import("@mlc-ai/web-llm");
        // Custom fine-tuned build: caller passes the MLC appConfig
        // ({ model_list: [{ model: <config-url>, model_lib: <lib-url> }] })
        // plus the model id to load. Otherwise `model` is a prebuilt id.
        const target = modelId ?? model;
        const opts = {
          initProgressCallback: (p) => post({ type: "status", text: p.text ?? "loading…" }),
          ...(appConfig ? { appConfig } : {}),
        };
        post({ type: "status", text: `loading ${target} (WebGPU, first run downloads once)…` });
        engine = await CreateMLCEngine(target, opts);
        engineKind = "webllm";
        post({ type: "engine", name: "WebLLM · WebGPU" });
        post({ type: "status", text: "ready (local, private)" });
        return;
      } catch (err) {
        // Distinct loadFailed (kept alongside the soft status line): lets
        // the host show a blocking banner instead of silently degrading.
        // Only for custom builds (appConfig); a plain prebuilt id IS the
        // fallback, so its failure stays soft. Fall-through preserved
        // unless strictArtifacts was requested.
        if (appConfig) {
          post({ type: "loadFailed", kind: "mlc", error: String(err?.message ?? err) });
          if (strictArtifacts) {
            post({ type: "status", text: "site model failed — see banner above" });
            return;
          }
        }
        post({ type: "status", text: `WebLLM unavailable (${err.message}), trying fallback…` });
      }
    }
    // wllama GGUF fallback (runs fine-tuned GGUFs, incl. architectures
    // WebLLM can't compile). The URL is content-hashed by `finetune
    // convert`, so browser caches can never serve stale weights.
    // Explicit `gguf` param (manifest artifact or URL); never sniffed
    // from `model` so existing callers are unaffected.
    //
    // Named ggufTarget, not gguf: `const gguf = ggufUrl(gguf)` shadows the
    // parameter with a binding declared in the same scope, so the initializer
    // reads it before initialization and throws
    //   ReferenceError: Cannot access 'gguf' before initialization
    // every single time this line ran. It was invisible only because the WebLLM
    // branch returns early on success — so it broke *every* non-WebLLM path:
    // GGUF, ONNX, and any browser where WebLLM fails to initialise.
    const ggufTarget = ggufUrl(gguf);
    if (ggufTarget) {
      try {
        const { Wllama } = await import("@wllama/wllama");
        const wasm = wasmUrl
          ?? (await import("@wllama/wllama/esm/wasm/wllama.wasm?url")).default;
        const inst = new Wllama({ default: wasm });
        await inst.loadModelFromUrl(ggufTarget, {
          n_threads: 4,
          n_gpu_layers: 99,
          progressCallback: ({ loaded, total }) => {
            if (total) post({ type: "status", text: `downloading site model… ${Math.round((loaded / total) * 100)}%` });
          },
        });
        engine = { __kind: "wllama", __inst: inst };
        engineKind = "wllama";
        post({ type: "engine", name: "wllama · GGUF" });
        post({ type: "status", text: "ready (local, private)" });
        return;
      } catch (err) {
        post({ type: "loadFailed", kind: "gguf", url: ggufTarget, error: String(err?.message ?? err) });
        if (strictArtifacts) {
          post({ type: "status", text: "site model failed — see banner above" });
          return;
        }
        post({ type: "status", text: `wllama unavailable (${err.message}), trying fallback…` });
      }
    }
    // Transformers.js ONNX fallback
    const onnxTarget = onnx ?? onnxRepoFor(modelId ?? model);
    if (onnxTarget && !onnxDtypeResolved) {
      onnxDtypeResolved = onnxDtypeFor(modelId ?? model, { webgpu: hasGpu });
    }
    let onnxFailure = null;
    if (onnxTarget) {
      try {
        post({ type: "status", text: `loading ${onnxTarget} (ONNX, first run downloads once)…` });
        const { pipeline } = await loadTransformers();
        engine = await pipeline("text-generation", onnxTarget, {
          ...(onnxDtypeResolved ? { dtype: onnxDtypeResolved } : {}),
          ...(onnxRevisionResolved ? { revision: onnxRevisionResolved } : {}),
        });
        engineKind = "transformers";
        post({ type: "engine", name: "Transformers.js" });
        post({ type: "status", text: "ready (ONNX fallback)" });
        return;
      } catch (err) {
        engine = null;
        engineKind = "none";
        onnxFailure = { kind: "onnx", url: onnxTarget, error: String(err?.message ?? err) };
        if (strictArtifacts) {
          post({ type: "loadFailed", ...onnxFailure });
          post({ type: "status", text: "site model failed — see banner above" });
          return;
        }
        post({ type: "status", text: `onnx unavailable (${err.message})` });
      }
    }
    engineKind = "none";
    post({
      type: "loadFailed",
      kind: "onnx",
      ...(onnxFailure?.url ? { url: onnxFailure.url } : {}),
      error: onnxFailure?.error ?? "no ONNX build is known for this model",
      fatal: true,
    });
    post({ type: "status", text: "no local engine (install @mlc-ai/web-llm for WebGPU chat)" });
  } catch (err) {
    post({ type: "error", message: String(err.message ?? err), stack: String(err.stack ?? "") });
  }
}

function withSystemPrompt(messages, siteName) {
  if (messages.some((m) => m.role === "system")) return messages;
  const prompt = chatOpts?.systemPrompt ?? defaultSystemPrompt(siteName);
  return [{ role: "system", content: prompt }, ...messages];
}

async function chat({ messages, model, cloudUrl, chatOpts: opts, siteName }) {
  if (opts) chatOpts = resolveChatOptions(opts);
  if (!chatOpts) chatOpts = resolveChatOptions();
  const withSystem = withSystemPrompt(messages, siteName);
  try {
    if (engineKind === "webllm" && engine) {
      const stream = await engine.chat.completions.create(toWebLlmRequest(withSystem, chatOpts));
      let full = "";
      const guard = createLoopGuard();
      for await (const chunk of stream) {
        const t = chunk.choices?.[0]?.delta?.content ?? "";
        if (t) {
          full += t;
          const g = guard.feed(t);
          if (g.tripped) {
            post({ type: "retract", text: g.text, fallback: g.fallback });
            post({ type: "done", full: g.text, looped: true });
            return;
          }
          post({ type: "token", text: t });
        }
      }
      post({ type: "done", ...finalize(full) });
      return;
    }
    if (engineKind === "wllama" && engine?.__inst) {
      // wllama streams cumulative text via onNewToken; the loop guard
      // watches the stream and retracts on trip (same UX as WebLLM path).
      // Post-trip tokens are swallowed (no throw: abort semantics inside
      // the callback are backend-specific and unreliable).
      const guard = createLoopGuard();
      let posted = 0;
      let tripped = false;
      const res = await engine.__inst.createChatCompletion(
        toWllamaRequest(withSystem, chatOpts),
        {
          onNewToken: (_token, _piece, currentText) => {
            if (tripped) return;
            const g = guard.feed(currentText.slice(posted));
            if (g.tripped) {
              tripped = true;
              post({ type: "retract", text: g.text, fallback: g.fallback });
              post({ type: "done", full: g.text, looped: true });
              return;
            }
            post({ type: "token", text: currentText.slice(posted) });
            posted = currentText.length;
          },
        },
      );
      if (tripped) return;
      const text = res?.choices?.[0]?.message?.content ?? "";
      post({ type: "done", ...finalize(text) });
      return;
    }
    if (engineKind === "transformers" && engine) {
      const gen = engine;
      // Pass the messages through as messages, not as newline-joined text.
      // transformers.js applies the tokenizer's chat template for a
      // ChatCompletionInput, which is what an instruct model was trained on.
      // Joining the raw contents instead makes the model treat the system
      // prompt as user text and continue it, so it echoed the prompt back
      // verbatim before answering — and then answered from its own guess.
      const out = await gen(withSystem, {
        max_new_tokens: chatOpts.maxTokens,
        temperature: chatOpts.temperature,
        top_p: chatOpts.topP,
        repetition_penalty: chatOpts.repetitionPenalty,
      });
      // transformers.js returns the whole conversation for a messages input
      // (generated_text is a [{role, content}] array), and a plain string for
      // a prompt input. Take the final assistant turn either way.
      const g = out?.[0]?.generated_text;
      const text = Array.isArray(g)
        ? String(g.filter((m) => m?.role === "assistant").at(-1)?.content ?? "")
        : String(g ?? "");
      // Non-streaming path: truncate at loop onset if one formed.
      const fin = finalize(text);
      post({ type: "token", text: fin.full });
      post({ type: "done", ...fin });
      return;
    }
    if (cloudUrl) {
      const res = await fetch(cloudUrl, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ messages: withSystem, model }),
      });
      const data = await res.json();
      const text = data.reply ?? data.text ?? JSON.stringify(data);
      const fin = finalize(text);
      post({ type: "token", text: fin.full });
      post({ type: "done", ...fin });
      return;
    }
    post({
      type: "error",
      message: "no local model loaded",
      fallback: "Chat model is not available in this browser yet. An admin needs to run `wasmtune convert` and serve the model files.",
    });
  } catch (err) {
    post({ type: "error", message: String(err.message ?? err), stack: String(err.stack ?? "") });
  }
}

async function hasWebGPU() {
  try {
    if (!self.navigator?.gpu) return false;
    return !!(await self.navigator.gpu.requestAdapter());
  } catch {
    return false;
  }
}

function post(m) {
  self.postMessage(m);
}
