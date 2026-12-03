import { test } from "node:test";
import assert from "node:assert/strict";

import {
  parseSynthOutput,
  parseSynthSpec,
  synthQaForChunk,
  synthQa,
  SYNTH_SYSTEM,
} from "../src/dataset/synth.mjs";

async function withFetch(impl, run) {
  const saved = globalThis.fetch;
  globalThis.fetch = impl;
  try {
    return await run();
  } finally {
    globalThis.fetch = saved;
  }
}

async function withEnv(name, value, run) {
  const saved = process.env[name];
  try {
    if (value === undefined) delete process.env[name];
    else process.env[name] = value;
    return await run();
  } finally {
    if (saved === undefined) delete process.env[name];
    else process.env[name] = saved;
  }
}

const completion = (content) => ({
  ok: true,
  json: async () => ({ choices: [{ message: { content } }] }),
});

test("parseSynthOutput accepts JSON, fenced JSON, prose and Q/A lines", () => {
  assert.deepEqual(parseSynthOutput('[{"q":"q1","a":"a1"},{"q":"q2","a":"a2"}]'), [
    { q: "q1", a: "a1" },
    { q: "q2", a: "a2" },
  ]);
  assert.deepEqual(parseSynthOutput('Here you go:\n```json\n[{"q":"q","a":"a"}]\n```'), [{ q: "q", a: "a" }]);
  assert.deepEqual(parseSynthOutput("Q: what?\nA: that.\nmore detail"), [{ q: "what?", a: "that. more detail" }]);
  assert.deepEqual(parseSynthOutput("Question: why?\nAnswer: because."), [{ q: "why?", a: "because." }]);
  assert.deepEqual(parseSynthOutput(""), []);
  assert.deepEqual(parseSynthOutput("not a pair"), []);
  assert.deepEqual(parseSynthOutput('[{"q":"","a":"x"},{"q":"y","a":"z"}]'), [{ q: "y", a: "z" }]);
});

test("parseSynthSpec validates the provider and model", () => {
  assert.deepEqual(parseSynthSpec("ollama:qwen3"), { provider: "ollama", model: "qwen3" });
  assert.deepEqual(parseSynthSpec("OpenAI:gpt"), { provider: "openai", model: "gpt" });
  assert.throws(() => parseSynthSpec("ollama"), /provider:model/);
  assert.throws(() => parseSynthSpec("bogus:model"), /unknown synth provider/);
  assert.throws(() => parseSynthSpec("ollama:"), /missing model/);
  assert.match(SYNTH_SYSTEM("site", 2), /exactly 3 objects/);
});

test("synthQaForChunk routes providers and surfaces failures", async () => {
  await assert.rejects(
    synthQaForChunk("chunk", { provider: "openai", model: "gpt", siteName: "site" }),
    /OPENAI_API_KEY/,
  );
  await assert.rejects(
    synthQaForChunk("chunk", { provider: "mlx", model: "m", siteName: "site" }),
    /needs a venv python/,
  );
  await assert.rejects(
    synthQaForChunk("chunk", { provider: "bogus", model: "m", siteName: "site" }),
    /unknown synth provider/,
  );

  const seen = [];
  const pairs = await withFetch(
    async (url, options) => {
      seen.push([url, JSON.parse(options.body)]);
      return completion('[{"q":"q","a":"a"}]');
    },
    () => synthQaForChunk("chunk text", { provider: "ollama", model: "qwen", siteName: "site" }),
  );
  assert.deepEqual(pairs, [{ q: "q", a: "a" }]);
  assert.equal(seen[0][0], "http://localhost:11434/v1/chat/completions");
  assert.equal(seen[0][1].model, "qwen");

  await assert.rejects(
    withFetch(async () => ({ ok: false, status: 503, text: async () => "nope" }), () =>
      synthQaForChunk("chunk", { provider: "ollama", model: "m", siteName: "site" }),
    ),
    /synth request failed: 503/,
  );

  const keyed = await withEnv("OPENAI_API_KEY", "secret", () =>
    withFetch(
      async (url, options) => {
        assert.equal(options.headers.authorization, "Bearer secret");
        return completion('[{"q":"q","a":"a"}]');
      },
      () => synthQaForChunk("chunk", { provider: "openai", model: "gpt", siteName: "site" }),
    ),
  );
  assert.equal(keyed.length, 1);
});

test("synthQa deduplicates across chunks and reports progress", async () => {
  const chunks = [
    { source: "a.md", ordinal: 0, text: "x".repeat(500) },
    { source: "b.md", ordinal: 0, text: "y".repeat(500) },
    { source: "c.md", ordinal: 0, text: "short" },
  ];
  const progress = [];
  let calls = 0;
  const pairs = await withFetch(
    async () => {
      calls += 1;
      if (calls === 2) throw new Error("network down");
      return completion('[{"q":"same question","a":"answer"}]');
    },
    () =>
      synthQa(chunks, {
        spec: "ollama:qwen",
        siteName: "site",
        maxChunks: 2,
        pairsPerChunk: 1,
        onProgress: (event) => progress.push(event),
      }),
  );
  assert.equal(calls, 2);
  assert.equal(pairs.length, 1);
  assert.equal(pairs[0].meta.kind, "synth-qa");
  assert.equal(pairs[0].meta.source, "a.md");
  assert.ok(progress.some((event) => event.error === "network down"));
  assert.ok(progress.some((event) => typeof event.pairs === "number"));
});
