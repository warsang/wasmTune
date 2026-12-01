import { test } from "node:test";
import assert from "node:assert/strict";

import {
  parseJudgeSpec,
  parseJudgeScore,
  judgeOne,
  judgeRows,
} from "../src/eval/judge.mjs";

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

test("parseJudgeSpec and parseJudgeScore are total over their inputs", () => {
  assert.deepEqual(parseJudgeSpec("ollama:qwen"), { provider: "ollama", model: "qwen" });
  assert.deepEqual(parseJudgeSpec("OpenAI:gpt"), { provider: "openai", model: "gpt" });
  assert.throws(() => parseJudgeSpec("ollama"), /provider:model/);
  assert.throws(() => parseJudgeSpec("mlx:m"), /openai\|ollama/);
  assert.throws(() => parseJudgeSpec("ollama:"), /missing model/);
  assert.equal(parseJudgeScore("2"), 2);
  assert.equal(parseJudgeScore("grade: 1"), 1);
  assert.equal(parseJudgeScore("wrong"), null);
  assert.equal(parseJudgeScore(""), null);
});

test("judgeOne posts the prompt and parses the digit", async () => {
  let body = null;
  const score = await withFetch(
    async (url, options) => {
      assert.equal(url, "http://localhost:11434/v1/chat/completions");
      body = JSON.parse(options.body);
      return completion("2");
    },
    () => judgeOne({ prompt: "p", reference: "r", output: "o", provider: "ollama", model: "qwen" }),
  );
  assert.equal(score, 2);
  assert.match(body.messages[1].content, /Reference answer: r/);

  await assert.rejects(
    withFetch(async () => ({ ok: false, status: 500 }), () =>
      judgeOne({ prompt: "p", reference: "r", output: "o", provider: "ollama", model: "qwen" }),
    ),
    /judge request failed: 500/,
  );

  await withEnv("OPENAI_API_KEY", undefined, async () => {
    await assert.rejects(
      judgeOne({ prompt: "p", reference: "r", output: "o", provider: "openai", model: "gpt" }),
      /OPENAI_API_KEY/,
    );
  });

  await withEnv("OPENAI_API_KEY", "secret", () =>
    withFetch(
      async (url, options) => {
        assert.equal(options.headers.authorization, "Bearer secret");
        assert.equal(url, "https://api.openai.com/v1/chat/completions");
        return completion("0");
      },
      () => judgeOne({ prompt: "p", reference: "r", output: "o", provider: "openai", model: "gpt" }),
    ),
  );
});

test("judgeRows scores what it can and records per-row failures", async () => {
  const rows = [
    { id: "a", prompt: "p", reference: "r", output: "o" },
    { id: "b", prompt: "p", reference: "r", output: "o" },
    { id: "c", prompt: "p", reference: "r", output: "o" },
  ];
  const progress = [];
  let call = 0;
  const result = await withFetch(
    async () => {
      call += 1;
      if (call === 2) throw new Error("offline");
      return completion(call === 1 ? "2" : "1");
    },
    () => judgeRows(rows, { provider: "ollama", model: "qwen", maxRows: 3, onProgress: (event) => progress.push(event) }),
  );
  assert.deepEqual(result.rows, [
    { id: "a", judge: 2 },
    { id: "b", judge: null, judgeError: "offline" },
    { id: "c", judge: 1 },
  ]);
  assert.equal(result.count, 2);
  assert.equal(result.avg, 1.5);
  assert.equal(progress.length, 3);

  const empty = await judgeRows([], { provider: "ollama", model: "qwen" });
  assert.equal(empty.avg, null);
  assert.equal(empty.count, 0);
});
