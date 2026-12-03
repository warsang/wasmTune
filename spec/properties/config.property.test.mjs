import { test } from "node:test";
import assert from "node:assert/strict";
import fc from "fast-check";

import {
  defaultConfig,
  normalizeConfig,
  validateConfig,
  VALID_BACKENDS,
  VALID_METHODS,
} from "../../src/config.mjs";
import { ALLOWLIST, isAllowedModel } from "../../src/models.mjs";

const NUM_RUNS = Number(process.env.FAST_CHECK_NUM_RUNS ?? 100);
const RUNS = { numRuns: NUM_RUNS };

const rawConfig = fc.record(
  {
    dataDir: fc.oneof(fc.string(), fc.array(fc.string({ maxLength: 8 }), { maxLength: 3 })),
    model: fc.string(),
    models: fc.oneof(
      fc.constant(null),
      fc.array(
        fc.record({
          model: fc.string(),
          label: fc.option(fc.string(), { nil: null }),
          trained: fc.boolean(),
          gguf: fc.option(fc.string(), { nil: null }),
          chat: fc.record({ title: fc.string() }),
        }),
        { maxLength: 3 },
      ),
    ),
    method: fc.constantFrom("sft", "dpo", "orpo", "grpo", "SFT", "bogus"),
    training: fc.record({
      backend: fc.constantFrom("auto", "unsloth", "mlx", "cuda"),
      epochs: fc.integer({ min: -1, max: 10 }),
      batchSize: fc.integer({ min: 0, max: 32 }),
      lora: fc.record({ r: fc.integer({ min: 1, max: 64 }) }),
    }),
    dpo: fc.record({ pairsFile: fc.string(), beta: fc.double({ noNaN: true }) }),
    grpo: fc.record({ rewardFile: fc.string(), numGenerations: fc.integer({ min: 1, max: 8 }) }),
    output: fc.record({ dir: fc.string(), webDir: fc.string() }),
    dataset: fc.record({ siteName: fc.string() }),
    eval: fc.record({ failOnRegression: fc.boolean() }),
    chat: fc.record({ title: fc.string() }),
  },
  { requiredKeys: [] },
);

test("[C-06] normalizeConfig is idempotent", () => {
  fc.assert(
    fc.property(rawConfig, (raw) => {
      const once = normalizeConfig(raw);
      const twice = normalizeConfig(once);
      assert.deepEqual(twice, once);
    }),
    RUNS,
  );
});

test("[C-07] validateConfig accepts the default configuration", () => {
  assert.deepEqual(validateConfig(defaultConfig()), []);
  assert.deepEqual(validateConfig(normalizeConfig({})), []);
  for (const entry of ALLOWLIST) {
    assert.deepEqual(validateConfig(normalizeConfig({ model: entry.hf })), [], entry.hf);
  }
});

test("[C-08] validateConfig rejects an unknown method or backend", () => {
  fc.assert(
    fc.property(
      fc.string({ minLength: 1, maxLength: 12 }).filter((value) => !VALID_METHODS.has(value.toLowerCase())),
      fc.string({ minLength: 1, maxLength: 12 }).filter((value) => !VALID_BACKENDS.has(value.toLowerCase())),
      (method, backend) => {
        const errors = validateConfig(normalizeConfig({ method, training: { backend } }));
        assert.ok(errors.some((error) => error.startsWith("method must be one of")), `${method}: ${errors}`);
        assert.ok(
          errors.some((error) => error.startsWith("training.backend must be one of")),
          `${backend}: ${errors}`,
        );
      },
    ),
    RUNS,
  );
});

test("[C-09] validateConfig rejects a model outside the allowlist", () => {
  fc.assert(
    fc.property(
      fc.string({ minLength: 1, maxLength: 16 }).filter((value) => !isAllowedModel(value)),
      (model) => {
        const errors = validateConfig(normalizeConfig({ model: `bench/${model}` }));
        assert.ok(
          errors.some((error) => error.includes("not on the small-model allowlist")),
          `${model}: ${errors}`,
        );
      },
    ),
    RUNS,
  );
});
