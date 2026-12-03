import { test } from "node:test";
import assert from "node:assert/strict";
import process from "node:process";
import fc from "fast-check";

import { detectPlatform, resolveBackend, trainerFor } from "../../src/train/router.mjs";

const NUM_RUNS = Number(process.env.FAST_CHECK_NUM_RUNS ?? 100);
const RUNS = { numRuns: NUM_RUNS };

test("[C-24] resolveBackend honours an explicit backend", async () => {
  await fc.assert(
    fc.asyncProperty(fc.constantFrom("unsloth", "mlx", "UNSLOTH", "Mlx"), async (requested) => {
      assert.equal(await resolveBackend(requested, { cudaOverride: true }), requested.toLowerCase());
    }),
    RUNS,
  );
  await assert.rejects(resolveBackend("quantum", { cudaOverride: true }), /unknown training.backend/);
});

test("[C-25] resolveBackend selects CUDA for auto and refuses without a backend", async () => {
  assert.equal(await resolveBackend("auto", { cudaOverride: true }), "unsloth");
  const platform = await detectPlatform({ cudaOverride: true });
  assert.equal(platform.cuda, true);
  if (process.platform !== "darwin" || process.arch !== "arm64") {
    await assert.rejects(resolveBackend("auto", { cudaOverride: false }), /no training backend/);
  }
});

test("[C-26] trainerFor maps the two backends and rejects others", () => {
  fc.assert(
    fc.property(fc.string({ maxLength: 20 }), (backend) => {
      if (backend === "mlx") {
        assert.equal(trainerFor(backend), "train_mlx.py");
      } else if (backend === "unsloth") {
        assert.equal(trainerFor(backend), "train_unsloth.py");
      } else {
        assert.throws(() => trainerFor(backend), /unknown backend/);
      }
    }),
    RUNS,
  );
});
