import { test } from "node:test";
import assert from "node:assert/strict";
import fc from "fast-check";

import {
  ALLOWLIST,
  lookupByBrowserId,
  lookupModel,
  minMemoryForBytes,
  requirementsFor,
  slugifyModel,
  tierForBytes,
} from "../../src/models.mjs";

const NUM_RUNS = Number(process.env.FAST_CHECK_NUM_RUNS ?? 100);
const RUNS = { numRuns: NUM_RUNS };
const TIER_RANK = { tiny: 0, small: 1, mid: 2, large: 3 };
const bytes = fc.double({ min: 0, max: 1e10, noNaN: true, noDefaultInfinity: true });

test("[C-11] slugifyModel is idempotent and path-safe", () => {
  fc.assert(
    fc.property(fc.string({ maxLength: 60 }), (value) => {
      const slug = slugifyModel(value);
      assert.match(slug, /^[a-z0-9.-]*$/);
      assert.equal(slugifyModel(slug), slug);
    }),
    RUNS,
  );
});

test("[C-12] tierForBytes is monotone and total", () => {
  fc.assert(
    fc.property(bytes, bytes, (left, right) => {
      const low = Math.min(left, right);
      const high = Math.max(left, right);
      assert.ok(tierForBytes(left) in TIER_RANK);
      assert.ok(TIER_RANK[tierForBytes(low)] <= TIER_RANK[tierForBytes(high)]);
    }),
    RUNS,
  );
});

test("[C-13] minMemoryForBytes is monotone and total", () => {
  fc.assert(
    fc.property(bytes, bytes, (left, right) => {
      const low = Math.min(left, right);
      const high = Math.max(left, right);
      assert.ok([1, 2, 4, 8].includes(minMemoryForBytes(left)));
      assert.ok(minMemoryForBytes(low) <= minMemoryForBytes(high));
    }),
    RUNS,
  );
});

test("[C-14] every advertised browser id resolves to its allowlist record", () => {
  for (const entry of ALLOWLIST) {
    assert.equal(lookupModel(entry.hf), entry, entry.hf);
    assert.ok(requirementsFor(entry.hf), entry.hf);
    assert.ok(requirementsFor(entry.webllm ?? entry.onnx ?? entry.gguf ?? entry.hf), entry.hf);
    for (const key of ["webllm", "onnx", "gguf", "mlx"]) {
      if (!entry[key]) continue;
      const resolved = lookupByBrowserId(entry[key]);
      assert.ok(resolved, `${entry.hf}: ${entry[key]}`);
      assert.ok(ALLOWLIST.includes(resolved), `${entry.hf}: ${entry[key]}`);
    }
  }
});
