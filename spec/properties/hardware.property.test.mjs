import { test } from "node:test";
import assert from "node:assert/strict";
import fc from "fast-check";

import {
  memoryBudgetGB,
  manifestEntries,
  resolveRequirements,
  rankEntries,
  pickModel,
  smallerEntries,
  TIER_RANK,
} from "../../src/chat/hardware.mjs";
import { minMemoryForBytes } from "../../src/models.mjs";

const NUM_RUNS = Number(process.env.FAST_CHECK_NUM_RUNS ?? 100);
const RUNS = { numRuns: NUM_RUNS };

const tier = fc.constantFrom("tiny", "small", "mid", "large");
const hardware = fc.record({
  webgpu: fc.boolean(),
  deviceMemoryGB: fc.oneof(fc.constant(null), fc.double({ min: 0.5, max: 32, noNaN: true })),
  cores: fc.oneof(fc.constant(null), fc.integer({ min: 1, max: 32 })),
  mobile: fc.oneof(fc.constant(null), fc.boolean()),
  adapter: fc.oneof(
    fc.constant(null),
    fc.record({ maxBufferSize: fc.integer({ min: 0, max: 2 ** 32 }) }),
  ),
});

const explicitEntry = fc.record({
  requirements: fc.record({
    minDeviceMemoryGB: fc.integer({ min: 1, max: 32 }),
    vramBytes: fc.integer({ min: 1, max: 8e9 }),
    tier,
    needsWebGPU: fc.boolean(),
    mobileOk: fc.boolean(),
    cpuOk: fc.boolean(),
    params: fc.string({ maxLength: 8 }),
  }),
});

const uniqueEntries = fc
  .array(explicitEntry, { minLength: 1, maxLength: 6 })
  .map((entries) => entries.map((entry, index) => ({ id: `entry-${index}`, ...entry })));

test("[C-15] memoryBudgetGB trusts deviceMemoryGB and otherwise stays conservative", () => {
  fc.assert(
    fc.property(hardware, (hw) => {
      const budget = memoryBudgetGB(hw);
      const reported = Number(hw.deviceMemoryGB);
      if (Number.isFinite(reported) && reported > 0) {
        assert.equal(budget, reported);
      } else {
        assert.ok([2, 4, 8].includes(budget), `unexpected fallback ${budget}`);
      }
      assert.ok(budget > 0 && budget <= 32);
    }),
    RUNS,
  );
});

test("[C-16] memoryBudgetGB is monotone in deviceMemoryGB", () => {
  fc.assert(
    fc.property(
      fc.double({ min: 0.5, max: 32, noNaN: true }),
      fc.double({ min: 0.5, max: 32, noNaN: true }),
      (left, right) => {
        const low = Math.min(left, right);
        const high = Math.max(left, right);
        assert.ok(memoryBudgetGB({ deviceMemoryGB: low }) <= memoryBudgetGB({ deviceMemoryGB: high }));
      },
    ),
    RUNS,
  );
});

test("[C-17] manifestEntries maps a legacy manifest to one entry", () => {
  fc.assert(
    fc.property(
      fc.string({ maxLength: 12 }),
      fc.dictionary(fc.constantFrom("gguf", "onnx", "webllm"), fc.jsonValue(), { minKeys: 1, maxKeys: 3 }),
      fc.option(fc.string({ maxLength: 12 }), { nil: null }),
      (id, artifacts, base) => {
        const entries = manifestEntries({ id, base, artifacts, chat: { title: "x" } });
        assert.equal(entries.length, 1);
        assert.equal(entries[0].id, id);
        assert.equal(entries[0].source, "tuned");
        assert.deepEqual(entries[0].artifacts, artifacts);
      },
    ),
    RUNS,
  );
  assert.deepEqual(manifestEntries({}), []);
  assert.deepEqual(manifestEntries({ models: [] }), []);
  const v2 = manifestEntries({ models: [{ model: "a" }, { model: "b" }] });
  assert.equal(v2.length, 2);
  assert.equal(v2[1].id, "model-1");
});

test("[C-18] resolveRequirements prefers explicit values", () => {
  fc.assert(
    fc.property(explicitEntry, (entry) => {
      const requirement = resolveRequirements({ id: "custom", base: null, requirements: entry.requirements });
      assert.equal(requirement.source, "explicit");
      assert.equal(requirement.minDeviceMemoryGB, entry.requirements.minDeviceMemoryGB);
      assert.equal(requirement.vramBytes, entry.requirements.vramBytes);
      assert.equal(requirement.tier, entry.requirements.tier);
      assert.equal(requirement.needsWebGPU, entry.requirements.needsWebGPU);
      assert.equal(requirement.mobileOk, entry.requirements.mobileOk);
      assert.equal(requirement.cpuOk, entry.requirements.cpuOk);
    }),
    RUNS,
  );
});

test("[C-19] resolveRequirements estimates from GGUF bytes", () => {
  fc.assert(
    fc.property(fc.integer({ min: 1, max: 8e9 }), (bytes) => {
      const requirement = resolveRequirements({
        id: "custom-unlisted",
        base: null,
        artifacts: { gguf: { bytes } },
      });
      const estimate = Math.round(bytes * 1.3);
      assert.equal(requirement.source, "artifact-size");
      assert.equal(requirement.known, true);
      assert.equal(requirement.vramBytes, estimate);
      assert.equal(requirement.minDeviceMemoryGB, minMemoryForBytes(estimate));
    }),
    RUNS,
  );
});

test("[C-20] rankEntries orders by tier then footprint", () => {
  fc.assert(
    fc.property(uniqueEntries, (entries) => {
      const ranked = rankEntries(entries);
      assert.equal(ranked.length, entries.length);
      assert.deepEqual(rankEntries(entries), ranked);
      for (let index = 1; index < ranked.length; index += 1) {
        const above = resolveRequirements(ranked[index - 1]);
        const below = resolveRequirements(ranked[index]);
        const tierOrder = TIER_RANK[above.tier] - TIER_RANK[below.tier];
        assert.ok(
          tierOrder > 0 || (tierOrder === 0 && (above.vramBytes ?? 0) >= (below.vramBytes ?? 0)),
          `${above.tier}/${above.vramBytes} before ${below.tier}/${below.vramBytes}`,
        );
      }
    }),
    RUNS,
  );
});

test("[C-21] pickModel returns the highest-tier entry that fits", () => {
  fc.assert(
    fc.property(uniqueEntries, hardware, (entries, hw) => {
      const result = pickModel({ models: entries }, hw);
      const fitting = result.candidates.filter((candidate) => candidate.ok);
      if (fitting.length === 0) {
        assert.equal(result.entry, null);
        assert.equal(result.none, true);
        assert.ok(result.reasons.length > 0);
      } else {
        assert.equal(result.entryId, fitting[0].entryId);
        assert.equal(result.forced, false);
        assert.deepEqual(result.reasons, []);
      }
    }),
    RUNS,
  );
});

test("[C-22] pickModel forces the smallest entry only when allowed", () => {
  const entries = [
    { id: "big", requirements: { tier: "large", vramBytes: 8e9, minDeviceMemoryGB: 8, needsWebGPU: true, mobileOk: false } },
    { id: "small", requirements: { tier: "tiny", vramBytes: 2e8, minDeviceMemoryGB: 1, needsWebGPU: true, mobileOk: false } },
  ];
  const hw = { webgpu: false, deviceMemoryGB: 1, cores: 4, mobile: false };
  const refused = pickModel({ models: entries }, hw);
  assert.equal(refused.none, true);
  const forced = pickModel({ models: entries }, hw, { allowForce: true });
  assert.equal(forced.forced, true);
  assert.equal(forced.entryId, "small");
  const capable = { webgpu: true, deviceMemoryGB: 8, cores: 8, mobile: false };
  const preferred = pickModel({ models: entries }, capable, { preferId: "small" });
  assert.equal(preferred.entryId, "small");
  assert.equal(preferred.forced, false);
});

test("[C-23] smallerEntries returns exactly the entries ranked below", () => {
  fc.assert(
    fc.property(uniqueEntries, (entries) => {
      const ranked = rankEntries(entries);
      for (const [index, entry] of ranked.entries()) {
        const smaller = smallerEntries({ models: entries }, entry.id);
        assert.deepEqual(
          smaller.map((item) => item.entryId),
          ranked.slice(index + 1).map((item) => item.id),
        );
      }
      assert.deepEqual(
        smallerEntries({ models: entries }, "not-there").map((item) => item.entryId),
        ranked.slice(1).map((item) => item.id),
      );
    }),
    RUNS,
  );
});
