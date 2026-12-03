import { test } from "node:test";
import assert from "node:assert/strict";
import fc from "fast-check";

import { chunkDocs, splitWindows, approxTokens } from "../../src/dataset/chunk.mjs";
import { splitHoldout } from "../../src/dataset/index.mjs";

const NUM_RUNS = Number(process.env.FAST_CHECK_NUM_RUNS ?? 100);
const RUNS = { numRuns: NUM_RUNS };

const text = fc.string({ maxLength: 400 });
const maxChars = fc.integer({ min: 20, max: 200 });
const overlap = fc.integer({ min: 0, max: 19 });
const doc = fc.record({ path: fc.string({ maxLength: 20 }), text });

test("[C-01] splitWindows never returns a window longer than maxChars", () => {
  fc.assert(
    fc.property(text, maxChars, overlap, (input, limit, shared) => {
      for (const window of splitWindows(input, limit, Math.min(shared, limit - 1))) {
        assert.ok(window.length <= limit, `window ${window.length} exceeds ${limit}`);
      }
    }),
    RUNS,
  );
});

test("[C-02] splitWindows is deterministic", () => {
  fc.assert(
    fc.property(text, maxChars, overlap, (input, limit, shared) => {
      assert.deepEqual(
        splitWindows(input, limit, shared),
        splitWindows(input, limit, shared),
      );
    }),
    RUNS,
  );
});

test("[C-03] chunkDocs deduplicates by hash and keeps the first occurrence", () => {
  fc.assert(
    fc.property(fc.array(doc, { maxLength: 8 }), (docs) => {
      const chunks = chunkDocs(docs, { maxChars: 120, overlap: 20, minChars: 20 });
      const hashes = chunks.map((chunk) => chunk.hash);
      assert.equal(new Set(hashes).size, hashes.length);
      for (const hash of hashes) assert.match(hash, /^[a-f0-9]{16}$/);
    }),
    RUNS,
  );

  const shared = "x".repeat(600);
  const chunks = chunkDocs(
    [
      { path: "a.md", text: shared },
      { path: "b.md", text: shared },
    ],
    { maxChars: 100, overlap: 10, minChars: 20 },
  );
  assert.equal(new Set(chunks.map((chunk) => chunk.hash)).size, chunks.length);
  assert.ok(chunks.every((chunk) => chunk.source === "a.md"));
});

test("[C-04] chunkDocs drops chunks shorter than minChars", () => {
  fc.assert(
    fc.property(fc.array(doc, { maxLength: 8 }), fc.integer({ min: 1, max: 150 }), (docs, minimum) => {
      for (const chunk of chunkDocs(docs, { maxChars: 200, overlap: 20, minChars: minimum })) {
        assert.ok(chunk.text.length >= minimum, `${chunk.text.length} < ${minimum}`);
      }
    }),
    RUNS,
  );
});

test("[C-05] approxTokens rounds up quarter-token counts", () => {
  fc.assert(
    fc.property(fc.integer({ min: 0, max: 100000 }), (chars) => {
      assert.equal(approxTokens(chars), Math.ceil(chars / 4));
      assert.ok(approxTokens(chars + 1) >= approxTokens(chars));
    }),
    RUNS,
  );
});

test("[C-10] splitHoldout partitions every chunk exactly once", () => {
  fc.assert(
    fc.property(
      fc.array(
        fc.record({ hash: fc.stringMatching(/^[a-f0-9]{16}$/), text: fc.string() }),
        { maxLength: 30 },
      ),
      fc.double({ min: 0, max: 1, noNaN: true }),
      (chunks, fraction) => {
        const first = splitHoldout(chunks, fraction);
        const second = splitHoldout(chunks, fraction);
        assert.deepEqual(first, second);
        assert.equal(first.trainChunks.length + first.holdoutChunks.length, chunks.length);
        const universe = new Set([...first.trainChunks, ...first.holdoutChunks]);
        assert.equal(universe.size, chunks.length);
        for (const chunk of chunks) assert.ok(universe.has(chunk));
        if (chunks.length > 0) assert.ok(first.holdoutChunks.length > 0);
      },
    ),
    RUNS,
  );
});
