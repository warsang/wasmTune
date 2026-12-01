import { test } from "node:test";
import assert from "node:assert/strict";

import { splitWindows } from "../src/dataset/chunk.mjs";

const REGRESSION =
  "WSrYsnHVCXGb ogQx3lJybcA4Cwb1eJU1tDhWglGZ2NBVe3 8k STvPoS4RqxfDONpHe22f2NK-d4w-LC1PKQE_426IESfxvUnoPSPyKN7rAsEefGYSFA6BIRv6rnP5reBfPCco_CFQhPRuKHmaqVejFuEB07w7Lq9RWVB\n" +
  "wxvMLs\n" +
  "33CJeg.PcTsNkCTNUSu8 9XM -\n" +
  "I5qEDdG5f6TuIcrkUYFla82HMI5emRR\n T3hgMWTlSEn\n\n" +
  "8pF5t0Q9.HZmlo5MNiCNBTrg.sOGZWgP1marVm\nvYkYWsY iFnGENUgqQZNFq9o67-Iw6.q2.CgEXZizkS4Nw9Ml\n" +
  "eGnbs_EWLP\nA_V9J87S_IUle RHVRuvZA5u8y67za3 OqBh\n" +
  "qmaluwhcZ-mg.aRGX21T HDZAoQWd4yNaqlCs5ZZT2BBogG1WG-8baJc8Fwsx3p1tPsyX yLNDR-My25pNgpfbc0lys7hoce2pyl0lL2RKjtb_Z0IhKA1FEU3r_";

test("splitWindows keeps every window within maxChars at large overlap", () => {
  const windows = splitWindows(REGRESSION, 288, 238);
  assert.ok(windows.length > 0);
  for (const window of windows) assert.ok(window.length <= 288, `${window.length} > 288`);
});

test("splitWindows keeps every window within maxChars across a parameter sweep", () => {
  const text = `${"a".repeat(300)}\n\n${"b".repeat(200)}\n\n${"c".repeat(120)}`;
  for (const maxChars of [20, 41, 100, 288]) {
    for (let overlap = 0; overlap < maxChars; overlap += 3) {
      for (const window of splitWindows(text, maxChars, overlap)) {
        assert.ok(window.length <= maxChars, `${window.length} > ${maxChars} at overlap ${overlap}`);
      }
    }
  }
});
