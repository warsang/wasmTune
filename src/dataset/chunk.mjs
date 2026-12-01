// wasmtune — deterministic chunking + dedup.

import crypto from "node:crypto";
import { checkProperty, monitorProperty } from "../assurance/monitors.mjs";

monitorProperty(
  "C-01",
  "splitWindows never returns a window longer than maxChars",
  ({ windows, maxChars }) =>
    Array.isArray(windows) && windows.every((window) => window.length <= maxChars),
);

monitorProperty(
  "C-03",
  "chunkDocs deduplicates by hash and keeps the first occurrence",
  (chunks) =>
    Array.isArray(chunks) && new Set(chunks.map((chunk) => chunk.hash)).size === chunks.length,
);

monitorProperty(
  "C-05",
  "approxTokens rounds up quarter-token counts",
  ({ chars, tokens }) => tokens === Math.ceil(Number(chars) / 4),
);

export function chunkDocs(docs, { maxChars = 2000, overlap = 200, minChars = 400 } = {}) {
  const chunks = [];
  for (const doc of docs) {
    const parts = splitWindows(doc.text, maxChars, overlap);
    for (let i = 0; i < parts.length; i++) {
      const text = parts[i].trim();
      if (text.length < minChars) continue;
      chunks.push({
        source: doc.path,
        ordinal: i,
        text,
        hash: crypto.createHash("sha256").update(text).digest("hex").slice(0, 16),
      });
    }
  }
  // Deterministic dedup by hash, keep first occurrence.
  const seen = new Set();
  const unique = chunks.filter((c) => {
    if (seen.has(c.hash)) return false;
    seen.add(c.hash);
    return true;
  });
  return checkProperty("C-03", unique);
}

export function splitWindows(text, maxChars, overlap) {
  if (text.length <= maxChars) return checkProperty("C-01", { windows: [text], maxChars }).windows;
  const out = [];
  // Prefer paragraph boundaries.
  const paras = text.split(/\n\n+/);
  let cur = "";
  for (const p of paras) {
    if ((cur + "\n\n" + p).length <= maxChars) {
      cur = cur ? cur + "\n\n" + p : p;
    } else {
      if (cur) out.push(cur);
      if (p.length > maxChars) {
        // hard slice long paragraph with overlap
        const step = Math.max(1, maxChars - overlap);
        let i = 0;
        while (i < p.length) {
          out.push(p.slice(i, i + maxChars));
          i += step;
        }
        cur = "";
      } else {
        cur = overlap && out.length
          ? tailChars(out[out.length - 1], overlap) + "\n\n" + p
          : p;
        while (cur.length > maxChars) {
          out.push(cur.slice(0, maxChars));
          cur = cur.slice(Math.max(1, maxChars - overlap));
        }
      }
    }
  }
  if (cur.trim()) out.push(cur);
  return checkProperty("C-01", { windows: out, maxChars }).windows;
}

function tailChars(s, n) {
  return s.slice(Math.max(0, s.length - n));
}

export function approxTokens(chars) {
  return checkProperty("C-05", { chars, tokens: Math.ceil(chars / 4) }).tokens;
}
