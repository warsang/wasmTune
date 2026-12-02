import { chunksToQa } from "../dataset/qa.mjs";

export const DEFAULT_MAX_PROMPTS = 30;
export const DEFAULT_MAX_TOKENS = 128;
export const MEMO_KINDS = new Set(["fact-qa", "definition", "faq", "howto", "synth-qa", "code-qa"]);

export function buildMemorizationPrompts(sftPairs, { maxPrompts = DEFAULT_MAX_PROMPTS, sourceByKey = null } = {}) {
  const qa = sftPairs.filter((p) => MEMO_KINDS.has(p.meta?.kind));
  const pool = qa.length ? qa : sftPairs;
  const stride = Math.max(1, Math.floor(pool.length / maxPrompts));
  const out = [];
  for (let i = 0; i < pool.length && out.length < maxPrompts; i += stride) {
    const p = pool[i];
    const user = p.messages.find((m) => m.role === "user")?.content ?? "";
    const ref = p.messages.find((m) => m.role === "assistant")?.content ?? "";
    if (!user || !ref) continue;
    const key = `${p.meta?.source ?? ""}::${p.meta?.ordinal ?? 0}`;
    out.push({
      id: `mem-${out.length}`, prompt: user, reference: ref,
      source: p.meta?.source ?? "", kind: p.meta?.kind ?? "",
      sourceText: sourceByKey?.get(key)?.slice(0, 4000) ?? "",
    });
  }
  return out;
}

export async function buildEvalPrompts(holdoutChunks, { siteName = "this website", maxPrompts = 15 } = {}) {
  const qa = chunksToQa(holdoutChunks, { siteName, maxPairs: maxPrompts * 3 });
  const seenSources = new Set();
  const picked = [];
  const rest = [];
  for (const p of qa) {
    const user = p.messages.find((m) => m.role === "user")?.content ?? "";
    const ref = p.messages.find((m) => m.role === "assistant")?.content ?? "";
    if (!user || !ref) continue;
    const row = { prompt: user, reference: ref, source: p.meta?.source ?? "", kind: p.meta?.kind ?? "" };
    if (!seenSources.has(row.source)) {
      seenSources.add(row.source);
      picked.push(row);
    } else {
      rest.push(row);
    }
  }
  return [...picked, ...rest].slice(0, maxPrompts).map((r, i) => ({ id: `eval-${i}`, ...r }));
}
