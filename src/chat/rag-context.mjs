import { createRag, loadIndex } from "../rag/index.mjs";
import { resolveEmbedder } from "../rag/embed.mjs";
import { loadIndex as loadStoredIndex, saveIndex } from "../rag/store.mjs";

function currentBase() {
  return globalThis.location?.href
    ?? globalThis.window?.location?.href
    ?? "http://localhost/";
}

async function persistIndex(index, key) {
  try {
    await saveIndex(index, { key });
    return true;
  } catch {
    return false;
  }
}

export async function resolveRagContext(rag, { fetchImpl = fetch } = {}) {
  if (!rag) return null;
  if (typeof rag.retrieve === "function") return rag;
  if (!rag.indexUrl) throw new Error("rag needs either an indexUrl or a built context");
  const href = new URL(rag.indexUrl, currentBase()).href;
  const embedderSpec = rag.embedder ?? null;
  const key = `rag:${embedderSpec ?? "from-index"}:${href}`;

  let index;
  try {
    index = await loadStoredIndex(key);
  } catch {
    index = null;
  }
  if (!index) {
    const res = await fetchImpl(href, { cache: "no-store" });
    if (!res.ok) throw new Error(`rag index fetch failed: ${href} (HTTP ${res.status})`);
    index = await res.json();
  }

  const loaded = await loadIndex(index, {
    resolveEmbedder,
    dtype: rag.dtype ?? "q8",
    transformersUrl: rag.transformersUrl ?? null,
  });
  await persistIndex(loaded.index, key);
  return createRag({
    index: loaded.index,
    embedder: loaded.embedder,
    ...(rag.topK !== undefined ? { topK: rag.topK } : {}),
    ...(rag.minScore !== undefined ? { minScore: rag.minScore } : {}),
  });
}
