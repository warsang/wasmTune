import path from "node:path";

export const DEFAULT_ENDPOINT = "https://huggingface.co";
const HUB_TIMEOUT_MS = 30 * 60 * 1000;

async function hubFetch(url, init = {}) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), HUB_TIMEOUT_MS);
  try {
    return await fetch(url, { ...init, signal: ctl.signal });
  } finally {
    clearTimeout(timer);
  }
}

export async function ensureRepo({ repoId, token, endpoint = DEFAULT_ENDPOINT, privateRepo = false }) {
  const res = await hubFetch(`${endpoint}/api/repos/create`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}`, "content-type": "application/json" },
    body: JSON.stringify({
      name: repoId.split("/")[1],
      type: "model",
      private: privateRepo,
      organization: repoId.includes("/") ? repoId.split("/")[0] : undefined,
    }),
  });
  if (res.ok) return { created: true };
  const body = await res.text();
  if (res.status === 409 || /already.*exist/i.test(body)) return { created: false };
  throw new Error(`create repo failed (HTTP ${res.status}): ${body.slice(0, 300)}`);
}

export async function verifyUploaded({ repoId, token, localPath, pathInRepo, sha256, endpoint = DEFAULT_ENDPOINT }) {
  const dir = path.dirname(pathInRepo);
  const res = await hubFetch(
    `${endpoint}/api/models/${repoId}/tree/main${dir === "." ? "" : `/${dir}`}`,
    { headers: { Authorization: `Bearer ${token}` } },
  );
  if (!res.ok) throw new Error(`list repo failed (HTTP ${res.status})`);
  for (const entry of await res.json()) {
    if (entry.path !== pathInRepo) continue;
    const oid = entry.lfs?.oid ?? entry.oid ?? null;
    if (oid === sha256) return { ok: true, size: entry.size, oid };
    return { ok: false, size: entry.size, oid, expected: sha256 };
  }
  throw new Error(`${pathInRepo} is not present in ${repoId}`);
}
