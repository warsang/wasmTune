function currentBase() {
  return globalThis.location?.href
    ?? globalThis.window?.location?.href
    ?? "http://localhost/";
}

export function resolveManifestUrl(manifestUrl, base = null) {
  return new URL(manifestUrl, base ?? currentBase()).href;
}

export async function fetchManifest(manifestUrl, { fetchImpl = fetch } = {}) {
  const href = resolveManifestUrl(manifestUrl);
  const res = await fetchImpl(href, { cache: "no-store" });
  if (!res.ok) throw new Error(`manifest fetch failed: ${href} (HTTP ${res.status})`);
  return { manifest: await res.json(), href };
}
