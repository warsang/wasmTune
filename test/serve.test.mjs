import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { serve } from "../src/serve.mjs";

test("serve exposes the site with COOP/COEP, model files and 404s", async () => {
  const root = mkdtempSync(join(tmpdir(), "wt-serve-"));
  const webDir = mkdtempSync(join(tmpdir(), "wt-web-"));
  mkdirSync(join(root, "sub"));
  writeFileSync(join(root, "index.html"), "<h1>hi</h1>");
  writeFileSync(join(root, "sub", "index.html"), "<h1>sub</h1>");
  writeFileSync(join(root, "app.mjs"), "export {};");
  writeFileSync(join(webDir, "model.gguf"), "gguf");
  const { server, url } = await serve({ root, port: 0, webDir });
  try {
    const home = await fetch(`${url}/`);
    assert.equal(home.status, 200);
    assert.equal(home.headers.get("content-type"), "text/html");
    assert.equal(home.headers.get("cross-origin-opener-policy"), "same-origin");
    assert.equal(home.headers.get("cross-origin-embedder-policy"), "require-corp");
    assert.equal(await home.text(), "<h1>hi</h1>");

    const sub = await fetch(`${url}/sub`);
    assert.equal(await sub.text(), "<h1>sub</h1>");

    const script = await fetch(`${url}/app.mjs`);
    assert.match(script.headers.get("content-type"), /javascript/);

    const model = await fetch(`${url}/models/model.gguf`);
    assert.equal(model.status, 200);
    assert.equal(await model.text(), "gguf");

    const missing = await fetch(`${url}/nope`);
    assert.equal(missing.status, 404);
    assert.equal(await missing.text(), "not found");

    const malformed = await fetch(`${url}/%E0%A4%A`);
    assert.equal(malformed.status, 500);
  } finally {
    await new Promise((resolve) => server.close(resolve));
    rmSync(root, { recursive: true, force: true });
    rmSync(webDir, { recursive: true, force: true });
  }
});
