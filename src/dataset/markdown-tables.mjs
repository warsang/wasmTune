const CELL_SPLIT = /<t[dh]\b[^>]*>([\s\S]*?)<\/t[dh]>/gi;

export function extractTable(inner) {
  const rows = [];
  for (const tr of inner.matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)) {
    const cells = [...tr[1].matchAll(CELL_SPLIT)]
      .map((m) => m[1].replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim());
    if (cells.length) rows.push(cells);
  }
  if (!rows.length) return "";
  const cols = Math.max(...rows.map((r) => r.length));
  const pad = (r) => Array.from({ length: cols }, (_, i) => r[i] ?? "");
  const body = [`| ${pad(rows[0]).join(" | ")} |`, `| ${Array(cols).fill("---").join(" | ")} |`];
  for (const r of rows.slice(1)) body.push(`| ${pad(r).join(" | ")} |`);
  return body.join("\n");
}
