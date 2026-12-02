export function groundQuestion(question, passages) {
  if (!passages?.length) return question;
  const context = passages
    .map((p, i) => {
      const where = p.title ? ` — ${p.title}` : "";
      const url = p.url ? ` (${p.url})` : "";
      return `[${i + 1}]${where}${url}\n${p.text}`;
    })
    .join("\n\n");
  return (
    "Answer from the numbered context below. Cite the numbers you used, like [1]. " +
    "If the context does not answer the question, say so plainly instead of guessing.\n\n" +
    `<context>\n${context}\n</context>\n\nQuestion: ${question}`
  );
}

export function citedSources(answer, passages) {
  if (!passages?.length) return [];
  const cited = new Set();
  for (const m of String(answer ?? "").matchAll(/\[(\d{1,2})\]/g)) {
    const n = Number(m[1]);
    if (n >= 1 && n <= passages.length) cited.add(n - 1);
  }
  const indexes = cited.size ? [...cited].sort((a, b) => a - b) : passages.map((_, i) => i);
  const seen = new Set();
  return indexes
    .map((i) => passages[i])
    .filter((p) => p && p.url && !seen.has(p.url) && seen.add(p.url))
    .map((p) => ({ url: p.url, title: p.title ?? null }));
}
