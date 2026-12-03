import { scoreResponse, summarize, faithfulness, scoreConversation, hasRepetitionLoop } from "./score.mjs";

export function scoreRows(rows, byId) {
  return rows.map((r) => {
    const ref = byId[r.id];
    const out = r.output ?? "";
    if (ref?.id?.startsWith("conv-")) {
      const kind = ref.kind.replace(/^conv-/, "");
      const c = scoreConversation(out, kind);
      return {
        id: r.id, prompt: ref?.prompt ?? "", kind: ref.kind, score: c.pass ? 1 : 0,
        conversePass: c.pass, converseReason: c.reason, repetition: hasRepetitionLoop(out),
        outputChars: out.length, output: out.slice(0, 2000),
      };
    }
    const s = scoreResponse(out, ref?.reference ?? "");
    const f = faithfulness(out, ref?.sourceText ?? "");
    return {
      id: r.id, prompt: ref?.prompt ?? "", ...s,
      faithfulness: f.score, untraced: f.untraced, output: out.slice(0, 2000),
    };
  });
}

export function splitRows(rows) {
  const isMem = (r) => r.id.startsWith("mem-");
  const isConv = (r) => r.id.startsWith("conv-");
  return {
    mem: rows.filter(isMem),
    gen: rows.filter((r) => !isMem(r) && !isConv(r)),
    conv: rows.filter(isConv),
  };
}

export function faithAvg(rows) {
  const f = rows.filter((r) => typeof r.faithfulness === "number");
  return f.length ? Math.round((f.reduce((a, r) => a + r.faithfulness, 0) / f.length) * 1000) / 1000 : null;
}

export function convRate(rows) {
  const c = rows.filter((r) => typeof r.conversePass === "boolean");
  return c.length ? Math.round((c.filter((r) => r.conversePass).length / c.length) * 1000) / 1000 : null;
}

export function buildModelReport(model, rows, extra = {}) {
  const parts = splitRows(rows);
  const knowledge = [...parts.mem, ...parts.gen];
  return {
    model,
    ...extra,
    memorization: summarize(parts.mem),
    generalization: summarize(parts.gen),
    converse: { passRate: convRate(parts.conv), count: parts.conv.length },
    faithfulness: faithAvg(knowledge),
    ...summarize(knowledge),
    results: rows,
  };
}
