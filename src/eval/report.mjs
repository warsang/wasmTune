export function formatEvalTable(report) {
  const lines = [];
  const row = (label, s) => `  ${label.padEnd(8)} avg=${String(s.avg).padEnd(6)} n=${s.count} looped=${s.looped} faith=${s.faithfulness ?? "-"} conv=${s.converse?.passRate ?? "-"}`;
  const mem = (label, s) => `  ${label.padEnd(8)} mem=${s.memorization.avg} gen=${s.generalization.avg}`;
  lines.push(row("base", report.base));
  lines.push(mem("base", report.base));
  if (report.tuned) {
    lines.push(row("tuned", report.tuned));
    lines.push(mem("tuned", report.tuned));
    lines.push(`  memo-delta=${report.memDelta >= 0 ? "+" : ""}${report.memDelta}${report.regression ? "  REGRESSION" : ""}`);
  } else {
    lines.push("  tuned: (no adapters found, base only)");
  }
  if (report.judge) {
    const j = (s) => s ? `${s.avg} (n=${s.count})` : "-";
    lines.push(`  judge base=${j(report.judge.base)} tuned=${j(report.judge.tuned)} [advisory]`);
  }
  return lines.join("\n");
}
