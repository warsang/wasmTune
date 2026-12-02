export function stripThinkingInline(text) {
  let out = String(text ?? "");
  let stripped = false;
  for (const tag of ["think", "thought", "thinking"]) {
    const re = new RegExp(`<${tag}[^>]*>[\\s\\S]*?<\\/${tag}>`, "gi");
    if (re.test(out)) {
      stripped = true;
      out = out.replace(re, "");
    }
  }
  const open = out.match(/<(think|thought|thinking)[^>]*>[\s\S]*$/i);
  if (open) {
    stripped = true;
    out = out.slice(0, open.index);
  }
  const startMarker = out.search(/\[\s*start\s+thinking\s*\]/i);
  if (startMarker !== -1) {
    stripped = true;
    const endMarker = out.slice(startMarker).search(/\[\s*end\s+thinking\s*\]/i);
    out = endMarker === -1
      ? out.slice(0, startMarker)
      : out.slice(0, startMarker) + out.slice(startMarker + endMarker).replace(/^\[\s*end\s+thinking\s*\]/i, "");
  }
  out = out.replace(/\n{3,}/g, "\n\n").trim();
  return { text: out, stripped };
}

const TOOL_MARKER_SRC = "<tool>\\s*([a-z0-9_.-]+)\\s*</tool>\\s*(\\{[^}]*\\}|\\[[^\\]]*\\])?";
const toolMarkerRe = () => new RegExp(TOOL_MARKER_SRC, "gi");

export function stripToolMarkers(text) {
  return String(text ?? "").replace(toolMarkerRe(), "").replace(/\n{3,}/g, "\n\n").trim();
}

export function toolCallIn(text) {
  const matches = [...String(text ?? "").matchAll(toolMarkerRe())];
  if (matches.length !== 1) return null;
  const [match] = matches;
  let args = {};
  if (match[2]) {
    try {
      args = JSON.parse(match[2]);
    } catch {
      return null;
    }
  }
  return { name: match[1].toLowerCase(), args };
}
