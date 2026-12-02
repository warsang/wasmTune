import {
  DROP_COMMENTS, DROP_ELEMENTS, CHROME_ELEMENTS, BOILERPLATE_ATTRS,
  VOID, BLOCK, INLINE_MAP, HEADING, TAG, TOKEN, WHITESPACE,
  decodeEntities, attrs,
} from "./markdown-rules.mjs";
import { extractTable } from "./markdown-tables.mjs";

function createState(html, stripChrome) {
  let src = String(html ?? "");
  src = src.replace(DROP_COMMENTS, " ").replace(DROP_ELEMENTS, " ");
  if (stripChrome) src = src.replace(CHROME_ELEMENTS, " ").replace(BOILERPLATE_ATTRS, " ");
  return {
    out: [], line: [], listStack: [], anchors: [],
    tableDepth: 0, tableBuf: null, preDepth: 0,
    tokens: src.match(TOKEN) ?? [],
  };
}

function flushLine(state) {
  if (!state.line.length) return;
  state.out.push(state.line.join("").replace(/[ \t]+/g, " ").trim());
  state.line = [];
}

function para(state) {
  flushLine(state);
  state.out.push("");
}

function appendText(state, tok) {
  const text = decodeEntities(tok);
  if (state.tableBuf !== null) {
    state.tableBuf += text;
    return;
  }
  if (state.preDepth > 0) {
    state.out.push(text.replace(/[ \t]+/g, " ").trimEnd());
    return;
  }
  if (!/\S/.test(text) && !state.line.length) return;
  state.line.push(text.replace(WHITESPACE, " "));
}

function handlePre(state, closing) {
  if (!closing) {
    flushLine(state);
    state.preDepth += 1;
    state.out.push("```");
    return;
  }
  if (state.preDepth <= 0) return;
  state.preDepth -= 1;
  while (state.out.length && !state.out[state.out.length - 1]) state.out.pop();
  state.out.push("```", "");
}

function handleTable(state, closing) {
  if (!closing) {
    flushLine(state);
    state.tableDepth += 1;
    if (state.tableBuf === null) state.tableBuf = "";
    return;
  }
  if (state.tableDepth <= 0) return;
  state.tableDepth -= 1;
  const md = extractTable(state.tableBuf);
  if (md) state.out.push(md, "");
  state.tableBuf = state.tableDepth === 0 ? null : state.tableBuf;
}

function handleVoid(state, tag) {
  if (tag === "br") flushLine(state);
  else if (tag === "hr") {
    flushLine(state);
    state.out.push("", "---", "");
  }
}

function handleClose(state, tag) {
  if (INLINE_MAP[tag]) state.line.push(INLINE_MAP[tag]);
  else if (tag === "a") {
    const href = state.anchors.pop() ?? "";
    state.line.push(/^https?:\/\//i.test(href) ? `](${href})` : "");
  } else if (tag === "li") flushLine(state);
  else if (BLOCK.has(tag)) para(state);
  if (state.listStack.length && (tag === "ul" || tag === "ol")) state.listStack.pop();
}

function handleOpen(state, tag, a) {
  const h = HEADING.exec(tag);
  if (h) {
    flushLine(state);
    state.line.push("#".repeat(Math.min(6, Number(h[1]))) + " ");
    return;
  }
  if (tag === "ul" || tag === "ol") {
    flushLine(state);
    state.listStack.push({ ordered: tag === "ol", counter: 1 });
    state.out.push("");
    return;
  }
  if (tag === "li") {
    flushLine(state);
    const st = state.listStack[state.listStack.length - 1];
    const marker = st?.ordered ? `${st.counter++}. ` : "- ";
    state.line.push(`${"  ".repeat(Math.max(0, state.listStack.length - 1))}${marker}`);
    return;
  }
  if (tag === "blockquote") {
    flushLine(state);
    state.line.push("> ");
    return;
  }
  if (INLINE_MAP[tag]) state.line.push(INLINE_MAP[tag]);
  else if (tag === "a") {
    const href = a.href ?? "";
    state.anchors.push(href);
    state.line.push(/^https?:\/\//i.test(href) ? "[" : "");
  } else if (tag === "img" || tag === "td" || tag === "th" || tag === "tr") {
    return;
  } else if (BLOCK.has(tag)) flushLine(state);
}

function finalize(out) {
  return out.join("\n")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .replace(/^\n+/, "")
    .trim();
}

export function htmlToMarkdown(html, { stripChrome = true } = {}) {
  const state = createState(html, stripChrome);
  for (const tok of state.tokens) {
    if (tok[0] !== "<") {
      appendText(state, tok);
      continue;
    }
    const m = TAG.exec(tok);
    if (!m) continue;
    const [, closing, rawName, rawAttrs] = m;
    const tag = rawName.toLowerCase();
    if (tag === "pre") {
      handlePre(state, closing);
      continue;
    }
    if (state.preDepth > 0) continue;
    if (tag === "table") {
      handleTable(state, closing);
      continue;
    }
    if (state.tableBuf !== null) {
      state.tableBuf += tok;
      continue;
    }
    if (VOID.has(tag)) {
      handleVoid(state, tag);
      continue;
    }
    if (closing) handleClose(state, tag);
    else handleOpen(state, tag, attrs(rawAttrs));
  }
  flushLine(state);
  return finalize(state.out);
}
