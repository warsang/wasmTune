export const DROP_ELEMENTS = /<(script|style|noscript|template|svg|iframe|canvas|video|audio)\b[^>]*>[\s\S]*?<\/\1\s*>/gi;
export const DROP_COMMENTS = /<!--[\s\S]*?-->/g;
export const CHROME_ELEMENTS = /<(nav|footer|form|button|dialog|select|datalist|aside)\b[^>]*>[\s\S]*?<\/\1\s*>/gi;
export const BOILERPLATE_ATTRS = /<(div|section|main|aside|ul|ol|span)\b[^>]*(?:class|id|role|aria-label)\s*=\s*"[^"]*(?:\b(?:nav|menu|sidebar|breadcrumb|footer|header|cookie|consent|banner|advert|promo|popup|modal|toolbar|pagination|social|share|related|newsletter|subscribe)[\w-]*)[^"]*"[^>]*>[\s\S]*?<\/\1\s*>/gi;

export const VOID = new Set(["br", "hr", "img", "input", "meta", "link", "source", "area", "base", "col", "embed", "param", "track", "wbr"]);
export const BLOCK = new Set([
  "p", "div", "section", "article", "main", "header", "h1", "h2", "h3", "h4", "h5", "h6",
  "ul", "ol", "li", "blockquote", "pre", "table", "thead", "tbody", "figure",
  "figcaption", "dl", "dt", "dd", "details", "summary",
]);
export const INLINE_MAP = { strong: "**", b: "**", em: "*", i: "*", code: "`" };
export const HEADING = /^h([1-6])$/;
export const TAG = /^<(\/?)([a-zA-Z][a-zA-Z0-9-]*)((?:[^>"']|"[^"]*"|'[^']*')*)(\/?)>/;
export const TOKEN = /<!--[\s\S]*?-->|<[a-zA-Z/!][^>]*>|[^<]+/g;
export const WHITESPACE = /\s+/g;

export function decodeEntities(s) {
  return String(s ?? "")
    .replace(/&lt;/g, "<").replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&apos;/g, "'")
    .replace(/&nbsp;/g, " ").replace(/&#(\d+);/g, (_, d) => String.fromCodePoint(Number(d)))
    .replace(/&amp;/g, "&");
}

export function attrs(tagText) {
  const out = {};
  for (const m of tagText.slice(0, 500).matchAll(/([a-zA-Z-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|(\S+))/g)) {
    out[m[1].toLowerCase()] = decodeEntities(m[2] ?? m[3] ?? m[4] ?? "");
  }
  return out;
}
