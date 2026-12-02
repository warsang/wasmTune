import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

export function inlineChatTemplate({ dir, outDir = dir }) {
  const cfgPath = path.join(dir, "tokenizer_config.json");
  const jinjaPath = path.join(dir, "chat_template.jinja");
  if (!existsSync(cfgPath) || !existsSync(jinjaPath)) return null;
  let cfg;
  try { cfg = JSON.parse(readFileSync(cfgPath, "utf8")); } catch { return null; }
  if (typeof cfg.chat_template === "string" && cfg.chat_template.trim()) return null;
  cfg.chat_template = readFileSync(jinjaPath, "utf8");
  const out = path.join(outDir, "tokenizer_config.json");
  mkdirSync(outDir, { recursive: true });
  writeFileSync(out, JSON.stringify(cfg, null, 2));
  return out;
}
