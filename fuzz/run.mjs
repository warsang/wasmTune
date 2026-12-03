import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

import { chunkDocs, splitWindows } from "../src/dataset/chunk.mjs";
import { normalizeConfig, validateConfig } from "../src/config.mjs";
import { pickModel, fitReport } from "../src/chat/hardware.mjs";
import { slugifyModel } from "../src/models.mjs";

const TIERS = ["tiny", "small", "mid", "large"];
const SAFE = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._ ";

function prng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function pick(random, values) {
  return values[Math.floor(random() * values.length)];
}

function integer(random, min, max) {
  return min + Math.floor(random() * (max - min + 1));
}

function text(random, alphabet = SAFE, max = 80) {
  return Array.from({ length: integer(random, 0, max) }, () => pick(random, alphabet)).join("");
}

function jsonValue(random, depth = 0) {
  const kind = integer(random, 0, depth > 2 ? 3 : 6);
  if (kind === 0) return null;
  if (kind === 1) return random() < 0.5;
  if (kind === 2) return random() * 200 - 100;
  if (kind === 3) return text(random);
  if (kind === 4 || kind === 5) {
    return Array.from({ length: integer(random, 0, 3) }, () => jsonValue(random, depth + 1));
  }
  return Object.fromEntries(
    Array.from({ length: integer(random, 0, 3) }, () => [text(random, "abc", 6), jsonValue(random, depth + 1)]),
  );
}

function hardware(random) {
  const reported = random() < 0.5 ? null : random() * 32 + 0.5;
  return {
    webgpu: random() < 0.5,
    deviceMemoryGB: reported,
    cores: random() < 0.5 ? null : integer(random, 1, 32),
    mobile: random() < 0.5,
    adapter: { maxBufferSize: integer(random, 0, 2 ** 32) },
  };
}

function entry(random, index) {
  return {
    id: `model-${index}`,
    source: random() < 0.5 ? "tuned" : "catalog",
    requirements: {
      tier: pick(random, TIERS),
      vramBytes: integer(random, 1, 8e9),
      minDeviceMemoryGB: integer(random, 1, 32),
      needsWebGPU: random() < 0.5,
      mobileOk: random() < 0.5,
      cpuOk: random() < 0.5,
    },
  };
}

export const TARGETS = [
  {
    name: "split-windows",
    generate(random) {
      const maxChars = integer(random, 20, 300);
      return {
        text: text(random, `${SAFE}\n`, 600),
        maxChars,
        overlap: integer(random, 0, maxChars - 1),
      };
    },
    check({ text: input, maxChars, overlap }) {
      const first = splitWindows(input, maxChars, overlap);
      if (first.some((window) => window.length > maxChars)) {
        throw new Error("window longer than maxChars");
      }
      const second = splitWindows(input, maxChars, overlap);
      if (JSON.stringify(first) !== JSON.stringify(second)) throw new Error("split is not deterministic");
    },
  },
  {
    name: "chunk-docs",
    generate(random) {
      return {
        docs: Array.from({ length: integer(random, 0, 5) }, (_, index) => ({
          path: `doc-${index}.md`,
          text: text(random, `${SAFE}\n`, 400),
        })),
        maxChars: integer(random, 40, 300),
        overlap: integer(random, 0, 39),
        minChars: integer(random, 1, 120),
      };
    },
    check({ docs, maxChars, overlap, minChars }) {
      const chunks = chunkDocs(docs, { maxChars, overlap: Math.min(overlap, maxChars - 1), minChars });
      const hashes = chunks.map((chunk) => chunk.hash);
      if (new Set(hashes).size !== hashes.length) throw new Error("duplicate hash survived dedupe");
      for (const hash of hashes) {
        if (!/^[a-f0-9]{16}$/.test(hash)) throw new Error(`bad hash ${hash}`);
      }
      for (const chunk of chunks) {
        if (chunk.text.length < minChars) throw new Error("chunk below minChars");
        if (chunk.text.length > maxChars) throw new Error("chunk above maxChars");
      }
    },
  },
  {
    name: "normalize-config",
    generate(random) {
      return jsonValue(random);
    },
    check(input) {
      const normalized = normalizeConfig(input);
      if (normalized === null || typeof normalized !== "object") throw new Error("normalization returned a non-object");
      for (const key of ["dataDir", "model", "method", "training", "dpo", "grpo", "output", "eval", "chat"]) {
        if (!(key in normalized)) throw new Error(`missing ${key}`);
      }
      if (!["sft", "dpo", "orpo", "grpo"].includes(normalized.method)) {
        throw new Error(`unexpected method ${normalized.method}`);
      }
      const errors = validateConfig(normalized);
      if (!Array.isArray(errors)) throw new Error("validateConfig did not return an array");
    },
  },
  {
    name: "pick-model",
    generate(random) {
      const count = integer(random, 1, 5);
      return {
        manifest: { models: Array.from({ length: count }, (_, index) => entry(random, index)) },
        hw: hardware(random),
        allowForce: random() < 0.5,
      };
    },
    check({ manifest, hw, allowForce }) {
      const result = pickModel(manifest, hw, { allowForce });
      if (result.entry === null) {
        if (result.none !== true) throw new Error("no entry without the none marker");
        if (!Array.isArray(result.reasons) || result.reasons.length === 0) throw new Error("no reasons");
        return;
      }
      if (!result.forced) {
        const fit = fitReport(result.entry, hw);
        if (!fit.ok) throw new Error("picked an entry that does not fit");
      }
      if (result.forced && !allowForce) throw new Error("forced without allowForce");
    },
  },
  {
    name: "slugify-model",
    generate(random) {
      return text(random, `${SAFE}/`, 60);
    },
    check(input) {
      const slug = slugifyModel(input);
      if (!/^[a-z0-9.-]*$/.test(slug)) throw new Error(`unsafe slug ${slug}`);
      if (slugifyModel(slug) !== slug) throw new Error("slug is not idempotent");
    },
  },
];

function signatureOf(name, error) {
  const message = String(error?.message ?? error).split("\n")[0].slice(0, 120);
  return `${name}: ${error?.name ?? "Error"}: ${message}`;
}

function knownFindings(root) {
  const path = join(root, "fuzz", "known-findings.json");
  if (!existsSync(path)) return {};
  return JSON.parse(readFileSync(path, "utf8").replace(/^\uFEFF/, ""));
}

function main() {
  const root = process.cwd();
  const smoke = process.argv.includes("--smoke");
  const casesFlag = process.argv.indexOf("--cases");
  const cases = smoke ? 400 : casesFlag === -1 ? 2000 : Number(process.argv[casesFlag + 1]);
  const seedFlag = process.argv.indexOf("--seed");
  const seed = seedFlag === -1 ? 20261201 : Number(process.argv[seedFlag + 1]);
  if (!Number.isFinite(cases) || cases < 1) {
    console.error("error: --cases must be a positive number");
    process.exit(1);
  }
  if (!Number.isFinite(seed)) {
    console.error("error: --seed must be a number");
    process.exit(1);
  }

  const known = knownFindings(root);
  const failures = [];
  const reportDir = join(root, "reports", "fuzz");

  for (const target of TARGETS) {
    const random = prng(seed ^ [...target.name].reduce((hash, char) => hash + char.charCodeAt(0), 0));
    let finding = null;
    for (let index = 0; index < cases && finding === null; index += 1) {
      const input = target.generate(random);
      try {
        target.check(input);
      } catch (error) {
        finding = { input, error };
      }
    }
    if (finding === null) {
      console.log(`fuzz: ${target.name} ok (${cases} cases)`);
      continue;
    }
    const signature = signatureOf(target.name, finding.error);
    if (known[signature] !== undefined) {
      console.log(`fuzz: ${target.name} known (${signature})`);
      continue;
    }
    failures.push(signature);
    mkdirSync(reportDir, { recursive: true });
    const file = join(reportDir, `${target.name.replaceAll(/[^a-z0-9-]+/gi, "-")}.json`);
    writeFileSync(
      file,
      JSON.stringify({ signature, seed, input: finding.input, error: String(finding.error) }, null, 2),
    );
    console.error(`error: new finding in ${target.name}: ${signature}`);
  }

  if (failures.length > 0) return 1;
  console.log(`fuzz: ${TARGETS.length} targets clean (seed ${seed})`);
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
