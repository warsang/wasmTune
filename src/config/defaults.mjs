export const CONFIG_NAMES = [
  "wasmtune.config.json",
  "wasmtune.config.js",
  "wasmtune.config.mjs",
  "finetune.config.json",
  "finetune.config.js",
  "finetune.config.mjs",
];

export const VALID_METHODS = new Set(["sft", "dpo", "orpo", "grpo"]);
export const VALID_BACKENDS = new Set(["auto", "unsloth", "mlx"]);

export const DEFAULT_RAG = {
  enabled: false,
  embedder: "lexical",
  transformersModel: "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
  dtype: "q8",
  topK: 4,
  minScore: 0.05,
  maxChars: 1200,
  overlap: 150,
  minChars: 200,
  indexFile: "rag-index.json",
  scope: "public",
};

export function defaultConfig() {
  return {
    dataDir: "./docs",
    model: "Qwen/Qwen2.5-1.5B-Instruct",
    method: "sft",
    training: {
      backend: "auto",
      lora: { r: 16, alpha: 16, dropout: 0.05, targetModules: "auto" },
      quantization: "q4",
      epochs: 2,
      batchSize: 2,
      gradAccum: 4,
      lr: 0.0002,
      maxSeqLen: 2048,
      seed: 42,
      maxSteps: 0,
    },
    dpo: { pairsFile: "./.finetune/dpo_pairs.jsonl", beta: 0.1 },
    grpo: { rewardFile: "./rewards.py", numGenerations: 4 },
    output: { dir: "./.finetune", webDir: "./public/models" },
  };
}
