import js from "@eslint/js";
import globals from "globals";
import reactHooks from "eslint-plugin-react-hooks";
import localRules from "./scripts/eslint-local-rules.mjs";

export default [
  {
    ignores: [
      "node_modules/**",
      "dist-demo/**",
      "demo/public/models/**",
      "**/.finetune*/**",
      "**/.onnx-venv/**",
      "unsloth_compiled_cache/**",
      "python/**",
      "export/**",
      "reports/**",
      "coverage/**",
      "**/*.svelte",
      "**/*.vue",
    ],
  },
  js.configs.recommended,
  {
    files: ["**/*.mjs", "**/*.js", "**/*.jsx"],
    plugins: { local: localRules },
    languageOptions: {
      ecmaVersion: 2024,
      sourceType: "module",
      parserOptions: { ecmaFeatures: { jsx: true } },
      globals: {
        ...globals.node,
        ...globals.browser,
        ...globals.worker,
        ...globals.serviceworker,
      },
    },
    rules: {
      "local/no-comments": "error",
      "no-unused-vars": ["error", { args: "none", caughtErrors: "none", ignoreRestSiblings: true }],
      "no-empty": ["error", { allowEmptyCatch: true }],
      "no-constant-condition": ["error", { checkLoops: false }],
      eqeqeq: ["error", "smart"],
      "prefer-const": "error",
      "no-var": "error",
    },
  },
  {
    files: ["**/*.jsx"],
    plugins: { "react-hooks": reactHooks },
    rules: {
      "react-hooks/rules-of-hooks": "error",
      "react-hooks/exhaustive-deps": "error",
    },
  },
  {
    files: ["test/**/*.mjs", "spec/**/*.mjs", "fuzz/**/*.mjs", "scripts/**/*.mjs"],
    rules: {
      "no-unused-vars": ["error", { args: "none", caughtErrors: "none", ignoreRestSiblings: true }],
    },
  },
];
