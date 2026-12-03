import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import {
  venvPaths,
  pipCommand,
  torchIsCuda,
  ensureVenv,
  runTrainer,
  runPython,
  PKG_ROOT,
} from "../src/train/venv.mjs";

async function withEnv(name, value, run) {
  const saved = process.env[name];
  try {
    if (value === undefined) delete process.env[name];
    else process.env[name] = value;
    return await run();
  } finally {
    if (saved === undefined) delete process.env[name];
    else process.env[name] = saved;
  }
}

function withVenvPy(outDir) {
  const { py } = venvPaths(outDir);
  mkdirSync(dirname(py), { recursive: true });
  writeFileSync(py, "");
  return py;
}

async function quiet(run) {
  const saved = console.error;
  console.error = () => {};
  try {
    return await run();
  } finally {
    console.error = saved;
  }
}

test("venvPaths uses the output dir and honours FINETUNE_VENV", async () => {
  const out = mkdtempSync(join(tmpdir(), "wt-venv-"));
  try {
    const paths = venvPaths(out);
    assert.equal(paths.venv, join(out, ".finetune-venv"));
    assert.match(paths.py, /python(\.exe)?$/);
    await withEnv("FINETUNE_VENV", out, () => {
      assert.equal(venvPaths(out).venv, out);
    });
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});

test("pipCommand prefers the venv python and falls back to python3", () => {
  const out = mkdtempSync(join(tmpdir(), "wt-pip-"));
  try {
    assert.deepEqual(pipCommand(out, ["install", "x"]), {
      cmd: "python3",
      args: ["-m", "pip", "install", "x"],
    });
    const py = withVenvPy(out);
    assert.deepEqual(pipCommand(out, ["install", "x"]), {
      cmd: py,
      args: ["-m", "pip", "install", "x"],
    });
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});

test("torchIsCuda reads the probe and swallows failures", () => {
  const out = mkdtempSync(join(tmpdir(), "wt-torch-"));
  try {
    assert.equal(torchIsCuda(out), false);
    withVenvPy(out);
    assert.equal(torchIsCuda(out, { exec: () => "True\n" }), true);
    assert.equal(torchIsCuda(out, { exec: () => "False\n" }), false);
    assert.equal(
      torchIsCuda(out, {
        exec: () => {
          throw new Error("boom");
        },
      }),
      false,
    );
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});

test("ensureVenv creates and reuses the venv", async () => {
  const out = mkdtempSync(join(tmpdir(), "wt-ensure-"));
  const calls = [];
  const runner = async (cmd, args, options) => calls.push([cmd, args, options]);
  try {
    await quiet(() =>
      withEnv("FINETUNE_SKIP_INSTALL", "1", () =>
        ensureVenv({ outDir: out, backend: "mlx", cwd: out, python: "python3", runner }),
      ),
    );
    assert.equal(calls.length, 1);
    assert.deepEqual(calls[0][1].slice(0, 2), ["-m", "venv"]);

    mkdirSync(venvPaths(out).venv, { recursive: true });
    calls.length = 0;
    await quiet(() =>
      withEnv("FINETUNE_SKIP_INSTALL", "1", () =>
        ensureVenv({ outDir: out, backend: "mlx", cwd: out, python: "python3", runner }),
      ),
    );
    assert.equal(calls.length, 0);
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});

test("ensureVenv installs torch and fails when CUDA is missing", async () => {
  const out = mkdtempSync(join(tmpdir(), "wt-cuda-"));
  const calls = [];
  const runner = async (cmd, args, options) => calls.push([cmd, args, options]);
  try {
    await quiet(() =>
      withEnv("FINETUNE_SKIP_INSTALL", undefined, async () => {
        await assert.rejects(
          ensureVenv({ outDir: out, backend: "unsloth", cwd: out, python: "python3", runner, isCuda: () => false }),
          /has no CUDA support/,
        );
      }),
    );
    assert.ok(calls.some(([, args]) => args.includes("torch")));

    calls.length = 0;
    await quiet(() =>
      withEnv("FINETUNE_SKIP_INSTALL", undefined, () =>
        ensureVenv({ outDir: out, backend: "unsloth", cwd: out, python: "python3", runner, isCuda: () => true }),
      ),
    );
    assert.ok(calls.some(([, args]) => args.includes("-r")));
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});

test("ensureVenv continues when the pip self-upgrade fails", async () => {
  const out = mkdtempSync(join(tmpdir(), "wt-upgrade-"));
  mkdirSync(venvPaths(out).venv, { recursive: true });
  let first = true;
  const runner = async () => {
    if (first) {
      first = false;
      throw new Error("pip is old");
    }
  };
  try {
    await quiet(() =>
      withEnv("FINETUNE_SKIP_INSTALL", undefined, () =>
        ensureVenv({ outDir: out, backend: "mlx", cwd: out, runner, isCuda: () => true }),
      ),
    );
    assert.equal(first, false);
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});

test("runTrainer and runPython invoke the packaged scripts", async () => {
  const out = mkdtempSync(join(tmpdir(), "wt-run-"));
  const calls = [];
  const runner = async (cmd, args) => calls.push([cmd, args]);
  try {
    await quiet(() => runTrainer({ outDir: out, backend: "mlx", trainerArgs: ["--x"], cwd: out, runner }));
    await quiet(() => runTrainer({ outDir: out, backend: "unsloth", cwd: out, runner }));
    await quiet(() => runPython({ outDir: out, script: "python/eval_lm.py", args: ["--y"], cwd: out, runner }));
    await quiet(() => runPython({ outDir: out, script: join(tmpdir(), "abs.py"), cwd: out, runner }));
    assert.equal(calls[0][0], "python3");
    assert.match(calls[0][1][0], /train_mlx\.py$/);
    assert.deepEqual(calls[0][1].slice(1), ["--x"]);
    assert.match(calls[1][1][0], /train_unsloth\.py$/);
    assert.equal(calls[2][1][0], join(PKG_ROOT, "python", "eval_lm.py"));
    assert.deepEqual(calls[2][1].slice(1), ["--y"]);
    assert.equal(calls[3][1][0], join(tmpdir(), "abs.py"));
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});
