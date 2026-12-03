import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train_mlx


class TemplateTokenizer:
    chat_template = "template"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return "|".join(message["content"] for message in messages)


class FailingTokenizer:
    chat_template = "template"

    def apply_chat_template(self, messages, **kwargs):
        raise RuntimeError("broken template")


def fake_transformers(tokenizer):
    module = types.ModuleType("transformers")
    module.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda model_id, **kwargs: tokenizer)
    return {"transformers": module}


class RenderMessagesTests(unittest.TestCase):
    def test_uses_the_chat_template(self):
        self.assertEqual(
            train_mlx.render_messages([{"role": "user", "content": "hi"}], TemplateTokenizer(), "sys"),
            "sys|hi",
        )

    def test_falls_back_without_a_tokenizer(self):
        self.assertEqual(
            train_mlx.render_messages([{"role": "user", "content": "hi"}]),
            "<|user|>\nhi\n",
        )

    def test_falls_back_when_the_template_raises(self):
        self.assertEqual(
            train_mlx.render_messages([{"role": "user", "content": "hi"}], FailingTokenizer()),
            "<|user|>\nhi\n",
        )


class TokenizerTests(unittest.TestCase):
    def test_loads_a_tokenizer_when_available(self):
        tokenizer = TemplateTokenizer()
        with mock.patch.dict(sys.modules, fake_transformers(tokenizer)):
            self.assertIs(train_mlx.mlx_tokenizer("m"), tokenizer)

    def test_returns_none_when_loading_fails(self):
        module = types.ModuleType("transformers")

        def explode(model_id, **kwargs):
            raise RuntimeError("offline")

        module.AutoTokenizer = types.SimpleNamespace(from_pretrained=explode)
        with mock.patch.dict(sys.modules, {"transformers": module}):
            self.assertIsNone(train_mlx.mlx_tokenizer("m"))


class LoraTests(unittest.TestCase):
    def test_writes_the_dataset_and_runs_mlx_lm(self):
        rows = [{"messages": [{"role": "user", "content": f"q{i}"}]} for i in range(5)]
        cfg = {"model": "m", "batchSize": 2, "epochs": 1, "lr": 0.001, "maxSeqLen": 128,
               "gradAccum": 1, "numLayers": 4, "maxSteps": 0}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            sys.modules, fake_transformers(TemplateTokenizer())
        ), mock.patch("subprocess.run") as run:
            train_mlx.run_mlx_lm_lora(cfg, rows, tmp)
            train = Path(tmp, "mlx_data", "train.jsonl").read_text().splitlines()
            valid = Path(tmp, "mlx_data", "valid.jsonl").read_text().splitlines()
            report = json.loads(Path(tmp, "train.report.json").read_text())
        self.assertTrue(train)
        self.assertTrue(valid)
        self.assertEqual(report["backend"], "mlx-lm")
        run.assert_called_once()
        command = run.call_args.args[0]
        self.assertIn("mlx_lm", command)
        self.assertTrue(any(part.startswith("--iters") for part in command))

    def test_honours_max_steps_and_gradient_checkpointing(self):
        cfg = {"model": "m", "maxSteps": 7, "gradCheckpoint": True}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            sys.modules, fake_transformers(TemplateTokenizer())
        ), mock.patch("subprocess.run") as run:
            train_mlx.run_mlx_lm_lora(cfg, [{"messages": [{"role": "user", "content": "x"}]}], tmp)
            command = run.call_args.args[0]
        self.assertEqual(command[command.index("--iters") + 1], "7")
        self.assertIn("--grad-checkpoint", command)


class MainTests(unittest.TestCase):
    def test_exits_when_mlx_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Path(tmp, "args.json")
            args.write_text(json.dumps({"model": "m", "outDir": tmp}))
            with mock.patch.object(sys, "argv", ["train_mlx.py", "--args-json", str(args)]), mock.patch.dict(
                sys.modules, {"mlx": None}
            ):
                with self.assertRaises(SystemExit) as raised:
                    train_mlx.main()
            self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
