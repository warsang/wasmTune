import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train_unsloth


class TemplateTokenizer:
    chat_template = "template"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return "|".join(message["content"] for message in messages)


class FailingTokenizer:
    chat_template = "template"

    def apply_chat_template(self, messages, **kwargs):
        raise RuntimeError("broken template")


def fake_datasets():
    module = types.ModuleType("datasets")
    module.Dataset = types.SimpleNamespace(from_list=lambda rows: rows)
    return {"datasets": module}


class LoadArgsTests(unittest.TestCase):
    def test_reads_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "args.json")
            path.write_text(json.dumps({"model": "m"}))
            self.assertEqual(train_unsloth.load_args(str(path)), {"model": "m"})


class RenderMessagesTests(unittest.TestCase):
    def test_uses_the_chat_template(self):
        self.assertEqual(
            train_unsloth.render_messages([{"role": "user", "content": "hi"}], TemplateTokenizer(), "sys"),
            "sys|hi",
        )

    def test_falls_back_without_a_tokenizer(self):
        self.assertEqual(
            train_unsloth.render_messages([{"role": "user", "content": "hi"}]),
            "<|user|>\nhi\n",
        )

    def test_falls_back_when_the_template_raises(self):
        self.assertEqual(
            train_unsloth.render_messages([{"role": "user", "content": "hi"}], FailingTokenizer()),
            "<|user|>\nhi\n",
        )


class DatasetTests(unittest.TestCase):
    def test_sft_rows_become_text(self):
        rows = [{"messages": [{"role": "user", "content": "hi"}]}]
        with mock.patch.dict(sys.modules, fake_datasets()):
            dataset = train_unsloth.to_hf_dataset(rows, "sft")
        self.assertEqual(dataset, [{"text": "<|user|>\nhi\n"}])

    def test_dpo_rows_drop_incomplete_pairs(self):
        rows = [
            {"prompt": "p", "chosen": "c", "rejected": "r"},
            {"prompt": "p", "chosen": "c"},
        ]
        with mock.patch.dict(sys.modules, fake_datasets()):
            dataset = train_unsloth.to_hf_dataset(rows, "dpo")
        self.assertEqual(dataset, [{"prompt": "p", "chosen": "c", "rejected": "r"}])

    def test_grpo_rows_carry_the_reference(self):
        rows = [{"prompt": "p", "reference": "r"}, {"chosen": "c"}]
        with mock.patch.dict(sys.modules, fake_datasets()):
            dataset = train_unsloth.to_hf_dataset(rows, "grpo")
        self.assertEqual(dataset, [{"prompt": "p", "reference": "r"}])


class MainTests(unittest.TestCase):
    def test_exits_when_unsloth_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Path(tmp, "args.json")
            args.write_text(json.dumps({"model": "m", "outDir": tmp}))
            with mock.patch.object(sys, "argv", ["train_unsloth.py", "--args-json", str(args)]), mock.patch.dict(
                sys.modules, {"unsloth": None}
            ):
                with self.assertRaises(SystemExit) as raised:
                    train_unsloth.main()
            self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
