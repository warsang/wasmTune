import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export


class FakeTokenizer:
    def save_pretrained(self, out):
        Path(out, "tokenizer.json").write_text("{}")


class FakeModel:
    def merge_and_unload(self):
        return self

    def save_pretrained(self, out):
        Path(out, "model.bin").write_bytes(b"weights")


class FakePeftModel:
    @classmethod
    def from_pretrained(cls, base, adapters):
        return FakeModel()


def fake_modules():
    peft = types.ModuleType("peft")
    peft.PeftModel = FakePeftModel
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda name, revision=None: FakeModel()
    )
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda name, revision=None: FakeTokenizer()
    )
    return {"peft": peft, "transformers": transformers}


class ExportTests(unittest.TestCase):
    def test_merges_adapters_when_peft_is_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp, "out")
            argv = ["export.py", "--adapters", "adapters", "--base", "base/model", "--out", str(out)]
            with mock.patch.object(sys, "argv", argv), mock.patch.dict(sys.modules, fake_modules()):
                export.main()
            report = json.loads(Path(out, "export.report.json").read_text())
            self.assertEqual(report["status"], "merged")
            self.assertTrue(Path(out, "model.bin").exists())
            self.assertTrue(Path(out, "tokenizer.json").exists())

    def test_reports_a_skipped_merge_when_peft_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp, "out")
            argv = ["export.py", "--adapters", "adapters", "--base", "base/model", "--out", str(out)]
            with mock.patch.object(sys, "argv", argv), mock.patch.dict(sys.modules, {"peft": None}):
                export.main()
            report = json.loads(Path(out, "export.report.json").read_text())
            self.assertTrue(report["status"].startswith("merge-skipped:"))
            self.assertEqual(report["base"], "base/model")


if __name__ == "__main__":
    unittest.main()
