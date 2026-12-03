import io
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hf_upload


class FakeApi:
    def __init__(self, token=None):
        self.token = token
        self.calls = []

    def upload_file(self, **kwargs):
        self.calls.append(kwargs)
        return types.SimpleNamespace(oid="oid123")


def fake_hub():
    module = types.ModuleType("huggingface_hub")
    module.HfApi = FakeApi
    return {"huggingface_hub": module}


class UploadTests(unittest.TestCase):
    def test_uploads_and_prints_the_commit_oid(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp, "model.onnx")
            file.write_bytes(b"graph")
            argv = [
                "hf_upload.py", "--file", str(file), "--repo", "org/model",
                "--path-in-repo", "onnx/model.onnx", "--token", "secret", "--revision", "abc",
            ]
            output = io.StringIO()
            with mock.patch.object(sys, "argv", argv), mock.patch.dict(sys.modules, fake_hub()), redirect_stdout(output):
                self.assertEqual(hf_upload.main(), 0)
            self.assertIn("OID oid123", output.getvalue())
            self.assertIn("org/model", output.getvalue())

    def test_missing_hub_package_returns_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp, "model.onnx")
            file.write_bytes(b"graph")
            argv = [
                "hf_upload.py", "--file", str(file), "--repo", "org/model",
                "--path-in-repo", "onnx/model.onnx",
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.dict(sys.modules, {"huggingface_hub": None}):
                self.assertEqual(hf_upload.main(), 3)


if __name__ == "__main__":
    unittest.main()
