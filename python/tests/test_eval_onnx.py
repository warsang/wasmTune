import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval_onnx


class FakeSessionOptions:
    graph_optimization_level = None


def fake_runtime():
    module = types.ModuleType("onnxruntime")
    module.SessionOptions = FakeSessionOptions
    module.GraphOptimizationLevel = types.SimpleNamespace(ORT_DISABLE_ALL=0)
    module.InferenceSession = lambda *args, **kwargs: None
    return {"onnxruntime": module}


class DtypeMapTests(unittest.TestCase):
    def test_dtype_filenames_are_the_transformers_js_names(self):
        self.assertEqual(eval_onnx.DTYPE_FILE["q8"], "model_quantized.onnx")
        self.assertEqual(eval_onnx.DTYPE_FILE["q4"], "model_q4.onnx")
        self.assertEqual(eval_onnx.DTYPE_FILE["fp16"], "model_fp16.onnx")


class EarlyExitTests(unittest.TestCase):
    def run_main(self, onnx_dir, dtype, modules):
        argv = [
            "eval_onnx.py", "--onnx-dir", str(onnx_dir), "--input-tokens", "in.json",
            "--out", "out.json", "--dtype", dtype,
        ]
        with mock.patch.object(sys, "argv", argv), mock.patch.dict(sys.modules, modules):
            return eval_onnx.main()

    def test_skips_without_onnxruntime(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.run_main(tmp, "q8", {"onnxruntime": None}), 0)

    def test_skips_an_unknown_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.run_main(tmp, "bogus", fake_runtime()), 0)

    def test_skips_a_missing_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.run_main(tmp, "q8", fake_runtime()), 0)

    def test_skips_a_graph_with_missing_external_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "model_quantized.onnx").write_bytes(b"refers to weights.onnx_data")
            self.assertEqual(self.run_main(tmp, "q8", fake_runtime()), 0)


if __name__ == "__main__":
    unittest.main()
