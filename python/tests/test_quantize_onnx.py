import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import quantize_onnx


def fake_runtime():
    runtime = types.ModuleType("onnxruntime")
    quantization = types.ModuleType("onnxruntime.quantization")
    quantization.QuantType = types.SimpleNamespace(QInt4="qint4", QUInt8="quint8")

    def quantize_dynamic(src, target, **kwargs):
        Path(target).write_bytes(b"quantized")

    quantization.quantize_dynamic = quantize_dynamic
    return {"onnxruntime": runtime, "onnxruntime.quantization": quantization}


class DtypeMapTests(unittest.TestCase):
    def test_aliases_and_filenames_match_transformers_js(self):
        self.assertEqual(quantize_onnx.DTYPE_ALIAS["q4f16"], "q4")
        self.assertEqual(quantize_onnx.DTYPE_ALIAS["int8"], "q8")
        self.assertEqual(quantize_onnx.DTYPE_FILE["q4"], "model_q4.onnx")
        self.assertEqual(quantize_onnx.DTYPE_FILE["q8"], "model_quantized.onnx")


class QuantizeTests(unittest.TestCase):
    def test_quantizes_each_distinct_supported_dtype(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, fake_runtime()):
            Path(tmp, "model.onnx").write_bytes(b"source")
            report = quantize_onnx.quantize(tmp, ["q4f16", "q4", "q8", "bogus"])
            self.assertEqual([item["dtype"] for item in report["quantized"]], ["q4", "q8"])
            self.assertTrue(Path(tmp, "model_q4.onnx").exists())
            self.assertTrue(Path(tmp, "model_quantized.onnx").exists())

    def test_missing_source_is_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, fake_runtime()):
            report = quantize_onnx.quantize(tmp, ["q4"])
            self.assertEqual(report["quantized"], [])
            self.assertTrue(report["skipped"])

    def test_failed_dtype_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, fake_runtime()):
            Path(tmp, "model.onnx").write_bytes(b"source")
            import onnxruntime.quantization as quantization

            def explode(*args, **kwargs):
                raise RuntimeError("boom")

            with mock.patch.object(quantization, "quantize_dynamic", explode):
                report = quantize_onnx.quantize(tmp, ["q4"])
            self.assertEqual(report["quantized"], [])
            self.assertEqual(report["failed"][0]["dtype"], "q4")


class MainTests(unittest.TestCase):
    def test_skips_loudly_without_onnxruntime(self):
        argv = ["quantize_onnx.py", "--onnx-dir", ".", "--dtypes", "q4"]
        with mock.patch.object(sys, "argv", argv), mock.patch.dict(sys.modules, {"onnxruntime": None}):
            self.assertEqual(quantize_onnx.main(), 0)


if __name__ == "__main__":
    unittest.main()
