import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dedupe_onnx


class FakeInitializer:
    def __init__(self, name, data_type=1, dims=(2,), raw_data=b"x"):
        self.name = name
        self.data_type = data_type
        self.dims = dims
        self.raw_data = raw_data


class FakeNumpyHelper:
    @staticmethod
    def to_array(initializer):
        if initializer.name == "broken":
            raise ValueError("unreadable")
        return types.SimpleNamespace(tobytes=lambda: initializer.raw_data)


class TensorKeyTests(unittest.TestCase):
    def test_same_bytes_produce_the_same_key(self):
        left = dedupe_onnx.tensor_key(FakeInitializer("a", raw_data=b"1"), FakeNumpyHelper)
        right = dedupe_onnx.tensor_key(FakeInitializer("b", raw_data=b"1"), FakeNumpyHelper)
        self.assertEqual(left, right)

    def test_different_bytes_produce_different_keys(self):
        left = dedupe_onnx.tensor_key(FakeInitializer("a", raw_data=b"1"), FakeNumpyHelper)
        right = dedupe_onnx.tensor_key(FakeInitializer("b", raw_data=b"2"), FakeNumpyHelper)
        self.assertNotEqual(left, right)

    def test_falls_back_to_name_when_the_tensor_is_unreadable(self):
        left = dedupe_onnx.tensor_key(FakeInitializer("broken", raw_data=b""), FakeNumpyHelper)
        right = dedupe_onnx.tensor_key(FakeInitializer("other", raw_data=b""), FakeNumpyHelper)
        self.assertNotEqual(left, right)


class DedupeTests(unittest.TestCase):
    def test_merges_byte_identical_initializers(self):
        graph = types.SimpleNamespace(
            initializer=[
                FakeInitializer("a", raw_data=b"1"),
                FakeInitializer("b", raw_data=b"1"),
                FakeInitializer("c", raw_data=b"2"),
            ],
            node=[types.SimpleNamespace(input=["a", "b", "c"])],
        )
        model = types.SimpleNamespace(graph=graph)
        onnx = types.ModuleType("onnx")
        onnx.load = lambda src, load_external_data=True: model
        onnx.save = lambda model, dst, **kwargs: Path(dst).write_bytes(b"model")
        numpy_helper = types.ModuleType("onnx.numpy_helper")
        numpy_helper.to_array = FakeNumpyHelper.to_array
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "src.onnx")
            target = Path(tmp, "dst.onnx")
            source.write_bytes(b"model")
            with mock.patch.dict(sys.modules, {"onnx": onnx, "onnx.numpy_helper": numpy_helper}):
                report = dedupe_onnx.dedupe(str(source), str(target))
            self.assertEqual(report["merged"], 1)
            self.assertEqual(report["before"], 3)
            self.assertEqual(report["after"], 2)
            self.assertEqual(graph.node[0].input, ["a", "a", "c"])
            self.assertTrue(target.exists())


class MainTests(unittest.TestCase):
    def test_skips_loudly_without_onnx(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["dedupe_onnx.py", "--model", "in.onnx", "--out", str(Path(tmp, "out.onnx"))]
            with mock.patch.object(sys, "argv", argv), mock.patch.dict(sys.modules, {"onnx": None}):
                self.assertEqual(dedupe_onnx.main(), 0)


if __name__ == "__main__":
    unittest.main()
