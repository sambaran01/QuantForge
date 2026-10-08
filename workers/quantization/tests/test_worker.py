import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WORKER = Path(__file__).resolve().parents[1] / "worker.py"


def request_for(model: Path, output: Path, model_sha256: str) -> dict:
    return {
        "protocol_version": 1,
        "request_id": "python-worker-test",
        "operation": "quantize_dynamic",
        "inputs": {"model_path": str(model), "model_sha256": model_sha256},
        "settings": {
            "per_channel": False,
            "reduce_range": False,
            "op_types_to_quantize": ["MatMul"],
            "nodes_to_exclude": [],
        },
        "limits": {"timeout_seconds": 300},
        "output_dir": str(output),
    }


def invoke(payload: bytes, env: dict[str, str] | None = None) -> tuple[subprocess.CompletedProcess, dict]:
    process = subprocess.run(
        [sys.executable, str(WORKER)],
        input=payload,
        capture_output=True,
        check=False,
        env=env,
        timeout=300,
    )
    response = json.loads(process.stdout.decode("utf-8"))
    return process, response


class WorkerProtocolTests(unittest.TestCase):
    def test_rejects_unsupported_operation_with_protocol_error(self) -> None:
        payload = {
            "protocol_version": 1,
            "request_id": "unsupported",
            "operation": "quantize_static",
            "inputs": {},
            "settings": {},
            "limits": {"timeout_seconds": 30},
            "output_dir": ".",
        }
        process, response = invoke(json.dumps(payload).encode() + b"\n")
        self.assertEqual(process.returncode, 0)
        self.assertEqual(response["request_id"], "unsupported")
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["error"]["code"], "INVALID_INPUT")

    def test_rejects_duplicate_json_keys(self) -> None:
        process, response = invoke(
            b'{"protocol_version":1,"protocol_version":1,"request_id":"duplicate",'
            b'"operation":"quantize_dynamic","inputs":{},"settings":{},'
            b'"limits":{"timeout_seconds":10},"output_dir":"."}\n'
        )
        self.assertEqual(process.returncode, 0)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["error"]["code"], "INVALID_INPUT")


class DynamicQuantizationIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import onnx
            import onnxruntime  # noqa: F401
        except ImportError as error:
            raise unittest.SkipTest(f"pinned ONNX quantization runtime unavailable: {error}")
        cls.onnx = onnx

    def test_quantizes_initializer_matmul_and_validates_saved_model(self) -> None:
        from onnx import TensorProto, helper

        with tempfile.TemporaryDirectory(prefix="quantforge-worker-test-") as temporary:
            root = Path(temporary)
            model_path = root / "input.onnx"
            output = root / "output"
            output.mkdir()
            input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])
            output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])
            weights = helper.make_tensor("weights", TensorProto.FLOAT, [3, 2], [1, -2, 3, 4, -5, 6])
            graph = helper.make_graph(
                [helper.make_node("MatMul", ["input", "weights"], ["output"], name="projection")],
                "dynamic-quantization-fixture",
                [input_info],
                [output_info],
                [weights],
            )
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
            self.onnx.checker.check_model(model)
            self.onnx.save(model, model_path)
            digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            payload = json.dumps(request_for(model_path, output, digest)).encode() + b"\n"

            process, response = invoke(payload, os.environ.copy())

            self.assertEqual(process.returncode, 0, process.stderr.decode("utf-8", errors="replace"))
            self.assertEqual(response["status"], "ok", response)
            result = response["result"]
            self.assertEqual(result["method"], "dynamic_int8")
            self.assertTrue(result["python_version"].startswith("3.12."))
            self.assertGreater(result["quantized_operator_count"], 0)
            quantized_path = Path(result["model_path"])
            self.assertTrue(quantized_path.is_file())
            self.assertEqual(hashlib.sha256(quantized_path.read_bytes()).hexdigest(), result["model_sha256"])
            self.onnx.checker.check_model(str(quantized_path), full_check=True)

    def test_rejects_graph_when_no_integer_operator_was_created(self) -> None:
        from onnx import TensorProto, helper

        with tempfile.TemporaryDirectory(prefix="quantforge-worker-empty-") as temporary:
            root = Path(temporary)
            model_path = root / "input.onnx"
            output = root / "output"
            output.mkdir()
            left = helper.make_tensor_value_info("left", TensorProto.FLOAT, [1, 3])
            right = helper.make_tensor_value_info("right", TensorProto.FLOAT, [3, 2])
            result = helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 2])
            graph = helper.make_graph(
                [helper.make_node("MatMul", ["left", "right"], ["result"], name="unquantizable")],
                "no-constant-weights",
                [left, right],
                [result],
            )
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
            self.onnx.checker.check_model(model)
            self.onnx.save(model, model_path)
            digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            payload = json.dumps(request_for(model_path, output, digest)).encode() + b"\n"

            process, response = invoke(payload, os.environ.copy())

            self.assertEqual(process.returncode, 0)
            self.assertEqual(response["status"], "error")
            self.assertEqual(response["error"]["code"], "UNSUPPORTED_MODEL")
            self.assertFalse((output / "quantized.onnx").exists())

    def test_rejects_unknown_excluded_node_names(self) -> None:
        from onnx import TensorProto, helper

        with tempfile.TemporaryDirectory(prefix="quantforge-worker-exclusion-") as temporary:
            root = Path(temporary)
            model_path = root / "input.onnx"
            output = root / "output"
            output.mkdir()
            left = helper.make_tensor_value_info("left", TensorProto.FLOAT, [1, 3])
            right = helper.make_tensor_value_info("right", TensorProto.FLOAT, [3, 2])
            result = helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 2])
            weights = helper.make_tensor("weights", TensorProto.FLOAT, [3, 2], [1, -2, 3, 4, -5, 6])
            graph = helper.make_graph(
                [helper.make_node("MatMul", ["left", "weights"], ["result"], name="projection")],
                "node-exclusion-fixture",
                [left],
                [result],
                [weights],
            )
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
            self.onnx.save(model, model_path)
            digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            payload = request_for(model_path, output, digest)
            payload["settings"]["nodes_to_exclude"] = ["missing-node"]

            process, response = invoke(json.dumps(payload).encode() + b"\n", os.environ.copy())

            self.assertEqual(process.returncode, 0)
            self.assertEqual(response["status"], "error")
            self.assertEqual(response["error"]["code"], "INVALID_INPUT")
            self.assertFalse((output / "quantized.onnx").exists())

    def test_rejects_malformed_source_as_unsupported_model(self) -> None:
        with tempfile.TemporaryDirectory(prefix="quantforge-worker-malformed-") as temporary:
            root = Path(temporary)
            model_path = root / "invalid.onnx"
            output = root / "output"
            output.mkdir()
            model_path.write_bytes(b"not an ONNX protobuf")
            digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            payload = json.dumps(request_for(model_path, output, digest)).encode() + b"\n"

            process, response = invoke(payload, os.environ.copy())

            self.assertEqual(process.returncode, 0)
            self.assertEqual(response["status"], "error")
            self.assertEqual(response["error"]["code"], "UNSUPPORTED_MODEL")
            self.assertFalse((output / "quantized.onnx").exists())


if __name__ == "__main__":
    unittest.main()
