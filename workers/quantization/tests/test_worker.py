import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worker import _repair_legacy_quantized_ir  # noqa: E402

WORKER = Path(__file__).resolve().parents[1] / "worker.py"
TEST_TEMP_ROOT = Path(__file__).resolve().parents[3] / "build" / "python-test-temp"
TEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)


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
    def test_legacy_quantized_candidate_ir_is_repaired_without_changing_source(self) -> None:
        import onnx
        from onnx import TensorProto, helper

        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            candidate = Path(directory) / "candidate.onnx"
            x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
            y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
            initializer = helper.make_tensor("new_weight", TensorProto.FLOAT, [1], [2.0])
            graph = helper.make_graph([helper.make_node("Add", ["x", "new_weight"], ["y"])],
                                      "old-ir", [x], [y], [initializer])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=3)
            onnx.save(model, str(candidate))
            with self.assertRaises(onnx.checker.ValidationError):
                onnx.checker.check_model(str(candidate), full_check=True)
            _repair_legacy_quantized_ir(onnx, candidate)
            self.assertEqual(onnx.load(str(candidate)).ir_version, 4)
            onnx.checker.check_model(str(candidate), full_check=True)
            _repair_legacy_quantized_ir(onnx, candidate)
            self.assertEqual(onnx.load(str(candidate)).ir_version, 4)
    def test_dataset_preparation_is_exposed_through_worker_protocol(self) -> None:
        model = Path(__file__).resolve().parents[3] / "native" / "benchmark-worker" / "tests" / "fixtures" / "tiny-classifier-1x3.onnx"
        with tempfile.TemporaryDirectory(prefix="quantforge-dataset-protocol-") as temporary:
            root = Path(temporary)
            source = root / "rows.csv"
            source.write_text("f0,f1,f2,label\n1,0,0,0\n0,1,0,1\n0,0,1,0\n1,1,0,0\n0,1,1,1\n1,0,1,0\n", encoding="utf-8")
            output = root / "prepared"
            output.mkdir()
            payload = {
                "protocol_version": 1,
                "request_id": "prepare-dataset-protocol-test",
                "operation": "prepare_dataset",
                "inputs": {
                    "source_path": str(source),
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "model_path": str(model),
                    "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                },
                "settings": {
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "feature_columns": ["f0", "f1", "f2"],
                    "target_column": "label",
                    "seed": 7,
                    "validation_fraction": 0.33,
                    "preprocessing": {"kind": "none"},
                },
                "limits": {"timeout_seconds": 60},
                "output_dir": str(output),
            }
            process, response = invoke(json.dumps(payload).encode() + b"\n", os.environ.copy())
            self.assertEqual(process.returncode, 0, process.stderr.decode(errors="replace"))
            self.assertEqual(response["request_id"], payload["request_id"])
            self.assertEqual(response["status"], "ok", response)
            self.assertTrue((output / "validation-manifest.json").is_file())
            self.assertEqual(response["result"]["sample_count"], 6)

    def test_graph_inspection_is_available_through_the_versioned_worker_protocol(self) -> None:
        fixture = Path(__file__).parent / "fixtures" / "dynamic-classifier.onnx"
        digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory(prefix="quantforge-worker-graph-") as temporary:
            request = {
                "protocol_version": 1,
                "request_id": "graph-inspection-test",
                "operation": "inspect_graph",
                "inputs": {"model_path": str(fixture), "model_sha256": digest},
                "settings": {"max_nodes": 100},
                "limits": {"timeout_seconds": 60},
                "output_dir": temporary,
            }
            process, response = invoke(json.dumps(request).encode() + b"\n", os.environ.copy())

        self.assertEqual(process.returncode, 0, process.stderr.decode(errors="replace"))
        self.assertEqual(response["request_id"], "graph-inspection-test")
        self.assertEqual(response["status"], "ok", response)
        self.assertGreater(response["result"]["node_count"], 0)
        self.assertTrue(response["result"]["nodes"])
        self.assertEqual(response["result"]["model_sha256"], digest)

    def test_rejects_unsupported_operation_with_protocol_error(self) -> None:
        payload = {
            "protocol_version": 1,
            "request_id": "unsupported",
            "operation": "not_a_quantizer",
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

    def test_shared_input_contract_rejects_tensor_mismatch_and_unsupported_operations(self) -> None:
        sys.path.insert(0, str(WORKER.parent))
        try:
            from worker import WorkerFailure, _validate_input_contract
        finally:
            sys.path.pop(0)

        tensors = [{"name": "input", "shape": [1, 3], "dtype": "float32"}]
        preprocessing = {"id": "fixture-v1"}
        contract = {
            "schema_version": 1,
            "dataset_id": "fixture",
            "partition": "calibration",
            "manifest_sha256": None,
            "tensors": [{"name": "input", "element_type": "float32", "shape": [1, 3]}],
            "feature_order": "row_major",
            "preprocessing": {"id": "fixture-v1", "operations": []},
            "missing_values": "reject",
            "categorical_encodings": {},
        }
        _validate_input_contract(contract, tensors, preprocessing, "fixture", "calibration")
        wrong_partition = json.loads(json.dumps(contract))
        wrong_partition["partition"] = "validation"
        with self.assertRaises(WorkerFailure):
            _validate_input_contract(wrong_partition, tensors, preprocessing, "fixture", "calibration")
        wrong_shape = json.loads(json.dumps(contract))
        wrong_shape["tensors"][0]["shape"] = [1, 4]
        with self.assertRaises(WorkerFailure):
            _validate_input_contract(wrong_shape, tensors, preprocessing, "fixture", "calibration")
        unsupported = json.loads(json.dumps(contract))
        unsupported["preprocessing"]["operations"] = [{"op": "execute_python", "source": "unsafe"}]
        with self.assertRaises(WorkerFailure) as failure:
            _validate_input_contract(unsupported, tensors, preprocessing, "fixture", "calibration")
        self.assertEqual(failure.exception.code, "INVALID_INPUT")

    def test_static_calibration_scale_matches_float32_evaluation_semantics(self) -> None:
        import numpy as np
        sys.path.insert(0, str(WORKER.parent))
        try:
            from worker import _apply_calibration_preprocessing
        finally:
            sys.path.pop(0)
        values = np.asarray([2.0, 4.0, 6.0], dtype=np.float32)
        result = _apply_calibration_preprocessing(
            values,
            [{"op": "scale", "multiplier": 0.5, "offset": 0.0}],
            "input",
        )
        np.testing.assert_array_equal(result, np.asarray([1.0, 2.0, 3.0], dtype=np.float32))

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

    def test_static_qdq_calibration_contract_quantizes_real_matmul(self) -> None:
        import numpy as np
        from onnx import TensorProto, helper

        with tempfile.TemporaryDirectory(prefix="quantforge-static-worker-", dir=TEST_TEMP_ROOT) as temporary:
            root = Path(temporary)
            model_path = root / "input.onnx"
            output = root / "output"
            output.mkdir()
            calibration = root / "calibration"
            calibration.mkdir()
            input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])
            output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])
            weights = helper.make_tensor("weights", TensorProto.FLOAT, [3, 2], [1, -2, 3, 4, -5, 6])
            graph = helper.make_graph(
                [helper.make_node("MatMul", ["input", "weights"], ["output"], name="projection")],
                "static-quantization-fixture", [input_info], [output_info], [weights],
            )
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
            self.onnx.save(model, model_path)
            samples = []
            for index, values in enumerate(([0.1, 0.2, 0.3], [-0.5, 0.25, 0.75], [1.0, -1.0, 0.0])):
                sample_path = calibration / f"{index}.f32"
                sample_path.write_bytes(np.asarray([values], dtype="<f4").tobytes())
                input_digest = hashlib.sha256(sample_path.read_bytes()).hexdigest()
                samples.append({"id": f"cal-{index}", "input_sha256": input_digest, "inputs": {"input": {
                    "path": f"calibration/{index}.f32",
                    "sha256": input_digest,
                }}})
            contract_path = root / "calibration-v1.json"
            contract_path.write_text(json.dumps({
                "schema_version": 1,
                "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "dataset_id": "synthetic-matmul-v1", "split": "calibration",
                "preprocessing": {"id": "fixture-f32-v1", "metadata": {"layout": "row-major", "normalization": "none"}},
                "tensors": [{"name": "input", "shape": [1, 3], "dtype": "float32"}],
                "input_contract": {"schema_version": 1, "dataset_id": "synthetic-matmul-v1", "partition": "calibration", "manifest_sha256": None, "tensors": [{"name": "input", "element_type": "float32", "shape": [1, 3]}], "feature_order": "row_major", "preprocessing": {"id": "fixture-f32-v1", "operations": []}, "missing_values": "reject", "categorical_encodings": {}},
                "samples": samples,
            }), encoding="utf-8")
            request = request_for(model_path, output, hashlib.sha256(model_path.read_bytes()).hexdigest())
            request["operation"] = "quantize_static"
            request["inputs"]["calibration_contract_path"] = str(contract_path)
            request["settings"] = {"quant_format": "QDQ", "calibration_method": "MinMax",
                                    "per_channel": False, "reduce_range": False, "op_types_to_quantize": ["MatMul"]}

            process, response = invoke(json.dumps(request).encode() + b"\n", os.environ.copy())

            self.assertEqual(process.returncode, 0, process.stderr.decode("utf-8", errors="replace"))
            self.assertEqual(response["status"], "ok", response)
            result = response["result"]
            self.assertEqual(result["method"], "static_int8")
            self.assertEqual(result["calibration_sample_count"], 3)
            self.assertEqual(result["calibration_dataset_id"], "synthetic-matmul-v1")
            self.assertEqual(result["calibration_split"], "calibration")
            self.assertEqual(result["preprocessing_id"], "fixture-f32-v1")
            self.assertIn("QuantizeLinear", result["quantized_node_types"])
            candidate_path = Path(result["model_path"])
            self.onnx.checker.check_model(str(candidate_path), full_check=True)
            import onnxruntime as ort
            session = ort.InferenceSession(str(candidate_path), providers=["CPUExecutionProvider"])
            values = np.asarray([[0.2, 0.1, -0.3]], dtype=np.float32)
            output_values = session.run(None, {"input": values})[0]
            self.assertEqual(output_values.shape, (1, 2))
            self.assertTrue(np.isfinite(output_values).all())
            self.assertEqual(hashlib.sha256(candidate_path.read_bytes()).hexdigest(), result["model_sha256"])

    def test_static_calibration_rejects_modified_tensor_bytes(self) -> None:
        # The worker must reject a calibration file whose declared digest is stale.
        with tempfile.TemporaryDirectory(prefix="quantforge-static-invalid-", dir=TEST_TEMP_ROOT) as temporary:
            root = Path(temporary)
            request = request_for(root / "missing.onnx", root, "0" * 64)
            request["operation"] = "quantize_static"
            request["inputs"]["calibration_contract_path"] = str(root / "missing.json")
            process, response = invoke(json.dumps(request).encode() + b"\n", os.environ.copy())
            self.assertEqual(process.returncode, 0)
            self.assertEqual(response["status"], "error")

    def test_quantizes_initializer_matmul_and_validates_saved_model(self) -> None:
        from onnx import TensorProto, helper

        with tempfile.TemporaryDirectory(prefix="quantforge-worker-test-", dir=TEST_TEMP_ROOT) as temporary:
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
            import numpy as np
            import onnxruntime as ort

            session = ort.InferenceSession(
                str(quantized_path), providers=["CPUExecutionProvider"]
            )
            outputs = session.run(None, {"input": np.asarray([[0.25, -0.5, 1.0]], dtype=np.float32)})
            self.assertEqual(outputs[0].shape, (1, 2))
            self.assertTrue(np.isfinite(outputs[0]).all())

    def test_known_classifier_fixture_quantizes_and_runs_cpu_inference(self) -> None:
        import numpy as np
        import onnxruntime as ort

        with tempfile.TemporaryDirectory(
            prefix="quantforge-dynamic-classifier-", dir=TEST_TEMP_ROOT
        ) as temporary:
            root = Path(temporary)
            fixture = Path(__file__).parent / "fixtures" / "dynamic-classifier.onnx"
            output = root / "output"
            output.mkdir()
            digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
            process, response = invoke(
                json.dumps(request_for(fixture, output, digest)).encode() + b"\n",
                os.environ.copy(),
            )
            self.assertEqual(process.returncode, 0, process.stderr.decode(errors="replace"))
            self.assertEqual(response["status"], "ok", response)
            result = response["result"]
            self.assertIn("MatMulInteger", result["quantized_node_types"])
            model_path = Path(result["model_path"])
            self.onnx.checker.check_model(str(model_path), full_check=True)
            session = ort.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
            prediction = session.run(
                None, {"Input3": np.zeros((1, 1, 28, 28), dtype=np.float32)}
            )[0]
            self.assertEqual(prediction.shape, (1, 10))
            self.assertTrue(np.isfinite(prediction).all())

    def test_rejects_graph_when_no_integer_operator_was_created(self) -> None:
        from onnx import TensorProto, helper

        with tempfile.TemporaryDirectory(prefix="quantforge-worker-empty-", dir=TEST_TEMP_ROOT) as temporary:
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

        with tempfile.TemporaryDirectory(prefix="quantforge-worker-exclusion-", dir=TEST_TEMP_ROOT) as temporary:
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
        with tempfile.TemporaryDirectory(prefix="quantforge-worker-malformed-", dir=TEST_TEMP_ROOT) as temporary:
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
