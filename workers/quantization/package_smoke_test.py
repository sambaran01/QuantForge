"""Build-time offline smoke test for the standalone Windows worker bundle."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import onnx
import numpy as np
from onnx import TensorProto, helper


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: package_smoke_test.py WORKER_EXE")
    worker = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="quantforge-packaged-worker-") as temporary:
        root = Path(temporary)
        model_path = root / "input.onnx"
        output_directory = root / "output"
        output_directory.mkdir()
        input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])
        output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])
        weights = helper.make_tensor("weights", TensorProto.FLOAT, [3, 2], [1, -2, 3, 4, -5, 6])
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["input", "weights"], ["output"], name="projection")],
            "packaged-worker-smoke",
            [input_info],
            [output_info],
            [weights],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        onnx.checker.check_model(model)
        onnx.save(model, model_path)
        request = {
            "protocol_version": 1,
            "request_id": "packaged-worker-smoke",
            "operation": "quantize_dynamic",
            "inputs": {
                "model_path": str(model_path),
                "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            },
            "settings": {
                "per_channel": False,
                "reduce_range": False,
                "op_types_to_quantize": ["MatMul"],
                "nodes_to_exclude": [],
            },
            "limits": {"timeout_seconds": 300},
            "output_dir": str(output_directory),
        }
        environment = os.environ.copy()
        for name in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"):
            environment.pop(name, None)
        process = subprocess.run(
            [str(worker)],
            input=(json.dumps(request, separators=(",", ":")) + "\n").encode(),
            capture_output=True,
            check=False,
            env=environment,
            timeout=300,
            cwd=root,
        )
        if process.returncode != 0:
            raise RuntimeError(f"packaged worker exited with code {process.returncode}")
        lines = process.stdout.splitlines()
        if len(lines) != 1:
            raise RuntimeError("packaged worker did not return exactly one protocol line")
        response = json.loads(lines[0])
        if response.get("status") != "ok" or response.get("request_id") != request["request_id"]:
            raise RuntimeError(f"packaged worker rejected the smoke request: {response!r}")
        result = response["result"]
        if result.get("runtime_version") != "1.30.0" or result.get("quantized_operator_count", 0) < 1:
            raise RuntimeError("packaged worker did not create an ONNX Runtime 1.30.0 INT8 operator")
        quantized_path = Path(result["model_path"])
        onnx.checker.check_model(str(quantized_path), full_check=True)
        if hashlib.sha256(quantized_path.read_bytes()).hexdigest() != result["model_sha256"]:
            raise RuntimeError("packaged worker returned an incorrect output digest")

        calibration_dir = root / "calibration"
        calibration_dir.mkdir()
        sample_path = calibration_dir / "sample.f32"
        sample_path.write_bytes(np.asarray([[0.1, 0.2, 0.3]], dtype="<f4").tobytes())
        contract_path = root / "calibration-v1.json"
        contract_path.write_text(json.dumps({
            "schema_version": 1,
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "dataset_id": "packaged-smoke-v1", "split": "calibration",
            "preprocessing": {"id": "packaged-smoke-f32-v1", "metadata": {"layout": "row-major"}},
            "tensors": [{"name": "input", "shape": [1, 3], "dtype": "float32"}],
            "input_contract": {"schema_version": 1, "dataset_id": "packaged-smoke-v1", "partition": "calibration", "manifest_sha256": None, "tensors": [{"name": "input", "element_type": "float32", "shape": [1, 3]}], "feature_order": "row_major", "preprocessing": {"id": "packaged-smoke-f32-v1", "operations": []}, "missing_values": "reject", "categorical_encodings": {}},
            "samples": [{"id": "cal-1", "input_sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(), "inputs": {"input": {
                "path": "calibration/sample.f32",
                "sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
            }}}],
        }), encoding="utf-8")
        static_output = root / "static-output"
        static_output.mkdir()
        static_request = {
            "protocol_version": 1,
            "request_id": "packaged-static-worker-smoke",
            "operation": "quantize_static",
            "inputs": {
                "model_path": str(model_path),
                "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "calibration_contract_path": str(contract_path),
            },
            "settings": {"quant_format": "QDQ", "calibration_method": "MinMax",
                         "per_channel": False, "reduce_range": False, "op_types_to_quantize": ["MatMul"]},
            "limits": {"timeout_seconds": 300},
            "output_dir": str(static_output),
        }
        process = subprocess.run(
            [str(worker)], input=(json.dumps(static_request, separators=(",", ":")) + "\n").encode(),
            capture_output=True, check=False, env=environment, timeout=300, cwd=root,
        )
        if process.returncode != 0:
            raise RuntimeError(f"packaged static worker exited with code {process.returncode}")
        response = json.loads(process.stdout.splitlines()[0])
        if response.get("status") != "ok" or response.get("request_id") != static_request["request_id"]:
            raise RuntimeError(f"packaged static worker rejected the smoke request: {response!r}")
        static_result = response["result"]
        static_model_path = Path(static_result["model_path"])
        onnx.checker.check_model(str(static_model_path), full_check=True)
        if static_result.get("method") != "static_int8" or "QuantizeLinear" not in static_result.get("quantized_node_types", []):
            raise RuntimeError("packaged worker did not create the expected static QDQ operators")
        if hashlib.sha256(static_model_path.read_bytes()).hexdigest() != static_result["model_sha256"]:
            raise RuntimeError("packaged static worker returned an incorrect output digest")
    print("Standalone ONNX Runtime 1.30.0 quantization smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
