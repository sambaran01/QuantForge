"""Offline QuantForge ONNX Runtime quantization worker (protocol v1)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

MAX_REQUEST_BYTES = 1024 * 1024
MAX_MODEL_BYTES = 16 * 1024 * 1024 * 1024
PROTOCOL_VERSION = 1


class WorkerFailure(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _pairs_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _object(value: Any, required: set[str], optional: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not required.issubset(value) or value.keys() - required - optional:
        raise WorkerFailure("INVALID_INPUT", f"invalid {label} object fields")
    return value


def _hash_file(path: Path) -> tuple[str, int]:
    try:
        metadata = path.stat()
    except OSError as error:
        raise WorkerFailure("INVALID_INPUT", f"cannot access model file: {error}") from error
    if not path.is_file() or metadata.st_size > MAX_MODEL_BYTES:
        raise WorkerFailure("RESOURCE_LIMIT", "model must be a regular file no larger than 16 GiB")
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as source:
            while chunk := source.read(64 * 1024):
                size += len(chunk)
                if size > MAX_MODEL_BYTES:
                    raise WorkerFailure("RESOURCE_LIMIT", "model exceeds the 16 GiB limit")
                digest.update(chunk)
    except OSError as error:
        raise WorkerFailure("INVALID_INPUT", f"cannot read model file: {error}") from error
    if size != metadata.st_size:
        raise WorkerFailure("INVALID_INPUT", "model changed while it was being hashed")
    return digest.hexdigest(), size


def _apply_calibration_preprocessing(array: Any, operations: list[dict[str, Any]], name: str) -> Any:
    import numpy as np

    for operation in operations:
        if operation.get("op") != "scale":
            raise WorkerFailure("UNSUPPORTED_MODEL", "static calibration currently supports only scale preprocessing")
        array = array * np.float32(operation["multiplier"]) + np.float32(operation["offset"])
        if not np.isfinite(array).all():
            raise WorkerFailure("INVALID_INPUT", f"scale preprocessing produced non-finite calibration values for {name}")
    return array


def _string_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, list) or len(value) > 256:
        raise WorkerFailure("INVALID_INPUT", f"{name} must be an array of at most 256 strings")
    if any(not isinstance(item, str) or not item or len(item) > 256 for item in value):
        raise WorkerFailure("INVALID_INPUT", f"{name} contains an invalid string")
    if len(set(value)) != len(value):
        raise WorkerFailure("INVALID_INPUT", f"{name} contains duplicates")
    return value


def _model_has_external_tensors(onnx: Any, model: Any) -> bool:
    def graph_has_external(graph: Any) -> bool:
        tensors = list(graph.initializer)
        for sparse in graph.sparse_initializer:
            tensors.extend((sparse.values, sparse.indices))
        for node in graph.node:
            for attribute in node.attribute:
                if attribute.type == onnx.AttributeProto.TENSOR:
                    tensors.append(attribute.t)
                elif attribute.type == onnx.AttributeProto.TENSORS:
                    tensors.extend(attribute.tensors)
                elif attribute.type == onnx.AttributeProto.GRAPH:
                    if graph_has_external(attribute.g):
                        return True
                elif attribute.type == onnx.AttributeProto.GRAPHS:
                    if any(graph_has_external(nested) for nested in attribute.graphs):
                        return True
        return any(onnx.external_data_helper.uses_external_data(tensor) for tensor in tensors)

    return graph_has_external(model.graph)


def _quantize(request: dict[str, Any]) -> dict[str, Any]:
    inputs = _object(request["inputs"], {"model_path", "model_sha256"}, set(), "inputs")
    settings = _object(
        request["settings"],
        set(),
        {"per_channel", "reduce_range", "op_types_to_quantize", "nodes_to_exclude"},
        "settings",
    )
    if not isinstance(inputs["model_path"], str) or not isinstance(inputs["model_sha256"], str):
        raise WorkerFailure("INVALID_INPUT", "model_path and model_sha256 must be strings")
    model_path = Path(inputs["model_path"]).resolve(strict=True)
    if not model_path.is_file():
        raise WorkerFailure("INVALID_INPUT", "model_path must identify a regular file")
    source_sha256, source_bytes = _hash_file(model_path)
    if inputs["model_sha256"] != source_sha256:
        raise WorkerFailure("INVALID_INPUT", "source model SHA-256 does not match the request")

    for name in ("per_channel", "reduce_range"):
        if name in settings and type(settings[name]) is not bool:
            raise WorkerFailure("INVALID_INPUT", f"{name} must be boolean")
    op_types = _string_list(settings.get("op_types_to_quantize", []), "op_types_to_quantize")
    excluded_nodes = _string_list(settings.get("nodes_to_exclude", []), "nodes_to_exclude")
    output_dir = Path(request["output_dir"]).resolve(strict=True)
    if not output_dir.is_dir():
        raise WorkerFailure("INVALID_INPUT", "output_dir must be an existing directory")
    destination = output_dir / "quantized.onnx"
    if destination == model_path:
        raise WorkerFailure("INVALID_INPUT", "output model must differ from the source model")
    if destination.exists():
        raise WorkerFailure("INVALID_INPUT", "output directory already contains quantized.onnx")
    fd, temporary_name = tempfile.mkstemp(prefix=".quantforge-", suffix=".onnx", dir=output_dir)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        try:
            from google.protobuf.message import DecodeError
            import onnx
            import onnxruntime as ort
            # ORT 1.30's quantization helpers use legacy top-level imports for
            # files stored in onnxruntime/transformers.
            transformer_modules = Path(ort.__file__).resolve().parent / "transformers"
            if transformer_modules.is_dir():
                sys.path.insert(0, str(transformer_modules))
            from onnxruntime.quantization import QuantType, quantize_dynamic
        except ImportError as error:
            missing_module = getattr(error, "name", None) or "unknown dependency"
            raise WorkerFailure(
                "RUNTIME_UNAVAILABLE",
                f"packaged ONNX quantization runtime is unavailable ({missing_module})",
            ) from error

        try:
            try:
                source_model = onnx.load(str(model_path), load_external_data=False)
                onnx.checker.check_model(source_model)
            except (DecodeError, onnx.checker.ValidationError, ValueError) as error:
                raise WorkerFailure("UNSUPPORTED_MODEL", "source file is not a valid ONNX model") from error
            if _model_has_external_tensors(onnx, source_model):
                raise WorkerFailure(
                    "UNSUPPORTED_MODEL",
                    "models with external tensor data are not supported by this worker",
                )
            node_name_counts: dict[str, int] = {}

            def visit_graph(graph: Any) -> None:
                for node in graph.node:
                    if node.name:
                        node_name_counts[node.name] = node_name_counts.get(node.name, 0) + 1
                    for attribute in node.attribute:
                        if attribute.type == onnx.AttributeProto.GRAPH:
                            visit_graph(attribute.g)
                        elif attribute.type == onnx.AttributeProto.GRAPHS:
                            for nested in attribute.graphs:
                                visit_graph(nested)

            visit_graph(source_model.graph)
            for name in excluded_nodes:
                count = node_name_counts.get(name, 0)
                if count != 1:
                    raise WorkerFailure(
                        "INVALID_INPUT",
                        "each excluded node name must identify exactly one model node",
                    )
            quantize_dynamic(
                model_input=str(model_path),
                model_output=str(temporary),
                per_channel=settings.get("per_channel", False),
                reduce_range=settings.get("reduce_range", False),
                weight_type=QuantType.QInt8,
                nodes_to_exclude=excluded_nodes,
                op_types_to_quantize=op_types or ["MatMul", "Gemm"],
            )
            onnx.checker.check_model(str(temporary), full_check=True)
            session = ort.InferenceSession(
                str(temporary), providers=["CPUExecutionProvider"]
            )
            if not session.get_providers() or session.get_providers()[0] != "CPUExecutionProvider":
                raise WorkerFailure("UNSUPPORTED_MODEL", "quantized model did not initialize on CPU")
        except onnx.checker.ValidationError as error:
            raise WorkerFailure("UNSUPPORTED_MODEL", "quantized output failed ONNX validation") from error
        except (ValueError, RuntimeError) as error:
            raise WorkerFailure("UNSUPPORTED_MODEL", f"dynamic quantization failed: {error}") from error
        final_source_sha256, final_source_bytes = _hash_file(model_path)
        if final_source_sha256 != source_sha256 or final_source_bytes != source_bytes:
            raise WorkerFailure("INVALID_INPUT", "source model changed during quantization")
        quantized_operator_types = {
            "ConvInteger",
            "MatMulInteger",
            "QLinearConv",
            "QLinearMatMul",
        }
        quantized_nodes = [
            node.op_type for node in onnx.load(str(temporary), load_external_data=False).graph.node
            if node.op_type in quantized_operator_types
        ]
        if not quantized_nodes:
            raise WorkerFailure(
                "UNSUPPORTED_MODEL",
                "dynamic quantizer produced no supported integer operators for this graph",
            )
        output_sha256, output_bytes = _hash_file(temporary)
        if output_bytes == 0:
            raise WorkerFailure("INTERNAL_ERROR", "quantizer produced an empty artifact")
        os.replace(temporary, destination)
        return {
            "method": "dynamic_int8",
            "runtime_version": ort.__version__,
            "python_version": platform.python_version(),
            "source_model_sha256": source_sha256,
            "source_model_bytes": source_bytes,
            "model_path": str(destination),
            "model_sha256": output_sha256,
            "model_bytes": output_bytes,
            "requested_operator_types": op_types or ["MatMul", "Gemm"],
            "quantized_operator_count": len(quantized_nodes),
            "quantized_node_types": sorted(set(quantized_nodes)),
            "excluded_node_count": len(excluded_nodes),
            "validated_onnx": True,
        }
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _quantize_static(request: dict[str, Any]) -> dict[str, Any]:
    """Static QDQ INT8 with a versioned, hash-verified raw tensor contract."""
    inputs = _object(request["inputs"], {"model_path", "model_sha256", "calibration_contract_path"}, set(), "inputs")
    settings = _object(request["settings"], {"quant_format", "calibration_method", "per_channel", "reduce_range", "op_types_to_quantize"}, set(), "settings")
    try:
        import numpy as np
        import onnx
        import onnxruntime as ort
        from google.protobuf.message import DecodeError
        from onnxruntime.quantization import (
            CalibrationMethod, QuantFormat, QuantType, quantize_static,
        )
    except ImportError as error:
        raise WorkerFailure("RUNTIME_UNAVAILABLE", "packaged static quantization runtime is unavailable") from error

    model_path = Path(inputs["model_path"]).resolve(strict=True)
    source_sha256, source_bytes = _hash_file(model_path)
    if inputs["model_sha256"] != source_sha256:
        raise WorkerFailure("INVALID_INPUT", "source model SHA-256 does not match the request")
    contract_path = Path(inputs["calibration_contract_path"]).resolve(strict=True)
    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8"), object_pairs_hook=_pairs_without_duplicates)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise WorkerFailure("INVALID_INPUT", "calibration contract is not valid JSON") from error
    contract = _object(contract, {"schema_version", "model_sha256", "dataset_id", "split", "preprocessing", "tensors", "samples"}, {"input_contract", "quantization_kind", "quantization_eligible", "quantization_reason"}, "calibration contract")
    if "quantization_eligible" in contract and type(contract["quantization_eligible"]) is not bool:
        raise WorkerFailure("INVALID_INPUT", "calibration quantization_eligible must be boolean")
    if contract.get("quantization_eligible") is False:
        reason = contract.get("quantization_reason")
        if not isinstance(reason, str) or not reason.strip():
            raise WorkerFailure("INVALID_INPUT", "ineligible calibration contract must include a reason")
        raise WorkerFailure("UNSUPPORTED_MODEL", reason)
    if contract["schema_version"] != 1 or contract["model_sha256"] != source_sha256:
        raise WorkerFailure("INVALID_INPUT", "calibration contract version or model hash does not match")
    if not isinstance(contract["dataset_id"], str) or not contract["dataset_id"].strip() or not isinstance(contract["split"], str) or not contract["split"].strip():
        raise WorkerFailure("INVALID_INPUT", "calibration contract requires dataset_id and split provenance")
    preprocessing = _object(contract["preprocessing"], {"id", "metadata"}, set(), "preprocessing")
    if not isinstance(preprocessing["id"], str) or not preprocessing["id"].strip() or not isinstance(preprocessing["metadata"], dict):
        raise WorkerFailure("INVALID_INPUT", "preprocessing requires a non-empty id and metadata object")
    tensors = contract["tensors"]
    samples = contract["samples"]
    if not isinstance(tensors, list) or not tensors or len(tensors) > 64 or not isinstance(samples, list) or not samples or len(samples) > 10000:
        raise WorkerFailure("INVALID_INPUT", "contract tensors and samples are outside supported bounds")
    if "input_contract" in contract:
        _validate_input_contract(contract["input_contract"], tensors, preprocessing, contract["dataset_id"], contract["split"])
    try:
        model = onnx.load(str(model_path), load_external_data=False)
        onnx.checker.check_model(model)
    except (DecodeError, onnx.checker.ValidationError, ValueError) as error:
        raise WorkerFailure("UNSUPPORTED_MODEL", "source file is not a valid ONNX model") from error
    if _model_has_external_tensors(onnx, model):
        raise WorkerFailure("UNSUPPORTED_MODEL", "models with external tensor data are not supported by this worker")
    model_inputs = {item.name: item for item in model.graph.input if item.name not in {init.name for init in model.graph.initializer}}
    tensor_specs: dict[str, tuple[tuple[int, ...], Any]] = {}
    for tensor in tensors:
        tensor = _object(tensor, {"name", "shape", "dtype"}, set(), "tensor")
        name, shape, dtype = tensor["name"], tensor["shape"], tensor["dtype"]
        if not isinstance(name, str) or name not in model_inputs or dtype != "float32" or not isinstance(shape, list) or not shape or len(shape) > 16 or any(type(d) is not int or d <= 0 for d in shape):
            raise WorkerFailure("UNSUPPORTED_MODEL", "calibration tensor must name a fixed-shape float32 model input")
        value_info = model_inputs[name].type.tensor_type
        actual_shape = tuple(dim.dim_value for dim in value_info.shape.dim)
        if value_info.elem_type != onnx.TensorProto.FLOAT or len(actual_shape) != len(shape) or actual_shape[1:] != tuple(shape[1:]) or (actual_shape[0] not in (0, shape[0])):
            raise WorkerFailure("INVALID_INPUT", f"calibration tensor shape or dtype does not match model input {name}")
        tensor_specs[name] = (tuple(shape), np.dtype("<f4"))
    if set(tensor_specs) != set(model_inputs):
        raise WorkerFailure("INVALID_INPUT", "contract must describe every runtime model input exactly once")
    sample_ids: set[str] = set()
    resolved_samples: list[dict[str, Any]] = []
    contract_root = contract_path.parent
    for sample in samples:
        sample = _object(sample, {"id", "input_sha256", "inputs"}, set(), "calibration sample")
        sample_id = sample["id"]
        sample_inputs = sample["inputs"]
        if not isinstance(sample_id, str) or not sample_id or sample_id in sample_ids or not isinstance(sample["input_sha256"], str) or not isinstance(sample_inputs, dict) or set(sample_inputs) != set(tensor_specs):
            raise WorkerFailure("INVALID_INPUT", "calibration sample IDs must be unique and input names must match the contract")
        sample_ids.add(sample_id)
        row: dict[str, Any] = {}
        for name, entry in sample_inputs.items():
            entry = _object(entry, {"path", "sha256"}, set(), "calibration input")
            if not isinstance(entry["path"], str) or not isinstance(entry["sha256"], str):
                raise WorkerFailure("INVALID_INPUT", "calibration input path and digest must be strings")
            relative = Path(entry["path"])
            if relative.is_absolute() or any(part in ("..", ".") for part in relative.parts):
                raise WorkerFailure("INVALID_INPUT", "calibration input path must be relative and traversal-free")
            path = (contract_root / relative).resolve(strict=True)
            if not path.is_relative_to(contract_root):
                raise WorkerFailure("INVALID_INPUT", "calibration input resolves outside its contract directory")
            digest, byte_count = _hash_file(path)
            shape, numpy_dtype = tensor_specs[name]
            expected_bytes = int(np.prod(shape)) * numpy_dtype.itemsize
            if digest != entry["sha256"] or byte_count != expected_bytes:
                raise WorkerFailure("INVALID_INPUT", f"calibration bytes or SHA-256 are invalid for input {name}")
            array = np.fromfile(path, dtype=numpy_dtype).reshape(shape)
            if not np.isfinite(array).all():
                raise WorkerFailure("INVALID_INPUT", f"calibration input {name} contains non-finite values")
            array = _apply_calibration_preprocessing(
                array,
                contract.get("input_contract", {}).get("preprocessing", {}).get("operations", []),
                name,
            )
            row[name] = array
        input_digests = [sample_inputs[name]["sha256"] for name in sorted(sample_inputs)]
        expected_sample_digest = input_digests[0] if len(input_digests) == 1 else hashlib.sha256(
            ("quantforge-multi-input-v1\0" + "\0".join(f"{name}:{sample_inputs[name]['sha256']}" for name in sorted(sample_inputs))).encode("utf-8")
        ).hexdigest()
        if sample["input_sha256"] != expected_sample_digest:
            raise WorkerFailure("INVALID_INPUT", "calibration sample input_sha256 does not match its tensor files")
        resolved_samples.append(row)

    formats = {"QDQ": QuantFormat.QDQ, "QOperator": QuantFormat.QOperator}
    methods = {"MinMax": CalibrationMethod.MinMax, "Entropy": CalibrationMethod.Entropy, "Percentile": CalibrationMethod.Percentile}
    if settings["quant_format"] not in formats or settings["calibration_method"] not in methods:
        raise WorkerFailure("INVALID_INPUT", "unsupported quantization format or calibration method")
    op_types = _string_list(settings["op_types_to_quantize"], "op_types_to_quantize")
    if any(type(settings[key]) is not bool for key in ("per_channel", "reduce_range")):
        raise WorkerFailure("INVALID_INPUT", "per_channel and reduce_range must be booleans")
    output_dir = Path(request["output_dir"]).resolve(strict=True)
    destination = output_dir / "quantized.onnx"
    if destination.exists() or destination == model_path:
        raise WorkerFailure("INVALID_INPUT", "output model already exists or equals source model")
    fd, temporary_name = tempfile.mkstemp(prefix=".quantforge-static-", suffix=".onnx", dir=output_dir)
    os.close(fd)
    temporary = Path(temporary_name)
    class CalibrationReader:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = iter(rows)
        def get_next(self) -> dict[str, Any] | None:
            return next(self.rows, None)
        def rewind(self) -> None:
            raise RuntimeError("calibration reader rewind is not supported")
    try:
        quantize_static(str(model_path), str(temporary), CalibrationReader(resolved_samples),
            quant_format=formats[settings["quant_format"]], activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8, per_channel=settings["per_channel"],
            reduce_range=settings["reduce_range"], calibrate_method=methods[settings["calibration_method"]],
            op_types_to_quantize=op_types or None)
        _repair_legacy_quantized_ir(onnx, temporary)
        onnx.checker.check_model(str(temporary), full_check=True)
        session = ort.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])
        if not session.get_providers() or session.get_providers()[0] != "CPUExecutionProvider":
            raise WorkerFailure("UNSUPPORTED_MODEL", "quantized model did not initialize on CPU")
        if _hash_file(model_path) != (source_sha256, source_bytes):
            raise WorkerFailure("INVALID_INPUT", "source model changed during quantization")
        result_model = onnx.load(str(temporary), load_external_data=False)
        node_types = [node.op_type for node in result_model.graph.node if node.op_type in {"QLinearConv", "QLinearMatMul", "QuantizeLinear", "DequantizeLinear"}]
        if not node_types:
            raise WorkerFailure("UNSUPPORTED_MODEL", "static quantizer produced no quantized operators")
        output_sha256, output_bytes = _hash_file(temporary)
        os.replace(temporary, destination)
        return {"method": "static_int8", "runtime_version": ort.__version__, "python_version": platform.python_version(),
            "source_model_sha256": source_sha256, "source_model_bytes": source_bytes, "model_path": str(destination),
            "model_sha256": output_sha256, "model_bytes": output_bytes, "quant_format": settings["quant_format"],
            "calibration_method": settings["calibration_method"], "calibration_sample_count": len(resolved_samples),
            "calibration_contract_sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
            "calibration_dataset_id": contract["dataset_id"], "calibration_split": contract["split"],
            "preprocessing_id": preprocessing["id"], "quantized_node_types": sorted(set(node_types)), "validated_onnx": True}
    except (ValueError, RuntimeError, onnx.checker.ValidationError) as error:
        raise WorkerFailure("UNSUPPORTED_MODEL", f"static quantization failed: {error}") from error
    finally:
        temporary.unlink(missing_ok=True)


def _repair_legacy_quantized_ir(onnx_module: Any, candidate_path: Path) -> None:
    """Set IR 4 only when a quantizer added initializers absent from IR 3 graph inputs.

    ONNX Runtime's static quantizer upgrades old opsets to 11 but can retain IR 3.
    IR 3 requires every initializer to also be a graph input; IR 4 does not.
    This changes the generated candidate's declared IR, never the source model.
    """
    candidate = onnx_module.load(str(candidate_path), load_external_data=False)
    if candidate.ir_version >= 4:
        return
    graph_inputs = {item.name for item in candidate.graph.input}
    if any(item.name not in graph_inputs for item in candidate.graph.initializer):
        candidate.ir_version = 4
        onnx_module.save(candidate, str(candidate_path))


def _validate_input_contract(value: Any, legacy_tensors: list[Any], preprocessing: dict[str, Any], dataset_id: str, partition: str) -> None:
    contract = _object(value, {"schema_version", "dataset_id", "partition", "tensors", "feature_order", "preprocessing", "missing_values", "categorical_encodings"}, {"manifest_sha256", "feature_names", "target"}, "shared input contract")
    if type(contract["schema_version"]) is not int or contract["schema_version"] != 1:
        raise WorkerFailure("INVALID_INPUT", "unsupported shared input contract version")
    if contract["dataset_id"] != dataset_id or contract["partition"] != partition:
        raise WorkerFailure("INVALID_INPUT", "shared dataset provenance differs from calibration contract")
    manifest_sha256 = contract.get("manifest_sha256")
    if manifest_sha256 is not None and (not isinstance(manifest_sha256, str) or len(manifest_sha256) != 64 or any(character not in "0123456789abcdef" for character in manifest_sha256)):
        raise WorkerFailure("INVALID_INPUT", "shared manifest digest must be lowercase SHA-256")
    if contract["feature_order"] not in {"row_major", "column_major", "named"}:
        raise WorkerFailure("INVALID_INPUT", "unsupported feature ordering")
    feature_names = contract.get("feature_names")
    if contract["feature_order"] == "named":
        if not isinstance(feature_names, list) or not feature_names or any(not isinstance(name, str) or not name for name in feature_names) or len(set(feature_names)) != len(feature_names):
            raise WorkerFailure("INVALID_INPUT", "named feature ordering requires unique feature_names")
    elif feature_names is not None:
        raise WorkerFailure("INVALID_INPUT", "feature_names require named ordering")
    shared_tensors = contract["tensors"]
    if not isinstance(shared_tensors, list) or len(shared_tensors) != len(legacy_tensors):
        raise WorkerFailure("INVALID_INPUT", "shared tensor declarations differ from calibration tensors")
    legacy_by_name = {item.get("name"): item for item in legacy_tensors if isinstance(item, dict)}
    shared_names: set[str] = set()
    for item in shared_tensors:
        item = _object(item, {"name", "element_type", "shape"}, set(), "shared tensor")
        if not isinstance(item["name"], str) or item["name"] in shared_names:
            raise WorkerFailure("INVALID_INPUT", "shared tensor names must be unique strings")
        shared_names.add(item["name"])
        legacy = legacy_by_name.get(item["name"])
        if legacy is None or item["element_type"] != "float32" or legacy.get("dtype") != "float32" or not isinstance(item["shape"], list) or any(type(size) is not int or size <= 0 for size in item["shape"]) or item["shape"] != legacy.get("shape"):
            raise WorkerFailure("INVALID_INPUT", "shared tensor name, dtype, or shape differs from calibration tensor metadata")
    pipeline = _object(contract["preprocessing"], {"id", "operations"}, set(), "shared preprocessing")
    if not isinstance(pipeline["id"], str) or pipeline["id"] != preprocessing["id"] or not isinstance(pipeline["operations"], list):
        raise WorkerFailure("INVALID_INPUT", "shared preprocessing id differs from calibration provenance")
    impute_seen = False
    for operation in pipeline["operations"]:
        if not isinstance(operation, dict) or operation.get("op") not in {"scale", "resize_bilinear", "flatten", "impute"}:
            raise WorkerFailure("INVALID_INPUT", "shared preprocessing contains an unsupported operation")
        if operation["op"] == "scale":
            operation = _object(operation, {"op", "multiplier", "offset"}, set(), "scale operation")
            if any(type(operation[key]) not in (int, float) or not math.isfinite(operation[key]) for key in ("multiplier", "offset")):
                raise WorkerFailure("INVALID_INPUT", "scale parameters must be finite")
        elif operation["op"] == "resize_bilinear":
            operation = _object(operation, {"op", "source_shape", "target_shape", "coordinate_mode", "border_mode"}, set(), "resize operation")
            if operation["coordinate_mode"] != "half_pixel" or operation["border_mode"] != "edge_clamp" or any(not isinstance(operation[key], list) or len(operation[key]) != 2 or any(type(size) is not int or size <= 0 for size in operation[key]) for key in ("source_shape", "target_shape")):
                raise WorkerFailure("INVALID_INPUT", "unsupported resize mode or shape")
        elif operation["op"] == "flatten":
            operation = _object(operation, {"op", "order"}, set(), "flatten operation")
            if operation["order"] not in {"row_major", "column_major"}:
                raise WorkerFailure("INVALID_INPUT", "unsupported flatten feature order")
        else:
            operation = _object(operation, {"op", "value"}, set(), "impute operation")
            if type(operation["value"]) not in (int, float) or not math.isfinite(operation["value"]):
                raise WorkerFailure("INVALID_INPUT", "imputation value must be finite")
            impute_seen = True
    if contract["missing_values"] not in {"reject", "impute"} or (contract["missing_values"] == "impute") != impute_seen:
        raise WorkerFailure("INVALID_INPUT", "missing-value policy conflicts with preprocessing")
    if not isinstance(contract["categorical_encodings"], dict):
        raise WorkerFailure("INVALID_INPUT", "categorical encodings must be an object")
    for feature, mapping in contract["categorical_encodings"].items():
        if not isinstance(feature, str) or not feature or not isinstance(mapping, dict) or not mapping or any(not isinstance(key, str) or not key or type(code) is not int for key, code in mapping.items()) or len(set(mapping.values())) != len(mapping):
            raise WorkerFailure("INVALID_INPUT", "categorical mappings require non-empty categories and unique integer codes")
    target = contract.get("target")
    if target is not None:
        target = _object(target, {"source", "label_mapping"}, set(), "target extraction")
        if not isinstance(target["source"], str) or not target["source"] or not isinstance(target["label_mapping"], dict):
            raise WorkerFailure("INVALID_INPUT", "target extraction is invalid")
        if any(not isinstance(key, str) or not key or type(label) is not int for key, label in target["label_mapping"].items()):
            raise WorkerFailure("INVALID_INPUT", "target labels must map non-empty names to integer classes")


def _inspect_graph(request: dict[str, Any]) -> dict[str, Any]:
    inputs = _object(request["inputs"], {"model_path", "model_sha256"}, set(), "inputs")
    settings = _object(request["settings"], set(), {"max_nodes"}, "settings")
    if not isinstance(inputs["model_path"], str) or not isinstance(inputs["model_sha256"], str):
        raise WorkerFailure("INVALID_INPUT", "model_path and model_sha256 must be strings")
    path = Path(inputs["model_path"]).resolve(strict=True)
    digest, size = _hash_file(path)
    if inputs["model_sha256"] != digest:
        raise WorkerFailure("INVALID_INPUT", "source model SHA-256 does not match the request")
    max_nodes = settings.get("max_nodes", 20_000)
    try:
        from graph_inspection import GraphInspectionFailure, inspect_graph
        result = inspect_graph(str(path), max_nodes=max_nodes)
    except GraphInspectionFailure as error:
        raise WorkerFailure(error.code, str(error)) from error
    result["model_sha256"] = digest
    result["model_bytes"] = size
    return result


def _dataset_operation(request: dict[str, Any]) -> dict[str, Any]:
    operation = request["operation"]
    if operation == "inspect_dataset":
        inputs = _object(request["inputs"], {"source_path", "source_sha256"}, {"labels_path", "labels_sha256"}, "inputs")
        if not isinstance(inputs["source_path"], str) or not isinstance(inputs["source_sha256"], str):
            raise WorkerFailure("INVALID_INPUT", "source_path and source_sha256 must be strings")
        source = Path(inputs["source_path"]).resolve(strict=True)
        if source.is_dir():
            if inputs["source_sha256"] != "image-folder":
                raise WorkerFailure("INVALID_INPUT", "image-folder source marker is invalid")
        elif _hash_file(source)[0] != inputs["source_sha256"]:
            raise WorkerFailure("INVALID_INPUT", "dataset source SHA-256 does not match the request")
        settings = _object(request["settings"], set(), {"labels_path", "feature_array", "label_array", "image_manifest", "image_root", "image_path_column", "image_label_column"}, "settings")
        if inputs.get("labels_path"):
            labels = Path(inputs["labels_path"]).resolve(strict=True)
            if not isinstance(inputs.get("labels_sha256"), str) or _hash_file(labels)[0] != inputs["labels_sha256"]:
                raise WorkerFailure("INVALID_INPUT", "labels source SHA-256 does not match the request")
            settings["labels_path"] = str(labels)
        settings.update({key: value for key, value in inputs.items() if key in {"feature_array", "label_array"}})
        try:
            from dataset_io import DatasetFailure, inspect_dataset
            return inspect_dataset(str(source), settings)
        except DatasetFailure as error:
            raise WorkerFailure(error.code, str(error)) from error

    inputs = _object(request["inputs"], {"source_path", "source_sha256", "model_path", "model_sha256"},
                      {"labels_path", "labels_sha256"}, "inputs")
    for name in ("source_path", "source_sha256", "model_path", "model_sha256"):
        if not isinstance(inputs[name], str) or not inputs[name]:
            raise WorkerFailure("INVALID_INPUT", f"{name} must be a non-empty path or digest")
    settings = _object(request["settings"], {"seed", "validation_fraction", "preprocessing"},
                       {"source_sha256", "labels_path", "labels_sha256", "feature_columns", "target_column", "feature_array", "label_array", "label_mapping", "missing_value_policy", "impute_value", "typed_contract", "image_manifest", "image_root", "image_path_column", "image_label_column", "image_preprocessing", "streaming", "batch_size", "memory_budget_bytes", "calibration_sample_limit", "calibration_seed", "calibration_sampling_strategy", "cancel_file"},
                       "settings")
    source = Path(inputs["source_path"]).resolve(strict=True)
    if source.is_dir():
        if inputs["source_sha256"] != "image-folder" or not settings.get("typed_contract") or not settings.get("image_preprocessing"):
            raise WorkerFailure("INVALID_INPUT", "image folders require typed_contract, image_preprocessing, and the image-folder source marker")
    elif _hash_file(source)[0] != inputs["source_sha256"]:
        raise WorkerFailure("INVALID_INPUT", "dataset source SHA-256 does not match the request")
    if settings.get("source_sha256") != inputs["source_sha256"]:
        raise WorkerFailure("INVALID_INPUT", "dataset settings source SHA-256 does not match the request")
    model = Path(inputs["model_path"]).resolve(strict=True)
    if _hash_file(model)[0] != inputs["model_sha256"]:
        raise WorkerFailure("INVALID_INPUT", "model SHA-256 does not match the request")
    if inputs.get("labels_path"):
        labels = Path(inputs["labels_path"]).resolve(strict=True)
        if not isinstance(inputs.get("labels_sha256"), str) or _hash_file(labels)[0] != inputs["labels_sha256"]:
            raise WorkerFailure("INVALID_INPUT", "labels source SHA-256 does not match the request")
        settings["labels_path"] = str(labels)
        settings["labels_sha256"] = inputs["labels_sha256"]
    try:
        from dataset_io import DatasetFailure, prepare_dataset
        return prepare_dataset(str(source), request["output_dir"], str(model), inputs["model_sha256"], settings)
    except DatasetFailure as error:
        raise WorkerFailure(error.code, str(error)) from error


def _respond(request_id: str, status: str, *, result: dict[str, Any] | None = None,
             error: dict[str, str] | None = None, duration_ms: float | None = None) -> None:
    response: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": request_id,
        "status": status,
    }
    if result is not None:
        response["result"] = result
    if error is not None:
        response["error"] = error
    if duration_ms is not None:
        response["duration_ms"] = duration_ms
    sys.stdout.write(json.dumps(response, separators=(",", ":"), allow_nan=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    try:
        raw = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1)
        if not raw or len(raw) > MAX_REQUEST_BYTES or not raw.endswith(b"\n"):
            raise WorkerFailure("INVALID_INPUT", "request must be one newline-terminated JSON line under 1 MiB")
        try:
            request = json.loads(raw, object_pairs_hook=_pairs_without_duplicates)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            raise WorkerFailure("INVALID_INPUT", "request is not valid unambiguous JSON") from error
        request = _object(
            request,
            {"protocol_version", "request_id", "operation", "inputs", "settings", "limits", "output_dir"},
            set(),
            "request",
        )
        request_id = request["request_id"]
        if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
            raise WorkerFailure("INVALID_INPUT", "request_id must contain 1..=128 characters")
        if request["protocol_version"] != PROTOCOL_VERSION:
            raise WorkerFailure("INVALID_INPUT", "unsupported protocol version")
        if request["operation"] not in {"quantize_dynamic", "quantize_static", "inspect_graph", "inspect_dataset", "prepare_dataset"}:
            raise WorkerFailure("INVALID_INPUT", "unsupported quantization worker operation")
        if not isinstance(request["inputs"], dict) or not isinstance(request["settings"], dict):
            raise WorkerFailure("INVALID_INPUT", "inputs and settings must be objects")
        limits = _object(request["limits"], {"timeout_seconds"}, set(), "limits")
        if type(limits["timeout_seconds"]) is not int or not 1 <= limits["timeout_seconds"] <= 86_400:
            raise WorkerFailure("INVALID_INPUT", "timeout_seconds must be in 1..=86400")
        if not isinstance(request["output_dir"], str) or not request["output_dir"]:
            raise WorkerFailure("INVALID_INPUT", "output_dir must be a path string")
        start = time.perf_counter()
        if request["operation"] == "inspect_graph":
            result = _inspect_graph(request)
        elif request["operation"] in {"inspect_dataset", "prepare_dataset"}:
            result = _dataset_operation(request)
        elif request["operation"] == "quantize_static":
            result = _quantize_static(request)
        else:
            result = _quantize(request)
        _respond(request_id, "ok", result=result, duration_ms=(time.perf_counter() - start) * 1000.0)
        return 0
    except WorkerFailure as error:
        _respond(
            locals().get("request_id", "invalid-request"),
            "error",
            error={"code": error.code, "message": str(error)},
        )
        return 0
    except Exception:
        _respond(
            locals().get("request_id", "invalid-request"),
            "error",
            error={"code": "INTERNAL_ERROR", "message": "unexpected quantization worker failure"},
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
