"""Offline QuantForge ONNX Runtime quantization worker (protocol v1)."""

from __future__ import annotations

import hashlib
import json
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
        if request["operation"] != "quantize_dynamic":
            raise WorkerFailure("INVALID_INPUT", "unsupported quantization operation")
        if not isinstance(request["inputs"], dict) or not isinstance(request["settings"], dict):
            raise WorkerFailure("INVALID_INPUT", "inputs and settings must be objects")
        limits = _object(request["limits"], {"timeout_seconds"}, set(), "limits")
        if type(limits["timeout_seconds"]) is not int or not 1 <= limits["timeout_seconds"] <= 86_400:
            raise WorkerFailure("INVALID_INPUT", "timeout_seconds must be in 1..=86400")
        if not isinstance(request["output_dir"], str) or not request["output_dir"]:
            raise WorkerFailure("INVALID_INPUT", "output_dir must be a path string")
        start = time.perf_counter()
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
