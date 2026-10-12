"""Build tiny ONNX protobuf fixtures without a Python ONNX dependency."""
from pathlib import Path
import json
import struct
import sys


def varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def vi(field: int, value: int) -> bytes:
    return varint(field << 3) + varint(value)


def bs(field: int, value: bytes) -> bytes:
    return varint((field << 3) | 2) + varint(len(value)) + value


def text(field: int, value: str) -> bytes:
    return bs(field, value.encode())


def dim(value: int | str) -> bytes:
    return vi(1, value) if isinstance(value, int) else text(2, value)


def value_info(name: str, element_type: int, dimensions: list[int | str] | None = None) -> bytes:
    shape = b"".join(bs(1, dim(dimension)) for dimension in (dimensions or [1]))
    tensor_type = vi(1, element_type) + bs(2, shape)
    type_proto = bs(1, tensor_type)
    return text(1, name) + bs(2, type_proto)


def node(inputs: list[str], output: str, name: str, op: str, attribute: bytes = b"") -> bytes:
    fields = b"".join(text(1, value) for value in inputs)
    fields += text(2, output) + text(3, name) + text(4, op)
    if attribute:
        fields += bs(5, attribute)
    return fields


def model(graph: bytes) -> bytes:
    opset = vi(2, 13)
    return vi(1, 8) + text(2, "QuantForge fixture generator") + bs(7, graph) + bs(8, opset)


def stream_classifier() -> bytes:
    """Build the dynamic-batch MatMul classifier shared by Python and Rust tests."""
    projection = node(["input", "weights"], "output", "projection", "MatMul")
    weights = vi(1, 3) + vi(1, 2) + vi(2, 1) + text(8, "weights")
    weights += bs(9, struct.pack("<6f", 1.0, -3.0, 3.0, 4.0, -5.0, 6.0))
    graph = bs(1, projection) + text(2, "dynamic_fixture")
    graph += bs(11, value_info("input", 1, ["batch", 3]))
    graph += bs(12, value_info("output", 1, ["batch", 2]))
    graph += bs(5, weights)
    return model(graph)


def main() -> None:
    fixture_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).parent / "fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    cast_to_float = text(1, "to") + vi(3, 1) + vi(20, 2)
    cast = node(["right"], "right_f32", "cast_right", "Cast", cast_to_float)
    add = node(["left", "right_f32"], "sum", "sum_inputs", "Add")
    negative = node(["sum"], "negative", "negative_sum", "Neg")
    concat_axis = text(1, "axis") + vi(3, 1) + vi(20, 2)
    scores = node(["sum", "negative"], "scores", "scores_from_inputs", "Concat", concat_axis)
    graph = bs(1, cast) + bs(1, add) + bs(1, negative) + bs(1, scores) + text(2, "typed_two_input")
    graph += bs(11, value_info("left", 1, [1, 1])) + bs(11, value_info("right", 7, [1, 1]))
    graph += bs(12, value_info("sum", 1, [1, 1]))
    scores_shape = bs(1, dim(1)) + bs(1, dim(2))
    # Replace the one-dimensional output descriptor with [1,2] for the score output.
    scores_type = text(1, "scores") + bs(2, bs(1, vi(1, 1) + bs(2, scores_shape)))
    graph += bs(12, scores_type)
    (fixture_dir / "typed-two-input.onnx").write_bytes(model(graph))
    stream_graph = bs(1, cast) + bs(1, add) + bs(1, negative) + bs(1, scores) + text(2, "typed_two_input_stream")
    stream_graph += bs(11, value_info("left", 1, ["batch", 1])) + bs(11, value_info("right", 7, ["batch", 1]))
    stream_graph += bs(12, value_info("sum", 1, ["batch", 1]))
    stream_scores_shape = bs(1, dim("batch")) + bs(1, dim(2))
    stream_scores_type = text(1, "scores") + bs(2, bs(1, vi(1, 1) + bs(2, stream_scores_shape)))
    stream_graph += bs(12, stream_scores_type)
    (fixture_dir / "typed-two-input-dynamic.onnx").write_bytes(model(stream_graph))
    (fixture_dir / "stream-classifier-dynamic-batch.onnx").write_bytes(stream_classifier())
    fixed_graph = bs(1, cast) + bs(1, add) + bs(1, negative) + bs(1, scores) + text(2, "typed_two_input_fixed_batch")
    fixed_graph += bs(11, value_info("left", 1, [2, 1])) + bs(11, value_info("right", 7, [2, 1]))
    fixed_graph += bs(12, value_info("sum", 1, [2, 1]))
    fixed_scores_shape = bs(1, dim(2)) + bs(1, dim(2))
    fixed_scores_type = text(1, "scores") + bs(2, bs(1, vi(1, 1) + bs(2, fixed_scores_shape)))
    fixed_graph += bs(12, fixed_scores_type)
    (fixture_dir / "typed-two-input-fixed-batch.onnx").write_bytes(model(fixed_graph))
    binary_graph = bs(1, node(["x"], "probability", "binary_identity", "Identity")) + text(2, "typed_stream_binary")
    binary_graph += bs(11, value_info("x", 1, ["batch", 1])) + bs(12, value_info("probability", 1, ["batch", 1]))
    (fixture_dir / "typed-stream-binary.onnx").write_bytes(model(binary_graph))
    class_node = node(["scores"], "prediction", "class_index", "ArgMax")
    class_node += bs(5, text(1, "axis") + vi(3, 1) + vi(20, 2)) + bs(5, text(1, "keepdims") + vi(3, 0) + vi(20, 2))
    class_graph = bs(1, class_node) + text(2, "typed_stream_class_index")
    class_graph += bs(11, value_info("scores", 1, ["batch", 2])) + bs(12, value_info("prediction", 7, ["batch"]))
    (fixture_dir / "typed-stream-class-index.onnx").write_bytes(model(class_graph))
    requests_dir = fixture_dir
    (requests_dir / "typed-infer-request.json").write_text(json.dumps({
        "protocol_version": 2, "request_id": "ctest-typed-infer", "operation": "typed_infer",
        "inputs": {"model_path": "", "tensors": [{"name": "x", "element_type": "float32", "shape": [1], "layout": "explicit", "data": [3.5]}]},
        "settings": {}, "limits": {"timeout_seconds": 30}, "output_dir": "runs/test",
    }, separators=(",", ":")) + "\n")
    (requests_dir / "typed-two-input-request.json").write_text(json.dumps({
        "protocol_version": 2, "request_id": "ctest-typed-two-input", "operation": "typed_infer",
        "inputs": {"model_path": "", "tensors": [{"name": "left", "element_type": "float32", "shape": [1,1], "layout": "nc", "data": [3.0]}, {"name": "right", "element_type": "int64", "shape": [1,1], "layout": "nc", "data": [2]}]},
        "settings": {}, "limits": {"timeout_seconds": 30}, "output_dir": "runs/test",
    }, separators=(",", ":")) + "\n")
    (requests_dir / "typed-benchmark-request.json").write_text(json.dumps({
        "protocol_version": 2, "request_id": "ctest-typed-benchmark", "operation": "typed_benchmark",
        "inputs": {"model_path": "", "tensors": [{"name": "left", "element_type": "float32", "shape": [1,1], "layout": "nc", "data": [3.0]}, {"name": "right", "element_type": "int64", "shape": [1,1], "layout": "nc", "data": [2]}]},
        "settings": {"warmup_runs": 2, "rounds": 3, "runs_per_round": 4, "intra_op_threads": 1, "graph_optimization_level": "disable"},
        "limits": {"timeout_seconds": 30}, "output_dir": "runs/test",
    }, separators=(",", ":")) + "\n")
    (requests_dir / "typed-profile-request.json").write_text(json.dumps({
        "protocol_version": 2, "request_id": "ctest-typed-profile", "operation": "typed_profile",
        "inputs": {"model_path": "", "tensors": [{"name": "left", "element_type": "float32", "shape": [1,1], "layout": "nc", "data": [3.0]}, {"name": "right", "element_type": "int64", "shape": [1,1], "layout": "nc", "data": [2]}]},
        "settings": {"warmup_runs": 1, "profiling_iterations": 2, "intra_op_threads": 1, "graph_optimization_level": "disable"},
        "limits": {"timeout_seconds": 30}, "output_dir": str(requests_dir),
    }, separators=(",", ":")) + "\n")
    (requests_dir / "typed-dynamic-batch-request.json").write_text(json.dumps({
        "protocol_version": 2, "request_id": "ctest-typed-dynamic-batch", "operation": "typed_infer",
        "inputs": {"model_path": "", "tensors": [{"name": "x", "element_type": "float32", "shape": [3,1], "layout": "nc", "data": [1.0,2.0,3.0]}]},
        "settings": {}, "limits": {"timeout_seconds": 30}, "output_dir": "runs/test",
    }, separators=(",", ":")) + "\n")
    dynamic_graph = bs(1, node(["x"], "y", "identity", "Identity")) + text(2, "typed_dynamic_batch")
    dynamic_graph += bs(11, value_info("x", 1, ["batch", 1])) + bs(12, value_info("y", 1, ["batch", 1]))
    (fixture_dir / "typed-dynamic-batch.onnx").write_bytes(model(dynamic_graph))
    for name, element_type, value in [
        ("float16", 10, 1.25), ("float64", 11, 1.25), ("int32", 6, 7),
        ("int64", 7, 7), ("uint8", 2, 7), ("int8", 3, 7), ("bool", 9, True),
    ]:
        identity = node(["x"], "y", "identity", "Identity")
        typed_graph = bs(1, identity) + text(2, f"typed_{name}")
        typed_graph += bs(11, value_info("x", element_type)) + bs(12, value_info("y", element_type))
        (fixture_dir / f"typed-identity-{name}.onnx").write_bytes(model(typed_graph))
        request = {
            "protocol_version": 2, "request_id": f"ctest-typed-{name}", "operation": "typed_infer",
            "inputs": {"model_path": "", "tensors": [{"name": "x", "element_type": name, "shape": [1], "layout": "explicit", "data": [value]}]},
            "settings": {}, "limits": {"timeout_seconds": 30}, "output_dir": "runs/test",
        }
        (requests_dir / f"typed-{name}-request.json").write_text(json.dumps(request, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
