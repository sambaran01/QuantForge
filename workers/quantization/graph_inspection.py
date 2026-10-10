"""Bounded ONNX graph metadata extraction without loading initializer payloads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

MAX_GRAPH_NODES = 100_000
MAX_ATTRIBUTE_ITEMS = 128
MAX_ATTRIBUTE_TEXT = 4096
QUANTIZED_OPS = {
    "QLinearConv", "QLinearMatMul", "MatMulInteger", "ConvInteger",
    "DynamicQuantizeLinear", "QuantizeLinear", "DequantizeLinear",
}


class GraphInspectionFailure(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _value_info(onnx: Any, item: Any) -> dict[str, Any]:
    if not item.type.HasField("tensor_type"):
        return {"name": item.name, "element_type": "unknown", "shape": None}
    tensor = item.type.tensor_type
    try:
        element_type = onnx.TensorProto.DataType.Name(tensor.elem_type).lower()
    except ValueError:
        element_type = "unknown"
    shape = None
    if tensor.HasField("shape"):
        shape = []
        for dimension in tensor.shape.dim:
            if dimension.HasField("dim_value"):
                shape.append({"kind": "fixed", "value": dimension.dim_value})
            elif dimension.HasField("dim_param"):
                shape.append({"kind": "symbolic", "value": dimension.dim_param})
            else:
                shape.append({"kind": "unknown"})
    return {"name": item.name, "element_type": element_type, "shape": shape}


def _attribute(onnx: Any, attribute: Any) -> dict[str, Any]:
    kind = attribute.type
    result: dict[str, Any] = {"name": attribute.name}
    if kind == onnx.AttributeProto.FLOAT:
        result.update(kind="float", value=attribute.f)
    elif kind == onnx.AttributeProto.INT:
        result.update(kind="int", value=attribute.i)
    elif kind == onnx.AttributeProto.STRING:
        result.update(kind="string", value=attribute.s[:MAX_ATTRIBUTE_TEXT].decode("utf-8", "replace"))
    elif kind in (onnx.AttributeProto.FLOATS, onnx.AttributeProto.INTS, onnx.AttributeProto.STRINGS):
        raw_values = list(attribute.floats if kind == onnx.AttributeProto.FLOATS else attribute.ints if kind == onnx.AttributeProto.INTS else attribute.strings)
        values = raw_values[:MAX_ATTRIBUTE_ITEMS]
        if kind == onnx.AttributeProto.STRINGS:
            values = [value[:MAX_ATTRIBUTE_TEXT].decode("utf-8", "replace") for value in values]
        result.update(kind="list", value=values, truncated=len(raw_values) > MAX_ATTRIBUTE_ITEMS)
    elif kind == onnx.AttributeProto.TENSOR:
        result.update(kind="tensor", value=_initializer(onnx, attribute.t))
    elif kind == onnx.AttributeProto.GRAPH:
        result.update(kind="graph", value={"name": attribute.g.name, "node_count": len(attribute.g.node)})
    elif kind == onnx.AttributeProto.GRAPHS:
        result.update(kind="graphs", value=[{"name": graph.name, "node_count": len(graph.node)} for graph in list(attribute.graphs)[:MAX_ATTRIBUTE_ITEMS]])
    else:
        result.update(kind="unsupported", value=None)
    return result


def _initializer(onnx: Any, tensor: Any) -> dict[str, Any]:
    try:
        dtype = onnx.TensorProto.DataType.Name(tensor.data_type).lower()
    except ValueError:
        dtype = "unknown"
    external = {item.key: item.value for item in tensor.external_data}
    return {
        "name": tensor.name,
        "element_type": dtype,
        "shape": list(tensor.dims),
        "external": bool(external),
        "external_location": external.get("location"),
        "external_offset": external.get("offset"),
        "external_length": external.get("length"),
    }


def _verify_external_data(model_path: Path, tensor: Any) -> None:
    from onnx.external_data_helper import uses_external_data

    if not uses_external_data(tensor):
        return
    entries = {entry.key: entry.value for entry in tensor.external_data}
    location = entries.get("location")
    if not location or Path(location).is_absolute() or ".." in Path(location).parts:
        raise GraphInspectionFailure("INVALID_INPUT", f"unsafe external tensor location for {tensor.name}")
    parent = model_path.parent.resolve(strict=True)
    external = (parent / location).resolve(strict=True)
    if not external.is_file() or not external.is_relative_to(parent):
        raise GraphInspectionFailure("INVALID_INPUT", f"external tensor file escapes the model directory: {tensor.name}")
    try:
        offset = int(entries.get("offset", "0"))
        length = int(entries.get("length", str(external.stat().st_size - offset)))
    except ValueError as error:
        raise GraphInspectionFailure("INVALID_INPUT", f"malformed external tensor range for {tensor.name}") from error
    if offset < 0 or length < 0 or offset + length > external.stat().st_size:
        raise GraphInspectionFailure("INVALID_INPUT", f"external tensor range is outside its file: {tensor.name}")


def inspect_graph(model_path: str, max_nodes: int = 20_000) -> dict[str, Any]:
    """Read the graph's actual protobuf metadata; never infer missing shapes."""
    if type(max_nodes) is not int or not 1 <= max_nodes <= MAX_GRAPH_NODES:
        raise GraphInspectionFailure("INVALID_INPUT", f"max_nodes must be in 1..={MAX_GRAPH_NODES}")
    path = Path(model_path).resolve(strict=True)
    if not path.is_file():
        raise GraphInspectionFailure("INVALID_INPUT", "model_path must identify a regular file")
    try:
        import onnx
        from google.protobuf.message import DecodeError
        model = onnx.load(str(path), load_external_data=False)
    except (OSError, DecodeError, ValueError) as error:
        raise GraphInspectionFailure("UNSUPPORTED_MODEL", "model is not a valid ONNX graph") from error
    graph = model.graph
    if len(graph.node) > max_nodes:
        raise GraphInspectionFailure("RESOURCE_LIMIT", f"graph has {len(graph.node)} nodes; limit is {max_nodes}")
    for initializer in graph.initializer:
        _verify_external_data(path, initializer)
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as error:
        raise GraphInspectionFailure("UNSUPPORTED_MODEL", "model is not a valid ONNX graph") from error

    tensor_info: dict[str, dict[str, Any]] = {}
    for item in [*graph.input, *graph.output, *graph.value_info]:
        tensor_info[item.name] = _value_info(onnx, item)
    initializer_rows = []
    for initializer in graph.initializer:
        metadata = _initializer(onnx, initializer)
        initializer_rows.append(metadata)
        tensor_info[initializer.name] = {
            "name": initializer.name,
            "element_type": metadata["element_type"],
            "shape": [{"kind": "fixed", "value": dimension} for dimension in metadata["shape"]],
        }

    graph_inputs = [_value_info(onnx, item) for item in graph.input if item.name not in {row["name"] for row in initializer_rows}]
    graph_outputs = [_value_info(onnx, item) for item in graph.output]
    producers: dict[str, str] = {}
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    for index, node in enumerate(graph.node):
        display_name = node.name or f"{node.op_type}_{index}"
        node_id = f"node-{index:06d}"
        op_type = node.op_type or "Unknown"
        quantized = op_type in QUANTIZED_OPS or op_type.startswith("QLinear")
        input_rows = []
        for name in node.input:
            if not name:
                continue
            input_rows.append({"name": name, **tensor_info.get(name, {"element_type": "unknown", "shape": None})})
            source = producers.get(name)
            if source:
                edges.append({"id": f"{source}->{node_id}:{name}", "source": source, "target": node_id, "tensor": name})
            elif name in {item["name"] for item in graph_inputs}:
                edges.append({"id": f"input:{name}->{node_id}", "source": f"input:{name}", "target": node_id, "tensor": name})
        output_rows = []
        for name in node.output:
            if not name:
                continue
            output_rows.append({"name": name, **tensor_info.get(name, {"element_type": "unknown", "shape": None})})
            producers[name] = node_id
        nodes.append({
            "id": node_id,
            "name": node.name,
            "display_name": display_name,
            "operator": op_type,
            "inputs": input_rows,
            "outputs": output_rows,
            "attributes": [_attribute(onnx, attribute) for attribute in list(node.attribute)[:MAX_ATTRIBUTE_ITEMS]],
            "quantization": "quantized" if quantized else "floating_point" if all(row["element_type"] in {"float", "float16", "double", "bfloat16"} for row in output_rows) and output_rows else "unknown",
            "initializer_inputs": [row for row in initializer_rows if row["name"] in node.input],
            "warnings": ["Tensor shape or dtype is not declared in graph metadata." for row in input_rows + output_rows if row["shape"] is None or row["element_type"] == "unknown"],
        })
    for item in graph_outputs:
        source = producers.get(item["name"])
        if source:
            edges.append({"id": f"{source}->output:{item['name']}", "source": source, "target": f"output:{item['name']}", "tensor": item["name"]})
    node_states = [node["quantization"] for node in nodes]
    if node_states and all(state == "quantized" for state in node_states):
        graph_quantization = "quantized"
    elif "quantized" in node_states and "floating_point" in node_states:
        graph_quantization = "mixed"
    elif node_states and all(state == "floating_point" for state in node_states):
        graph_quantization = "floating_point"
    else:
        graph_quantization = "unknown"
    return {
        "schema_version": 1,
        "model_path": str(path),
        "graph_name": graph.name,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "quantization_status": graph_quantization,
        "graph_inputs": graph_inputs,
        "graph_outputs": graph_outputs,
        "initializers": initializer_rows,
        "nodes": nodes,
        "edges": edges,
        "warnings": [f"Graph has {len(nodes)} nodes; render a filtered subset to keep navigation responsive." for _ in [0] if len(nodes) > 1500],
    }
