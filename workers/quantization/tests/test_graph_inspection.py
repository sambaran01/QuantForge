from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

WORKER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKER_DIR))
from graph_inspection import GraphInspectionFailure, inspect_graph  # noqa: E402


class GraphInspectionTests(unittest.TestCase):
    def setUp(self) -> None:
        import onnx
        from onnx import TensorProto, helper

        self.onnx = onnx
        self.TensorProto = TensorProto
        self.helper = helper
        self.temporary = tempfile.TemporaryDirectory(prefix="quantforge-graph-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def save_model(self, path: Path, node: object, inputs: list, outputs: list, initializers: list | None = None) -> None:
        graph = self.helper.make_graph([node], "graph-fixture", inputs, outputs, initializers or [])
        model = self.helper.make_model(graph, opset_imports=[self.helper.make_opsetid("", 13)], ir_version=8)
        self.onnx.checker.check_model(model)
        self.onnx.save(model, path)

    def test_extracts_real_topology_metadata_and_symbolic_dimensions(self) -> None:
        left = self.helper.make_tensor_value_info("features", self.TensorProto.FLOAT, ["batch", 3])
        result = self.helper.make_tensor_value_info("scores", self.TensorProto.FLOAT, ["batch", 2])
        weights = self.helper.make_tensor("weights", self.TensorProto.FLOAT, [3, 2], [1, 2, 3, 4, 5, 6])
        node = self.helper.make_node("MatMul", ["features", "weights"], ["scores"], name="")
        model_path = self.root / "classifier.onnx"
        self.save_model(model_path, node, [left], [result], [weights])

        graph = inspect_graph(str(model_path))

        self.assertEqual(graph["node_count"], 1)
        self.assertEqual(graph["nodes"][0]["id"], "node-000000")
        self.assertEqual(graph["nodes"][0]["display_name"], "MatMul_0")
        self.assertEqual(graph["nodes"][0]["operator"], "MatMul")
        self.assertEqual(graph["graph_inputs"][0]["shape"][0], {"kind": "symbolic", "value": "batch"})
        self.assertEqual(graph["initializers"][0]["shape"], [3, 2])
        self.assertEqual(graph["edges"][0]["tensor"], "features")
        self.assertEqual(graph["quantization_status"], "floating_point")

    def test_marks_quantization_operators_from_graph_evidence(self) -> None:
        inputs = [
            self.helper.make_tensor_value_info("a", self.TensorProto.UINT8, [1, 3]),
            self.helper.make_tensor_value_info("a_scale", self.TensorProto.FLOAT, []),
            self.helper.make_tensor_value_info("a_zero", self.TensorProto.UINT8, []),
            self.helper.make_tensor_value_info("b_scale", self.TensorProto.FLOAT, []),
            self.helper.make_tensor_value_info("b_zero", self.TensorProto.UINT8, []),
            self.helper.make_tensor_value_info("y_scale", self.TensorProto.FLOAT, []),
            self.helper.make_tensor_value_info("y_zero", self.TensorProto.UINT8, []),
        ]
        output = self.helper.make_tensor_value_info("y", self.TensorProto.UINT8, [1, 2])
        weights = self.helper.make_tensor("b", self.TensorProto.UINT8, [3, 2], [1, 2, 3, 4, 5, 6])
        node = self.helper.make_node("QLinearMatMul", ["a", "a_scale", "a_zero", "b", "b_scale", "b_zero", "y_scale", "y_zero"], ["y"])
        model_path = self.root / "quantized.onnx"
        self.save_model(model_path, node, inputs, [output], [weights])

        graph = inspect_graph(str(model_path))

        self.assertEqual(graph["quantization_status"], "quantized")
        self.assertEqual(graph["nodes"][0]["quantization"], "quantized")

    def test_rejects_invalid_models_node_limits_and_external_traversal(self) -> None:
        invalid = self.root / "invalid.onnx"
        invalid.write_bytes(b"not an ONNX protobuf")
        with self.assertRaises(GraphInspectionFailure):
            inspect_graph(str(invalid))

        left = self.helper.make_tensor_value_info("features", self.TensorProto.FLOAT, [1, 1])
        result = self.helper.make_tensor_value_info("scores", self.TensorProto.FLOAT, [1, 1])
        node = self.helper.make_node("Identity", ["features"], ["scores"])
        model_path = self.root / "simple.onnx"
        self.save_model(model_path, node, [left], [result])
        with self.assertRaises(GraphInspectionFailure):
            inspect_graph(str(model_path), max_nodes=0)

        model = self.onnx.load(model_path)
        tensor = self.onnx.helper.make_tensor("external", self.TensorProto.FLOAT, [1], [0.0])
        del tensor.float_data[:]
        tensor.raw_data = b""
        tensor.data_location = self.TensorProto.EXTERNAL
        tensor.external_data.add(key="location", value="../outside.bin")
        model.graph.initializer.append(tensor)
        self.onnx.save(model, model_path)
        with self.assertRaisesRegex(GraphInspectionFailure, "unsafe external tensor location"):
            inspect_graph(str(model_path))


if __name__ == "__main__":
    unittest.main()
