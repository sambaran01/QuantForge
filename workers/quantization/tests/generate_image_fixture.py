"""Generate the compact grayscale CNN used for real image INT8 integration tests."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main() -> None:
    rgb_output = Path(__file__).parent / "fixtures" / "image-classifier" / "image-classifier.onnx"
    rgb_output.parent.mkdir(parents=True, exist_ok=True)
    rgb_graph = helper.make_graph([
        helper.make_node("Conv", ["image", "weights", "bias"], ["convolved"]),
        helper.make_node("Flatten", ["convolved"], ["scores"], axis=1),
    ], "QuantForgeRGBFixture", [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 3, 1, 1])],
       [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["batch", 2])], [
           numpy_helper.from_array(np.asarray([[[[1.0]], [[0.0]], [[0.0]]], [[[0.0]], [[0.0]], [[1.0]]]], dtype=np.float32), "weights"),
           numpy_helper.from_array(np.zeros(2, dtype=np.float32), "bias"),
       ])
    rgb_model = helper.make_model(rgb_graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="QuantForge test fixture")
    rgb_model.ir_version = 8
    onnx.checker.check_model(rgb_model)
    onnx.save(rgb_model, rgb_output)

    uint8_output = Path(__file__).parent / "fixtures" / "uint8-classifier" / "uint8-classifier.onnx"
    uint8_output.parent.mkdir(parents=True, exist_ok=True)
    uint8_graph = helper.make_graph([
        helper.make_node("Cast", ["image"], ["float_image"], to=TensorProto.FLOAT),
        helper.make_node("Flatten", ["float_image"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "weights", "bias"], ["scores"]),
    ], "QuantForgeUint8Fixture", [helper.make_tensor_value_info("image", TensorProto.UINT8, ["batch", 3, 1, 1])],
       [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["batch", 2])], [
           numpy_helper.from_array(np.asarray([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float32), "weights"),
           numpy_helper.from_array(np.zeros(2, dtype=np.float32), "bias"),
       ])
    uint8_model = helper.make_model(uint8_graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="QuantForge test fixture")
    uint8_model.ir_version = 8
    onnx.checker.check_model(uint8_model)
    onnx.save(uint8_model, uint8_output)

    output = Path(__file__).parent / "fixtures" / "grayscale-cnn" / "grayscale-cnn.onnx"
    output.parent.mkdir(parents=True, exist_ok=True)
    initializers = [
        numpy_helper.from_array(np.ones((1, 1, 1, 1), dtype=np.float32), "conv_weight"),
        numpy_helper.from_array(np.zeros((1,), dtype=np.float32), "conv_bias"),
        numpy_helper.from_array(np.asarray([[1.0, -1.0]], dtype=np.float32), "classifier_weight"),
        numpy_helper.from_array(np.asarray([1.0, 0.0], dtype=np.float32), "classifier_bias"),
    ]
    nodes = [
        helper.make_node("Conv", ["pixels", "conv_weight", "conv_bias"], ["conv"], name="image_conv"),
        helper.make_node("GlobalAveragePool", ["conv"], ["pooled"], name="image_pool"),
        helper.make_node("Flatten", ["pooled"], ["flat"], name="image_flatten", axis=1),
        helper.make_node("Gemm", ["flat", "classifier_weight", "classifier_bias"], ["scores"], name="classifier"),
    ]
    graph = helper.make_graph(nodes, "QuantForgeGrayscaleCNN", [
        helper.make_tensor_value_info("pixels", TensorProto.FLOAT, ["batch", 1, 4, 4]),
    ], [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["batch", 2])], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="QuantForge test fixture")
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, output)
    print(rgb_output)
    print(uint8_output)
    print(output)


if __name__ == "__main__":
    main()
