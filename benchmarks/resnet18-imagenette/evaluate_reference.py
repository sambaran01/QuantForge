"""Run an ONNX candidate over an existing QuantForge image tensor stream."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--staging", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    onnx.checker.check_model(str(args.model))
    manifest = json.loads((args.staging / "validation-manifest.json").read_text(encoding="utf-8"))
    count = manifest["stream"]["sample_count"]
    sample_size = 3 * 224 * 224
    inputs = np.memmap(args.staging / "validation-input-0.bin", dtype="<f4", mode="r", shape=(count, sample_size))
    labels = np.fromfile(args.staging / "validation-labels-u32.bin", dtype="<u4")
    if len(labels) != count:
        raise ValueError("label count does not match manifest")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    predictions = []
    for index in range(count):
        scores = session.run(None, {"data": inputs[index].reshape(1, 3, 224, 224)})[0]
        if scores.shape != (1, 1000):
            raise ValueError(f"unexpected score shape {scores.shape}")
        predictions.append(int(scores.argmax(axis=1)[0]))
        if (index + 1) % 100 == 0:
            print(f"reference inference {index + 1}/{count}", flush=True)
    correct = int(np.count_nonzero(np.asarray(predictions) == labels))
    args.output.write_text(json.dumps({"model": args.model.name, "validation_images": count,
        "correct": correct, "imagenette_subset_top1_accuracy": correct / count,
        "execution_provider": "CPUExecutionProvider", "intra_op_threads": 1,
        "inter_op_threads": 1, "graph_optimization_level": "disable",
        "onnxruntime_version": ort.__version__, "predictions": predictions}, indent=2) + "\n", encoding="utf-8")
    print(f"{correct}/{count} = {correct / count:.6f}")


if __name__ == "__main__":
    main()
