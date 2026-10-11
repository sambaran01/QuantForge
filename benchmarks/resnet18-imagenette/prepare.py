"""Stage the unmodified Imagenette train/val split for QuantForge typed evaluation.

Run with the bundled worker Python: python prepare.py --data-root PATH --output PATH.
The output is intentionally outside Git because float32 tensors occupy several GiB.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "workers" / "quantization"))
from dataset_io import _preprocess_stream_image  # noqa: E402

CLASSES = {
    "n01440764": 0, "n02102040": 217, "n02979186": 482,
    "n03000684": 491, "n03028079": 497, "n03394916": 566,
    "n03417042": 569, "n03425413": 571, "n03445777": 574,
    "n03888257": 701,
}
PREPROCESS = {
    "resize_shortest_side": 256, "center_crop": [224, 224],
    "color": "rgb", "layout": "nchw", "dtype": "float32",
    "scale": "zero_one", "interpolation": "bilinear",
    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
}
CONTRACT = {
    "schema_version": 2,
    "inputs": [{"name": "data", "element_type": "float32", "shape": ["batch", 3, 224, 224], "layout": "nchw", "source": "image"}],
    "outputs": [{"name": "resnetv15_dense0_fwd", "element_type": "float32", "shape": ["batch", 1000], "layout": "nc"}],
    "output_adapter": {"kind": "scores", "tensor": "resnetv15_dense0_fwd", "class_dimension": 1,
                       "labels": [], "logits": True, "top_k": 1},
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def independent_reference(path: Path) -> np.ndarray:
    """Separate, plainly expressed reference for spot checks of worker preprocessing."""
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = image.size
        if width < height:
            resized = (256, int(height * 256 / width))
        else:
            resized = (int(width * 256 / height), 256)
        image = image.resize(resized, Image.Resampling.BILINEAR)
        left = (image.width - 224) // 2
        top = (image.height - 224) // 2
        image = image.crop((left, top, left + 224, top + 224))
        pixels = np.asarray(image, dtype=np.float32) / np.float32(255)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    return np.ascontiguousarray(((pixels - mean) / std).transpose(2, 0, 1))


def images(root: Path) -> list[Path]:
    if {p.name for p in root.iterdir() if p.is_dir()} != set(CLASSES):
        raise ValueError(f"unexpected class folders in {root}")
    return sorted((p for p in root.glob("*/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
                  key=lambda p: p.relative_to(root).as_posix())


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data_root = args.data_root.resolve(strict=True)
    if not (data_root / "train").is_dir() and (data_root / "imagenette2-320" / "train").is_dir():
        data_root = data_root / "imagenette2-320"
    model = args.model.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("output directory must be empty to preserve reproducibility")
    onnx.checker.check_model(str(model))
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), session_options, providers=["CPUExecutionProvider"])
    if [(i.name, i.type) for i in session.get_inputs()] != [("data", "tensor(float)")]:
        raise ValueError("model input differs from the documented contract")
    if [(o.name, o.type) for o in session.get_outputs()] != [("resnetv15_dense0_fwd", "tensor(float)")]:
        raise ValueError("model output differs from the documented contract")
    train = images(data_root / "train")
    val = images(data_root / "val")
    selected = sorted(random.Random(42).sample(train, 500), key=lambda p: p.relative_to(data_root).as_posix())
    model_hash = sha(model)
    dataset_id = "imagenette2-320-train500-valall-seed42"
    preprocessing_id = hashlib.sha256(json.dumps({"preprocessing": PREPROCESS, "class_mapping": CLASSES}, sort_keys=True).encode()).hexdigest()
    write_json(output / "model-metadata.json", {"path": str(model), "sha256": model_hash, "size_bytes": model.stat().st_size,
        "input": {"name": "data", "dtype": "float32", "shape": ["N", 3, 224, 224]},
        "output": {"name": "resnetv15_dense0_fwd", "dtype": "float32", "shape": ["N", 1000]},
        "onnxruntime_version": ort.__version__, "onnx_version": onnx.__version__})
    write_json(output / "class-mapping.json", {"source": "https://s3.amazonaws.com/onnx-model-zoo/synset.txt", "synset_to_index": CLASSES})
    write_json(output / "preprocessing.json", PREPROCESS)
    write_json(output / "input-contract.json", CONTRACT)
    write_json(output / "dataset-counts.json", {"train_total": len(train), "val_total": len(val),
        "calibration_selected": len(selected), "train_by_class": {c: sum(p.parent.name == c for p in train) for c in CLASSES},
        "val_by_class": {c: sum(p.parent.name == c for p in val) for c in CLASSES}})
    with (output / "calibration-manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["image_path", "synset", "imagenet_index"])
        for path in selected:
            writer.writerow([path.relative_to(data_root).as_posix(), path.parent.name, CLASSES[path.parent.name]])
    with (output / "validation-images.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["image_path", "synset", "imagenet_index"])
        for path in val:
            writer.writerow([path.relative_to(data_root).as_posix(), path.parent.name, CLASSES[path.parent.name]])
    calibration_dir = output / "calibration-samples"
    calibration_dir.mkdir()
    calibration_samples = []
    for index, path in enumerate(selected):
        raw = _preprocess_stream_image(path, PREPROCESS).astype("<f4", copy=False).tobytes()
        if index < 10:
            actual = np.frombuffer(raw, dtype="<f4").reshape(3, 224, 224)
            reference = independent_reference(path)
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-6)
        relative = f"calibration-samples/{index:05d}-input-0.bin"
        (output / relative).write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        calibration_samples.append({"id": f"train-{index:05d}", "input_sha256": digest,
            "inputs": {"data": {"path": relative, "sha256": digest}}})
        if (index + 1) % 100 == 0:
            print(f"calibration prepared {index + 1}/{len(selected)}", flush=True)
    write_json(output / "calibration-contract.json", {"schema_version": 1, "model_sha256": model_hash,
        "dataset_id": dataset_id, "split": "calibration", "preprocessing": {"id": preprocessing_id,
        "metadata": {"format": "image_folder", "image_preprocessing": PREPROCESS, "class_mapping": CLASSES,
        "selection": "500 unique train images sampled with Python random.Random(42) from sorted paths"}},
        "tensors": [{"name": "data", "shape": [1, 3, 224, 224], "dtype": "float32"}],
        "samples": calibration_samples, "quantization_eligible": True,
        "quantization_kind": "bounded_stream_reservoir_v1"})
    write_json(output / "calibration-manifest.json", {"schema_version": 2, "dataset_id": dataset_id,
        "split": "calibration", "preprocessing_id": preprocessing_id,
        "samples": [{"id": sample["id"], "label": CLASSES[path.parent.name],
                     "input_path": sample["inputs"]["data"]["path"],
                     "input_sha256": sample["input_sha256"],
                     "inputs": {"data": {"path": sample["inputs"]["data"]["path"],
                                         "sha256": sample["input_sha256"],
                                         "element_type": "float32", "shape": [3, 224, 224]}}}
                    for sample, path in zip(calibration_samples, selected, strict=True)]})
    tensor_path = output / "validation-input-0.bin"
    labels_path = output / "validation-labels-u32.bin"
    tensor_hash = hashlib.sha256()
    predictions = []
    with tensor_path.open("wb") as tensor_file, labels_path.open("wb") as labels_file:
        for index, path in enumerate(val):
            tensor = _preprocess_stream_image(path, PREPROCESS).astype("<f4", copy=False).reshape(1, 3, 224, 224)
            if index < 10:
                np.testing.assert_allclose(tensor[0], independent_reference(path), rtol=0, atol=1e-6)
            raw = tensor.tobytes()
            tensor_file.write(raw); tensor_hash.update(raw)
            label = CLASSES[path.parent.name]
            labels_file.write(np.asarray([label], dtype="<u4").tobytes())
            scores = session.run(None, {"data": tensor})[0]
            prediction = int(scores.argmax(axis=1)[0])
            predictions.append((path.relative_to(data_root).as_posix(), label, prediction, int(label == prediction)))
            if (index + 1) % 250 == 0:
                print(f"validation reference evaluated {index + 1}/{len(val)}", flush=True)
    with (output / "reference-predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["image_path", "expected_index", "predicted_index", "correct"])
        writer.writerows(predictions)
    write_json(output / "validation-manifest.json", {"schema_version": 3, "dataset_id": dataset_id,
        "split": "test", "preprocessing_id": preprocessing_id, "samples": [], "stream": {
            "sample_count": len(val), "batch_size": 1, "labels_path": labels_path.name, "labels_sha256": sha(labels_path),
            "inputs": [{"name": "data", "path": tensor_path.name, "sha256": tensor_hash.hexdigest(),
                        "element_type": "float32", "sample_shape": [3, 224, 224]}]}})
    write_json(output / "reference-metrics.json", {"evaluation_kind": "Imagenette subset top-1 accuracy",
        "validation_images": len(val), "correct": sum(row[3] for row in predictions),
        "accuracy": sum(row[3] for row in predictions) / len(val),
        "execution_provider": "CPUExecutionProvider", "intra_op_threads": 1, "inter_op_threads": 1,
        "onnxruntime_version": ort.__version__})
    print(json.dumps({"validation_images": len(val), "correct": sum(row[3] for row in predictions),
                      "accuracy": sum(row[3] for row in predictions) / len(val)}), flush=True)


if __name__ == "__main__":
    main()
