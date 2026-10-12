from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_io import DatasetFailure, _iter_image_files, inspect_dataset, prepare_dataset  # noqa: E402


ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "native" / "benchmark-worker" / "tests" / "fixtures" / "tiny-classifier-1x3.onnx"
TYPED_MODEL = ROOT / "native" / "benchmark-worker" / "tests" / "fixtures" / "typed-two-input.onnx"
TYPED_STREAM_MODEL = ROOT / "build" / "native" / "benchmark-worker" / "typed-fixtures" / "typed-two-input-dynamic.onnx"
IMAGE_MODEL = ROOT / "workers" / "quantization" / "tests" / "fixtures" / "image-classifier" / "image-classifier.onnx"
GRAY_IMAGE_MODEL = ROOT / "workers" / "quantization" / "tests" / "fixtures" / "grayscale-cnn" / "grayscale-cnn.onnx"
UINT8_IMAGE_MODEL = ROOT / "workers" / "quantization" / "tests" / "fixtures" / "uint8-classifier" / "uint8-classifier.onnx"
STREAM_MODEL = ROOT / "build" / "native" / "benchmark-worker" / "typed-fixtures" / "stream-classifier-dynamic-batch.onnx"


class DatasetReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not TYPED_STREAM_MODEL.is_file() or not STREAM_MODEL.is_file():
            generator = ROOT / "native" / "benchmark-worker" / "tests" / "generate_typed_fixture.py"
            TYPED_STREAM_MODEL.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(generator), str(TYPED_STREAM_MODEL.parent)], check=True)

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="quantforge-dataset-")
        self.root = Path(self.temporary.name)
        self.features = np.asarray(
            [[float(index % 3), float((index + 1) % 2), float(index % 2)] for index in range(30)],
            dtype=np.float32,
        )
        session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
        self.labels = np.asarray(
            [int(np.argmax(session.run(None, {"input": row[None, :]} )[0][0])) for row in self.features],
            dtype=np.int64,
        )
        self.settings = {"feature_columns": ["f0", "f1", "f2"], "target_column": "label",
                         "seed": 123, "validation_fraction": 0.2, "preprocessing": {"kind": "none"}}

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _run_native_stream(self, model: Path, output: Path, manifest: dict, contract: dict) -> dict:
        worker = ROOT / "build" / "native" / "benchmark-worker" / "Release" / "quantforge-benchmark-worker.exe"
        self.assertTrue(worker.is_file(), f"native ONNX Runtime worker was not built: {worker}")
        stream = manifest["stream"]
        request = {"protocol_version": 2, "request_id": "dataset-format-stream-test", "operation": "typed_stream_eval",
            "inputs": {"model_path": str(model.resolve()), "tensors": [
                {"name": tensor["name"], "path": str((output / tensor["path"]).resolve()),
                 "element_type": tensor["element_type"], "sample_shape": tensor["sample_shape"]}
                for tensor in stream["inputs"]],
                "labels_file_path": str((output / stream["labels_path"]).resolve()),
                "sample_count": stream["sample_count"], "batch_size": stream["batch_size"],
                "adapter": contract["output_adapter"]},
            "settings": {"graph_optimization_level": "disable", "warmup_runs": 1, "rounds": 1, "runs_per_round": 1},
            "limits": {"timeout_seconds": 60}, "output_dir": str(output.resolve())}
        completed = subprocess.run([str(worker)], input=(json.dumps(request, separators=(",", ":")) + "\n").encode(),
            capture_output=True, timeout=90, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr.decode("utf-8", errors="replace"))
        response = json.loads(completed.stdout.decode("utf-8"))
        self.assertEqual(response["status"], "ok", response)
        return response["result"]

    def _source(self, file_format: str) -> tuple[Path, dict]:
        labels_path = None
        settings = dict(self.settings)
        path = self.root / f"data.{file_format}"
        if file_format == "csv":
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["f0", "f1", "f2", "label"])
                writer.writerows([*map(float, row), int(label)] for row, label in zip(self.features, self.labels, strict=True))
        elif file_format == "parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq
            pq.write_table(pa.table({**{f"f{i}": self.features[:, i] for i in range(3)}, "label": self.labels}), path)
        elif file_format == "npy":
            np.save(path, self.features, allow_pickle=False)
            labels_path = self.root / "labels.npy"
            np.save(labels_path, self.labels, allow_pickle=False)
            settings["labels_path"] = str(labels_path)
        else:
            np.savez(path, features=self.features, labels=self.labels)
            settings.update({"feature_array": "features", "label_array": "labels"})
        return path, settings

    def test_all_supported_formats_prepare_disjoint_partitions_and_run_real_onnx_inference(self) -> None:
        for file_format in ("csv", "parquet", "npy", "npz"):
            with self.subTest(file_format=file_format):
                source, settings = self._source(file_format)
                settings["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
                if settings.get("labels_path"):
                    settings["labels_sha256"] = hashlib.sha256(Path(settings["labels_path"]).read_bytes()).hexdigest()
                metadata = inspect_dataset(str(source), settings)
                self.assertEqual(metadata["row_count"], len(self.labels))
                model_digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
                output = self.root / f"prepared-{file_format}"
                output.mkdir()
                result = prepare_dataset(str(source), str(output), str(MODEL), model_digest, settings)
                calibration = json.loads((output / "calibration-manifest.json").read_text())
                evaluation = json.loads((output / "validation-manifest.json").read_text())
                self.assertFalse({row["id"] for row in calibration["samples"]} & {row["id"] for row in evaluation["samples"]})
                self.assertFalse({row["input_sha256"] for row in calibration["samples"]} & {row["input_sha256"] for row in evaluation["samples"]})
                self.assertEqual(result["calibration_count"] + result["evaluation_count"], len(self.labels))
                session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
                for sample in evaluation["samples"]:
                    tensor = np.fromfile(output / sample["input_path"], dtype="<f4").reshape(1, 3)
                    prediction = int(np.argmax(session.run(None, {"input": tensor})[0][0]))
                    self.assertEqual(prediction, sample["label"])

    def test_split_is_stable_and_preprocessing_uses_training_partition_only(self) -> None:
        source, settings = self._source("csv")
        settings.update({"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                         "preprocessing": {"kind": "standardize"}})
        model_digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
        first, second = self.root / "first", self.root / "second"
        first.mkdir(); second.mkdir()
        prepare_dataset(str(source), str(first), str(MODEL), model_digest, settings)
        prepare_dataset(str(source), str(second), str(MODEL), model_digest, settings)
        self.assertEqual((first / "dataset-config.json").read_bytes(), (second / "dataset-config.json").read_bytes())
        self.assertEqual((first / "validation-manifest.json").read_bytes(), (second / "validation-manifest.json").read_bytes())

    def test_rejects_wrong_feature_count_missing_values_and_wrong_npz_keys(self) -> None:
        source, settings = self._source("csv")
        with self.assertRaisesRegex(DatasetFailure, "does not match model input shape"):
            wrong = dict(settings, feature_columns=["f0", "f1"])
            wrong["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
            output = self.root / "wrong-shape"; output.mkdir()
            prepare_dataset(str(source), str(output), str(MODEL), hashlib.sha256(MODEL.read_bytes()).hexdigest(), wrong)
        missing = self.root / "missing.csv"
        missing.write_text("f0,f1,f2,label\n1,,0,0\n0,1,0,1\n", encoding="utf-8")
        with self.assertRaisesRegex(DatasetFailure, "require an explicit"):
            missing_settings = dict(settings, source_sha256=hashlib.sha256(missing.read_bytes()).hexdigest())
            output = self.root / "missing-out"; output.mkdir()
            prepare_dataset(str(missing), str(output), str(MODEL), hashlib.sha256(MODEL.read_bytes()).hexdigest(), missing_settings)
        archive = self.root / "bad.npz"; np.savez(archive, x=self.features, y=self.labels)
        with self.assertRaisesRegex(DatasetFailure, "feature_array"):
            inspect_dataset(str(archive), {"feature_array": "absent", "label_array": "y"})

    def test_typed_csv_mapping_writes_aligned_typed_inputs_and_runs_ort(self) -> None:
        source = self.root / "typed.csv"
        rows = [[float(index + 1), 2, 0] for index in range(20)]
        with source.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["feature", "token", "label"])
            writer.writerows(rows)
        contract = {
            "schema_version": 2,
            "inputs": [
                {"name": "left", "element_type": "float32", "shape": [1, 1], "layout": "nc", "source": "feature"},
                {"name": "right", "element_type": "int64", "shape": [1, 1], "layout": "nc", "source": "token"},
            ],
            "outputs": [
                {"name": "sum", "element_type": "float32", "shape": [1, 1], "layout": "nc"},
                {"name": "scores", "element_type": "float32", "shape": [1, 2], "layout": "nc"},
            ],
            "output_adapter": {"kind": "scores", "tensor": "scores", "class_dimension": 1,
                               "labels": ["positive", "negative"], "logits": True, "top_k": 2},
        }
        settings = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "feature_columns": ["feature", "token"], "target_column": "label", "seed": 4,
                    "validation_fraction": 0.2, "preprocessing": {"kind": "none"}, "typed_contract": contract}
        output = self.root / "typed-prepared"; output.mkdir()
        result = prepare_dataset(str(source), str(output), str(TYPED_MODEL), hashlib.sha256(TYPED_MODEL.read_bytes()).hexdigest(), settings)
        self.assertFalse(result["quantization_eligible"])
        manifest = json.loads((output / "validation-manifest.json").read_text())
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(set(manifest["samples"][0]["inputs"]), {"left", "right"})
        session = ort.InferenceSession(str(TYPED_MODEL), providers=["CPUExecutionProvider"])
        for sample in manifest["samples"]:
            left = np.fromfile(output / sample["inputs"]["left"]["path"], dtype="<f4").reshape(1, 1)
            right = np.fromfile(output / sample["inputs"]["right"]["path"], dtype="<i8").reshape(1, 1)
            scores = session.run(["scores"], {"left": left, "right": right})[0]
            self.assertEqual(int(np.argmax(scores[0])), sample["label"])

    def test_typed_mapping_rejects_lossy_integer_conversion(self) -> None:
        source = self.root / "fractional.csv"
        source.write_text("feature,token,label\n1.5,2,0\n2.5,2,0\n", encoding="utf-8")
        contract = {"schema_version": 2,
            "inputs": [{"name": "left", "element_type": "float32", "shape": [1, 1], "layout": "nc", "source": "token"},
                       {"name": "right", "element_type": "int64", "shape": [1, 1], "layout": "nc", "source": "feature"}],
            "outputs": [{"name": "sum", "element_type": "float32", "shape": [1, 1], "layout": "nc"},
                        {"name": "scores", "element_type": "float32", "shape": [1, 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "scores", "class_dimension": 1, "labels": [], "logits": True, "top_k": 1}}
        settings = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "feature_columns": ["feature", "token"],
                    "target_column": "label", "typed_contract": contract, "preprocessing": {"kind": "none"}}
        output = self.root / "typed-invalid"; output.mkdir()
        with self.assertRaisesRegex(DatasetFailure, "would lose fractional"):
            prepare_dataset(str(source), str(output), str(TYPED_MODEL), hashlib.sha256(TYPED_MODEL.read_bytes()).hexdigest(), settings)

    def test_typed_parquet_named_columns_preserve_input_alignment(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq
        source = self.root / "typed.parquet"
        pq.write_table(pa.table({"feature": np.arange(1, 21, dtype=np.float32),
                                 "token": np.full(20, 2, dtype=np.int64),
                                 "label": np.zeros(20, dtype=np.int64)}), source)
        contract = {
            "schema_version": 2,
            "inputs": [
                {"name": "left", "element_type": "float32", "shape": [1, 1], "layout": "nc", "source": "feature"},
                {"name": "right", "element_type": "int64", "shape": [1, 1], "layout": "nc", "source": "token"},
            ],
            "outputs": [
                {"name": "sum", "element_type": "float32", "shape": [1, 1], "layout": "nc"},
                {"name": "scores", "element_type": "float32", "shape": [1, 2], "layout": "nc"},
            ],
            "output_adapter": {"kind": "scores", "tensor": "scores", "class_dimension": 1,
                               "labels": [], "logits": True, "top_k": 1},
        }
        settings = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "feature_columns": ["feature", "token"], "target_column": "label", "seed": 9,
                    "validation_fraction": 0.2, "preprocessing": {"kind": "none"}, "typed_contract": contract}
        output = self.root / "typed-parquet"; output.mkdir()
        prepare_dataset(str(source), str(output), str(TYPED_MODEL), hashlib.sha256(TYPED_MODEL.read_bytes()).hexdigest(), settings)
        manifest = json.loads((output / "validation-manifest.json").read_text())
        session = ort.InferenceSession(str(TYPED_MODEL), providers=["CPUExecutionProvider"])
        for sample in manifest["samples"]:
            left = np.fromfile(output / sample["inputs"]["left"]["path"], dtype="<f4").reshape(1, 1)
            right = np.fromfile(output / sample["inputs"]["right"]["path"], dtype="<i8").reshape(1, 1)
            self.assertEqual(int(np.argmax(session.run(["scores"], {"left": left, "right": right})[0][0])), sample["label"])

    def test_raw_jpeg_png_image_folder_preprocesses_and_runs_real_onnx(self) -> None:
        from PIL import Image
        from dataset_io import _read_image_rows
        root = self.root / "images"
        for label, pixel in (("cat", (255, 0, 0)), ("dog", (0, 0, 255))):
            (root / label).mkdir(parents=True)
            Image.new("RGB", (3, 2), pixel).save(root / label / "sample.png")
            Image.new("RGB", (3, 2), pixel).save(root / label / "sample.jpg")
        config = {"image_preprocessing": {"resize": [1, 1], "color": "rgb", "layout": "nchw", "dtype": "float32", "scale": "zero_one"}}
        first = _read_image_rows(root, config)
        second = _read_image_rows(root, config)
        self.assertEqual(first["sha256"], second["sha256"])
        np.testing.assert_array_equal(first["features"], second["features"])
        self.assertEqual(first["features"].shape, (4, 3))
        self.assertGreater(first["features"][0, 0], 0.9)
        contract = {"schema_version": 2,
            "inputs": [{"name": "input", "element_type": "float32", "shape": ["batch", 3], "layout": "explicit", "source": "image"}],
            "outputs": [{"name": "output", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "output", "class_dimension": 1, "labels": [], "logits": True, "top_k": 1}}
        settings = {"source_sha256": "image-folder", "seed": 7, "validation_fraction": 0.5,
            "preprocessing": {"kind": "none"}, "typed_contract": contract, **config}
        output = self.root / "prepared-images"; output.mkdir()
        prepare_dataset(str(root), str(output), str(MODEL), hashlib.sha256(MODEL.read_bytes()).hexdigest(), settings)
        manifest = json.loads((output / "validation-manifest.json").read_text())
        session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
        correct = 0
        for sample in manifest["samples"]:
            tensor = np.fromfile(output / sample["inputs"]["input"]["path"], dtype="<f4").reshape(1, 3)
            prediction = int(np.argmax(session.run(None, {"input": tensor})[0][0]))
            correct += prediction == sample["label"]
        self.assertEqual(correct, len(manifest["samples"]))

    def test_csv_image_manifest_runs_preprocessing_and_real_onnx(self) -> None:
        from PIL import Image
        root = self.root / "manifest-images"
        root.mkdir()
        records = []
        # Include both relative and absolute paths and both supported encodings.
        for label, pixel, name in (("cat", (255, 0, 0), "cat.jpg"), ("dog", (0, 0, 255), "dog.png")):
            path = root / name
            Image.new("RGB", (3, 2), pixel).save(path)
            records.append((name, label))
        records.append((str(root / "cat.jpg"), "cat"))
        manifest_path = self.root / "images.csv"
        with manifest_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_path", "label"])
            writer.writerows(records)
        from dataset_io import inspect_dataset
        settings = {"image_manifest": True, "image_root": str(root)}
        preview = inspect_dataset(str(manifest_path), settings)
        self.assertEqual(preview["format"], "image_manifest")
        self.assertEqual(preview["classes"], ["cat", "dog"])
        self.assertEqual(preview["row_count"], 3)
        contract = {"schema_version": 2,
            "inputs": [{"name": "image", "element_type": "float32", "shape": ["batch", 3, 1, 1], "layout": "nchw", "source": "image"}],
            "outputs": [{"name": "scores", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "scores", "class_dimension": 1, "labels": ["cat", "dog"], "logits": True, "top_k": 1}}
        settings.update({"source_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "seed": 7, "validation_fraction": 0.5,
            "preprocessing": {"kind": "none"}, "typed_contract": contract,
            "image_preprocessing": {"resize": [1, 1], "color": "rgb", "layout": "nchw", "dtype": "float32", "scale": "zero_one"}})
        output = self.root / "prepared-manifest-images"
        output.mkdir()
        prepared = prepare_dataset(str(manifest_path), str(output), str(IMAGE_MODEL),
            hashlib.sha256(IMAGE_MODEL.read_bytes()).hexdigest(), settings)
        self.assertEqual(prepared["format"], "image_manifest")
        validation = json.loads((output / "validation-manifest.json").read_text())
        session = ort.InferenceSession(str(IMAGE_MODEL), providers=["CPUExecutionProvider"])
        correct = 0
        for sample in validation["samples"]:
            tensor_path = output / sample["inputs"]["image"]["path"]
            image = np.fromfile(tensor_path, dtype="<f4").reshape(1, 3, 1, 1)
            scores = session.run(["scores"], {"image": image})[0]
            correct += int(np.argmax(scores[0])) == sample["label"]
        self.assertEqual(correct, len(validation["samples"]))

    def test_image_float32_calibration_generates_real_static_int8_candidate(self) -> None:
        import onnx
        from PIL import Image
        from dataset_io import prepare_dataset
        from worker import _quantize_static
        image_root = self.root / "quant-images"
        for label, pixel in (("cat", (255, 0, 0)), ("dog", (0, 0, 255))):
            (image_root / label).mkdir(parents=True)
            for index in range(8):
                Image.new("RGB", (3, 2), pixel).save(image_root / label / f"{index}.png")
        contract = {"schema_version": 2,
            "inputs": [{"name": "image", "element_type": "float32", "shape": ["batch", 3, 1, 1], "layout": "nchw", "source": "image"}],
            "outputs": [{"name": "scores", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "scores", "class_dimension": 1, "labels": ["cat", "dog"], "logits": True, "top_k": 1}}
        config = {"source_sha256": "image-folder", "seed": 17, "validation_fraction": 0.25,
            "preprocessing": {"kind": "none"}, "typed_contract": contract,
            "image_preprocessing": {"resize": [1, 1], "color": "rgb", "layout": "nchw", "dtype": "float32", "scale": "zero_one"}}
        prepared_root = self.root / "prepared-quant-images"
        prepared_root.mkdir()
        prepared = prepare_dataset(str(image_root), str(prepared_root), str(IMAGE_MODEL),
            hashlib.sha256(IMAGE_MODEL.read_bytes()).hexdigest(), config)
        self.assertTrue(prepared["quantization_eligible"], prepared.get("quantization_reason"))
        calibration = prepared_root / "calibration-contract.json"
        candidate_dir = self.root / "quantized-image-model"
        candidate_dir.mkdir()
        result = _quantize_static({"inputs": {"model_path": str(IMAGE_MODEL),
                "model_sha256": hashlib.sha256(IMAGE_MODEL.read_bytes()).hexdigest(),
                "calibration_contract_path": str(calibration)},
            "settings": {"quant_format": "QDQ", "calibration_method": "MinMax", "per_channel": False,
                "reduce_range": False, "op_types_to_quantize": ["Conv"]},
            "output_dir": str(candidate_dir)})
        self.assertTrue(result["validated_onnx"])
        self.assertEqual(result["calibration_sample_count"], prepared["calibration_count"])
        model = onnx.load(result["model_path"])
        self.assertTrue(any(node.op_type in {"QuantizeLinear", "QLinearConv"} for node in model.graph.node))
        session = ort.InferenceSession(result["model_path"], providers=["CPUExecutionProvider"])
        validation = json.loads((prepared_root / "validation-manifest.json").read_text())
        correct = 0
        for sample in validation["samples"]:
            image = np.fromfile(prepared_root / sample["inputs"]["image"]["path"], dtype="<f4").reshape(1, 3, 1, 1)
            correct += int(np.argmax(session.run(["scores"], {"image": image})[0][0])) == sample["label"]
        self.assertEqual(correct, len(validation["samples"]))

    def test_structurally_distinct_grayscale_cnn_quantizes_and_evaluates_real_images(self) -> None:
        import onnx
        from PIL import Image
        from dataset_io import prepare_dataset
        from worker import _quantize_static
        image_root = self.root / "gray-images"
        for label, pixel in (("bright", 255), ("dark", 0)):
            (image_root / label).mkdir(parents=True)
            for index in range(8):
                Image.new("L", (6, 6), pixel).save(image_root / label / f"sample-{index}.png")
        digest = hashlib.sha256(GRAY_IMAGE_MODEL.read_bytes()).hexdigest()
        contract = {"schema_version": 2,
            "inputs": [{"name": "pixels", "element_type": "float32", "shape": ["batch", 1, 4, 4], "layout": "nchw", "source": "image"}],
            "outputs": [{"name": "scores", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "scores", "class_dimension": 1, "labels": ["bright", "dark"], "logits": True, "top_k": 1}}
        settings = {"source_sha256": "image-folder", "seed": 9, "validation_fraction": 0.25,
            "preprocessing": {"kind": "none"}, "typed_contract": contract,
            "image_preprocessing": {"preset": "mnist", "resize": [6, 6], "center_crop": [4, 4], "color": "grayscale", "layout": "nchw", "dtype": "float32", "scale": "zero_one", "interpolation": "nearest"}}
        prepared_root = self.root / "gray-prepared"; prepared_root.mkdir()
        prepared = prepare_dataset(str(image_root), str(prepared_root), str(GRAY_IMAGE_MODEL), digest, settings)
        self.assertTrue(prepared["quantization_eligible"], prepared.get("quantization_reason"))
        contract_path = prepared_root / "calibration-contract.json"
        candidate_dir = self.root / "gray-int8"; candidate_dir.mkdir()
        result = _quantize_static({"inputs": {"model_path": str(GRAY_IMAGE_MODEL), "model_sha256": digest,
                    "calibration_contract_path": str(contract_path)},
            "settings": {"quant_format": "QDQ", "calibration_method": "MinMax", "per_channel": False,
                         "reduce_range": False, "op_types_to_quantize": ["Conv"]}, "output_dir": str(candidate_dir)})
        self.assertTrue(result["validated_onnx"])
        self.assertEqual(result["calibration_sample_count"], prepared["calibration_count"])
        graph = onnx.load(result["model_path"])
        self.assertTrue(any(node.op_type == "QuantizeLinear" for node in graph.graph.node))
        validation = json.loads((prepared_root / "validation-manifest.json").read_text())
        session = ort.InferenceSession(result["model_path"], providers=["CPUExecutionProvider"])
        correct = 0
        for sample in validation["samples"]:
            image = np.fromfile(prepared_root / sample["inputs"]["pixels"]["path"], dtype="<f4").reshape(1, 1, 4, 4)
            correct += int(np.argmax(session.run(["scores"], {"pixels": image})[0][0])) == sample["label"]
        # Synthetic bright/dark labels are functional fixture labels, not a practical accuracy benchmark.
        self.assertEqual(correct, len(validation["samples"]))

    def test_uint8_image_dataset_runs_real_typed_onnx_inference(self) -> None:
        from PIL import Image
        image_root = self.root / "uint8-images"
        for label, pixel in (("red", (255, 0, 0)), ("blue", (0, 0, 255))):
            (image_root / label).mkdir(parents=True)
            for index in range(2):
                Image.new("RGB", (1, 1), pixel).save(image_root / label / f"{index}.png")
        model_hash = hashlib.sha256(UINT8_IMAGE_MODEL.read_bytes()).hexdigest()
        contract = {"schema_version": 2,
            "inputs": [{"name": "image", "element_type": "uint8", "shape": ["batch", 3, 1, 1], "layout": "nchw", "source": "image"}],
            "outputs": [{"name": "scores", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "scores", "class_dimension": 1, "labels": ["red", "blue"], "logits": True, "top_k": 1}}
        settings = {"source_sha256": "image-folder", "seed": 3, "validation_fraction": 0.5,
            "preprocessing": {"kind": "none"}, "typed_contract": contract,
            "image_preprocessing": {"resize": [1, 1], "color": "rgb", "layout": "nchw", "dtype": "uint8", "scale": "none"}}
        output = self.root / "uint8-prepared"; output.mkdir()
        result = prepare_dataset(str(image_root), str(output), str(UINT8_IMAGE_MODEL), model_hash, settings)
        self.assertFalse(result["quantization_eligible"])
        self.assertTrue(result.get("quantization_reason"))
        validation = json.loads((output / "validation-manifest.json").read_text())
        session = ort.InferenceSession(str(UINT8_IMAGE_MODEL), providers=["CPUExecutionProvider"])
        for sample in validation["samples"]:
            image = np.fromfile(output / sample["inputs"]["image"]["path"], dtype=np.uint8).reshape(1, 3, 1, 1)
            scores = session.run(["scores"], {"image": image})[0]
            self.assertEqual(int(scores.argmax(axis=1)[0]), sample["label"])

    def test_streaming_csv_preparation_produces_compact_hash_bound_batches(self) -> None:
        source, settings = self._source("csv")
        contract = {"schema_version": 2,
            "inputs": [{"name": "input", "element_type": "float32", "shape": ["batch", 3], "layout": "nc", "source": "f0,f1,f2"}],
            "outputs": [{"name": "output", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "output", "class_dimension": 1, "labels": ["zero", "one"], "logits": True, "top_k": 1}}
        settings.update({"streaming": True, "typed_contract": contract, "batch_size": 8, "memory_budget_bytes": 1024,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
        output = self.root / "streamed-csv"; output.mkdir()
        prepared = prepare_dataset(str(source), str(output), str(STREAM_MODEL), hashlib.sha256(STREAM_MODEL.read_bytes()).hexdigest(), settings)
        validation = json.loads((output / "validation-manifest.json").read_text())
        self.assertEqual(validation["schema_version"], 3)
        self.assertEqual(validation["stream"]["sample_count"], prepared["evaluation_count"])
        self.assertEqual(validation["samples"], [])
        tensor = validation["stream"]["inputs"][0]
        payload = np.fromfile(output / tensor["path"], dtype="<f4").reshape(-1, 3)
        labels = np.fromfile(output / validation["stream"]["labels_path"], dtype="<u4")
        session = ort.InferenceSession(str(STREAM_MODEL), providers=["CPUExecutionProvider"])
        predictions = session.run(["output"], {"input": payload})[0].argmax(axis=1)
        np.testing.assert_array_equal(predictions.astype(np.uint32), labels)

    def test_npz_archive_over_512_mib_runs_selected_arrays_through_real_ort_stream(self) -> None:
        source = self.root / "large-expanded.npz"
        feature_buffer, label_buffer = io.BytesIO(), io.BytesIO()
        np.save(feature_buffer, self.features, allow_pickle=False)
        np.save(label_buffer, self.labels, allow_pickle=False)
        header = io.BytesIO()
        expanded_payload = 512 * 1024 * 1024 + 1
        np.lib.format.write_array_header_1_0(header, {"descr": np.dtype("u1").str,
            "fortran_order": False, "shape": (expanded_payload,)})
        header_bytes = header.getvalue()
        with zipfile.ZipFile(source, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            archive.writestr("features.npy", feature_buffer.getvalue())
            archive.writestr("labels.npy", label_buffer.getvalue())
            with archive.open("unused.npy", "w", force_zip64=True) as entry:
                entry.write(header_bytes)
                remaining = expanded_payload
                zeros = bytes(1024 * 1024)
                while remaining:
                    count = min(len(zeros), remaining)
                    entry.write(zeros[:count])
                    remaining -= count
        self.assertGreater(source.stat().st_size, 512 * 1024 * 1024)
        inspected = inspect_dataset(str(source), {})
        self.assertEqual(inspected["row_count"], None)
        self.assertEqual([array["name"] for array in inspected["arrays"]], ["features", "labels", "unused"])
        self.assertGreater(inspected["source_bytes"], 512 * 1024 * 1024)
        selected_inspection = inspect_dataset(str(source), {"feature_array": "features", "label_array": "labels"})
        self.assertEqual(selected_inspection["row_count"], len(self.labels))
        contract = {"schema_version": 2,
            "inputs": [{"name": "input", "element_type": "float32", "shape": ["batch", 3], "layout": "nc", "source": "feature_0,feature_1,feature_2"}],
            "outputs": [{"name": "output", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "output", "class_dimension": 1, "labels": ["zero", "one"], "logits": True, "top_k": 1}}
        with source.open("rb") as stream:
            source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        settings = {"streaming": True, "typed_contract": contract, "target_column": "label",
            "feature_array": "features", "label_array": "labels", "seed": 19,
            "validation_fraction": 0.2, "batch_size": 8, "memory_budget_bytes": 1024,
            "source_sha256": source_hash}
        output = self.root / "large-expanded-stream"; output.mkdir()
        result = prepare_dataset(str(source), str(output), str(STREAM_MODEL),
            hashlib.sha256(STREAM_MODEL.read_bytes()).hexdigest(), settings)
        validation = json.loads((output / "validation-manifest.json").read_text())
        inference = self._run_native_stream(STREAM_MODEL, output, validation, contract)
        self.assertEqual(inference["sample_count"], result["evaluation_count"])
        self.assertEqual(inference["correct_count"], result["evaluation_count"])
        with zipfile.ZipFile(source) as archive:
            expanded_bytes = sum(item.file_size for item in archive.infolist())
        print("NPZ_SCALE_EVIDENCE " + json.dumps({"archive_bytes": source.stat().st_size,
            "expanded_bytes": expanded_bytes, "expanded_unused_member_bytes": expanded_payload,
            "evaluated_records": inference["sample_count"], "correct": inference["correct_count"],
            "native_worker_peak_working_set_bytes": inference["peak_working_set_bytes"],
            "staged_selected_array_bytes": sum(path.stat().st_size for path in output.rglob("*") if path.is_file())}, sort_keys=True))

    def test_one_million_csv_and_parquet_rows_run_through_real_streamed_onnx_inference(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq
        row_count = 1_000_000
        patterns = np.asarray([[0, 0, 0], [1, 0, 1], [2, 1, 0]], dtype=np.float32)
        session = ort.InferenceSession(str(STREAM_MODEL), providers=["CPUExecutionProvider"])
        labels_by_pattern = session.run(["output"], {"input": patterns})[0].argmax(axis=1).astype(np.int64)
        indices = np.arange(row_count, dtype=np.int32) % len(patterns)
        features = patterns[indices]
        labels = labels_by_pattern[indices].copy()
        table = pa.table({"f0": features[:, 0], "f1": features[:, 1], "f2": features[:, 2], "label": labels})
        contract = {"schema_version": 2,
            "inputs": [{"name": "input", "element_type": "float32", "shape": ["batch", 3], "layout": "nc", "source": "f0,f1,f2"}],
            "outputs": [{"name": "output", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "output", "class_dimension": 1, "labels": ["zero", "one"], "logits": True, "top_k": 1}}
        for file_format in ("CSV", "Parquet"):
            with self.subTest(file_format=file_format):
                started = time.perf_counter()
                source = self.root / f"million.{file_format.lower()}"
                if file_format == "CSV":
                    with source.open("w", newline="", encoding="utf-8") as stream:
                        writer = csv.writer(stream); writer.writerow(["f0", "f1", "f2", "label"])
                        writer.writerows((row[0], row[1], row[2], int(label)) for row, label in zip(features, labels, strict=True))
                else:
                    pq.write_table(table, source, row_group_size=65_536)
                with source.open("rb") as stream:
                    source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
                settings = {"streaming": True, "typed_contract": contract, "target_column": "label", "seed": 73,
                    "validation_fraction": 0.5, "batch_size": 1024, "memory_budget_bytes": 1024 * 1024,
                    "source_sha256": source_hash}
                output = self.root / f"million-{file_format.lower()}-stream"; output.mkdir()
                prepared = prepare_dataset(str(source), str(output), str(STREAM_MODEL),
                    hashlib.sha256(STREAM_MODEL.read_bytes()).hexdigest(), settings)
                calibration = json.loads((output / "calibration-manifest.json").read_text())
                validation = json.loads((output / "validation-manifest.json").read_text())
                first = self._run_native_stream(STREAM_MODEL, output, calibration, contract)
                second = self._run_native_stream(STREAM_MODEL, output, validation, contract)
                self.assertEqual(first["sample_count"] + second["sample_count"], row_count)
                self.assertEqual(first["correct_count"] + second["correct_count"], row_count)
                self.assertEqual(prepared["sample_count"], row_count)
                native_ms = first["evaluation_duration_ms"] + second["evaluation_duration_ms"]
                temporary_disk_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
                print("SCALE_EVIDENCE " + json.dumps({"format": file_format, "rows": row_count,
                    "source_bytes": source.stat().st_size, "batch_size": 1024, "memory_budget_bytes": 1024 * 1024,
                    "model_sha256": hashlib.sha256(STREAM_MODEL.read_bytes()).hexdigest(),
                    "cpu": first["benchmark"].get("cpu"), "runtime": first["benchmark"].get("runtime_version"),
                    "evaluation_rows": first["sample_count"] + second["sample_count"], "correct": first["correct_count"] + second["correct_count"],
                    "native_inference_ms": native_ms, "native_rows_per_second": row_count * 1000 / native_ms,
                    "peak_worker_working_set_bytes": max(first["peak_working_set_bytes"], second["peak_working_set_bytes"]),
                    "temporary_disk_bytes": temporary_disk_bytes,
                    "wall_seconds_dataset_write_prepare_and_inference": time.perf_counter() - started}, sort_keys=True))

    def test_streaming_csv_preserves_two_named_mixed_dtype_inputs(self) -> None:
        source = self.root / "typed-stream.csv"
        with source.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["left", "right", "label"])
            for index in range(32):
                writer.writerow([5.0 if index % 2 == 0 else -5.0, 0, "zero" if index % 2 == 0 else "one"])
        contract = {"schema_version": 2,
            "inputs": [
                {"name": "left", "element_type": "float32", "shape": ["batch", 1], "layout": "nc", "source": "left"},
                {"name": "right", "element_type": "int64", "shape": ["batch", 1], "layout": "nc", "source": "right"}],
            "outputs": [{"name": "scores", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "scores", "class_dimension": 1, "labels": ["zero", "one"], "logits": True, "top_k": 1}}
        settings = {"streaming": True, "typed_contract": contract, "target_column": "label", "seed": 17,
            "validation_fraction": 0.5, "batch_size": 1, "memory_budget_bytes": 64,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        output = self.root / "typed-stream-out"
        output.mkdir()
        prepared = prepare_dataset(str(source), str(output), str(TYPED_STREAM_MODEL), hashlib.sha256(TYPED_STREAM_MODEL.read_bytes()).hexdigest(), settings)
        self.assertEqual(prepared["format"], "csv")
        self.assertFalse(prepared["quantization_eligible"])
        self.assertIn("every model input to be float32", prepared["quantization_reason"])
        manifest = json.loads((output / "validation-manifest.json").read_text())
        self.assertEqual([tensor["element_type"] for tensor in manifest["stream"]["inputs"]], ["float32", "int64"])
        tensors = manifest["stream"]["inputs"]
        left = np.fromfile(output / tensors[0]["path"], dtype="<f4").reshape(-1, 1)
        right = np.fromfile(output / tensors[1]["path"], dtype="<i8").reshape(-1, 1)
        labels = np.fromfile(output / manifest["stream"]["labels_path"], dtype="<u4")
        session = ort.InferenceSession(str(TYPED_MODEL), providers=["CPUExecutionProvider"])
        predictions = [int(session.run(["scores"], {"left": left[index:index + 1], "right": right[index:index + 1]})[0].argmax(axis=1)[0]) for index in range(len(labels))]
        np.testing.assert_array_equal(np.asarray(predictions, dtype=np.uint32), labels)
        native = self._run_native_stream(TYPED_STREAM_MODEL, output, manifest, contract)
        self.assertEqual(native["sample_count"], len(labels))
        self.assertEqual(native["correct_count"], len(labels))

    def test_streaming_float32_calibration_is_bounded_reproducible_and_quantizes(self) -> None:
        from worker import _quantize_static

        source = self.root / "calibration-stream.csv"
        with source.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["f0", "f1", "f2", "label"])
            for index in range(64):
                values = (float(index % 7), float(index % 5), float(index % 3))
                writer.writerow([*values, int(index % 2)])
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        model_hash = hashlib.sha256(STREAM_MODEL.read_bytes()).hexdigest()
        contract = {"schema_version": 2,
            "inputs": [{"name": "input", "element_type": "float32", "shape": ["batch", 3], "layout": "nc", "source": "f0,f1,f2"}],
            "outputs": [{"name": "output", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "output", "class_dimension": 1, "labels": [], "logits": True, "top_k": 1}}
        settings = {"streaming": True, "typed_contract": contract, "target_column": "label", "seed": 19,
            "validation_fraction": 0.25, "batch_size": 8, "memory_budget_bytes": 1024,
            "calibration_sample_limit": 5, "calibration_seed": 37, "source_sha256": source_hash}
        roots = [self.root / "calibration-stream-a", self.root / "calibration-stream-b"]
        prepared = []
        for output in roots:
            output.mkdir()
            prepared.append(prepare_dataset(str(source), str(output), str(STREAM_MODEL), model_hash, settings))
        self.assertTrue(prepared[0]["quantization_eligible"], prepared[0].get("quantization_reason"))
        self.assertEqual(prepared[0]["calibration_sampling"]["selected_count"], 5)
        first_contract = json.loads((roots[0] / "calibration-contract.json").read_text())
        second_contract = json.loads((roots[1] / "calibration-contract.json").read_text())
        self.assertEqual([sample["input_sha256"] for sample in first_contract["samples"]],
                         [sample["input_sha256"] for sample in second_contract["samples"]])
        output_dir = roots[0] / "quantized"
        output_dir.mkdir()
        result = _quantize_static({"inputs": {"model_path": str(STREAM_MODEL), "model_sha256": model_hash,
            "calibration_contract_path": str(roots[0] / "calibration-contract.json")},
            "settings": {"quant_format": "QDQ", "calibration_method": "MinMax", "per_channel": False,
                         "reduce_range": False, "op_types_to_quantize": ["MatMul"]},
            "output_dir": str(output_dir)})
        self.assertTrue(result["validated_onnx"])
        quantized = Path(result["model_path"])
        session = ort.InferenceSession(str(quantized), providers=["CPUExecutionProvider"])
        outputs = session.run(None, {"input": np.ones((2, 3), dtype=np.float32)})
        self.assertEqual(outputs[0].shape, (2, 2))
        self.assertTrue(np.isfinite(outputs[0]).all())

    def test_streaming_parquet_preserves_mixed_typed_inputs_in_native_worker(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        source = self.root / "typed-stream.parquet"
        left = np.asarray([[5.0], [-5.0]] * 16, dtype=np.float32)
        right = np.zeros((32, 1), dtype=np.int64)
        labels = np.asarray([0 if value > 0 else 1 for value in left[:, 0]], dtype=np.uint32)
        pq.write_table(pa.table({"left": left[:, 0], "right": right[:, 0], "label": labels}), source, row_group_size=7)
        model_hash = hashlib.sha256(TYPED_STREAM_MODEL.read_bytes()).hexdigest()
        contract = {"schema_version": 2,
            "inputs": [
                {"name": "left", "element_type": "float32", "shape": ["batch", 1], "layout": "nc", "source": "left"},
                {"name": "right", "element_type": "int64", "shape": ["batch", 1], "layout": "nc", "source": "right"}],
            "outputs": [{"name": "scores", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "scores", "class_dimension": 1, "labels": ["zero", "one"], "logits": True, "top_k": 1}}
        settings = {"streaming": True, "typed_contract": contract, "target_column": "label", "seed": 43,
            "validation_fraction": 0.5, "batch_size": 4, "memory_budget_bytes": 64,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        output = self.root / "typed-parquet-out"
        output.mkdir()
        prepared = prepare_dataset(str(source), str(output), str(TYPED_STREAM_MODEL), model_hash, settings)
        manifest = json.loads((output / "validation-manifest.json").read_text())
        self.assertFalse(prepared["quantization_eligible"])
        result = self._run_native_stream(TYPED_STREAM_MODEL, output, manifest, contract)
        self.assertEqual(result["sample_count"], prepared["evaluation_count"])
        self.assertEqual(result["correct_count"], prepared["evaluation_count"])

    def test_streaming_budget_rejects_oversize_batches_and_cancellation_cleans_payloads(self) -> None:
        source, settings = self._source("csv")
        contract = {"schema_version": 2,
            "inputs": [{"name": "input", "element_type": "float32", "shape": ["batch", 3], "layout": "nc", "source": "f0,f1,f2"}],
            "outputs": [{"name": "output", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "output", "class_dimension": 1, "labels": [], "logits": True, "top_k": 1}}
        settings.update({"streaming": True, "typed_contract": contract, "batch_size": 1,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
        too_small = self.root / "stream-budget-too-small"; too_small.mkdir()
        with self.assertRaisesRegex(DatasetFailure, "memory budget"):
            prepare_dataset(str(source), str(too_small), str(STREAM_MODEL), hashlib.sha256(STREAM_MODEL.read_bytes()).hexdigest(),
                {**settings, "memory_budget_bytes": 4})
        cancelled = self.root / "stream-cancelled"; cancelled.mkdir()
        marker = self.root / "cancel-stream.marker"; marker.write_text("cancel", encoding="utf-8")
        with self.assertRaisesRegex(DatasetFailure, "cancelled"):
            prepare_dataset(str(source), str(cancelled), str(STREAM_MODEL), hashlib.sha256(STREAM_MODEL.read_bytes()).hexdigest(),
                {**settings, "memory_budget_bytes": 64, "cancel_file": str(marker)})
        self.assertEqual(list(cancelled.glob("*.bin")), [])

    def test_streaming_parquet_rows_run_through_real_onnx_runtime(self) -> None:
        source, settings = self._source("parquet")
        contract = {"schema_version": 2,
            "inputs": [{"name": "input", "element_type": "float32", "shape": ["batch", 3], "layout": "nc", "source": "f0,f1,f2"}],
            "outputs": [{"name": "output", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "output", "class_dimension": 1, "labels": [], "logits": True, "top_k": 1}}
        settings.update({"streaming": True, "typed_contract": contract, "batch_size": 8, "memory_budget_bytes": 1024,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
        output = self.root / "streamed-parquet"
        output.mkdir()
        prepared = prepare_dataset(str(source), str(output), str(STREAM_MODEL), hashlib.sha256(STREAM_MODEL.read_bytes()).hexdigest(), settings)
        self.assertEqual(prepared["format"], "parquet")
        manifest = json.loads((output / "validation-manifest.json").read_text())
        tensor = manifest["stream"]["inputs"][0]
        features = np.fromfile(output / tensor["path"], dtype="<f4").reshape(-1, 3)
        labels = np.fromfile(output / manifest["stream"]["labels_path"], dtype="<u4")
        session = ort.InferenceSession(str(STREAM_MODEL), providers=["CPUExecutionProvider"])
        predictions = session.run(["output"], {"input": features})[0].argmax(axis=1)
        np.testing.assert_array_equal(predictions.astype(np.uint32), labels)
        native = self._run_native_stream(STREAM_MODEL, output, manifest, contract)
        self.assertEqual(native["sample_count"], len(labels))
        self.assertEqual(native["correct_count"], len(labels))

    def test_streaming_npy_and_npz_use_bounded_rows_and_real_onnx(self) -> None:
        for file_format in ("npy", "npz"):
            with self.subTest(file_format=file_format):
                source, settings = self._source(file_format)
                contract = {"schema_version": 2,
                    "inputs": [{"name": "input", "element_type": "float32", "shape": ["batch", 3], "layout": "nc", "source": "feature_0,feature_1,feature_2"}],
                    "outputs": [{"name": "output", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
                    "output_adapter": {"kind": "scores", "tensor": "output", "class_dimension": 1, "labels": [], "logits": True, "top_k": 1}}
                settings.update({"streaming": True, "typed_contract": contract, "target_column": "label", "batch_size": 8, "memory_budget_bytes": 1024,
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
                if settings.get("labels_path"):
                    labels_source = Path(settings["labels_path"])
                    settings["labels_sha256"] = hashlib.sha256(labels_source.read_bytes()).hexdigest()
                output = self.root / f"streamed-{file_format}"
                output.mkdir()
                prepared = prepare_dataset(str(source), str(output), str(STREAM_MODEL), hashlib.sha256(STREAM_MODEL.read_bytes()).hexdigest(), settings)
                manifest = json.loads((output / "validation-manifest.json").read_text())
                tensor = manifest["stream"]["inputs"][0]
                features = np.fromfile(output / tensor["path"], dtype="<f4").reshape(-1, 3)
                labels = np.fromfile(output / manifest["stream"]["labels_path"], dtype="<u4")
                session = ort.InferenceSession(str(STREAM_MODEL), providers=["CPUExecutionProvider"])
                predictions = []
                for start in range(0, len(features), 8):
                    batch = features[start:start + 8]
                    predictions.extend(session.run(["output"], {"input": batch})[0].argmax(axis=1).tolist())
                np.testing.assert_array_equal(np.asarray(predictions, dtype=np.uint32), labels)
                self.assertEqual(prepared["evaluation_count"], len(labels))
                native = self._run_native_stream(STREAM_MODEL, output, manifest, contract)
                self.assertEqual(native["sample_count"], len(labels))
                self.assertEqual(native["correct_count"], len(labels))

    def test_streaming_image_folder_preprocesses_one_batch_and_runs_real_onnx(self) -> None:
        contract = {"schema_version": 2,
            "inputs": [{"name": "image", "element_type": "float32", "shape": ["batch", 3, 1, 1], "layout": "nchw", "source": "image"}],
            "outputs": [{"name": "scores", "element_type": "float32", "shape": ["batch", 2], "layout": "nc"}],
            "output_adapter": {"kind": "scores", "tensor": "scores", "class_dimension": 1, "labels": ["cat", "dog"], "logits": True, "top_k": 1}}
        settings = {"streaming": True, "typed_contract": contract, "source_sha256": "image-folder", "seed": 11,
            "validation_fraction": 0.5, "batch_size": 1, "memory_budget_bytes": 64,
            "image_preprocessing": {"resize": [1, 1], "color": "rgb", "layout": "nchw", "dtype": "float32", "scale": "zero_one"}}
        output = self.root / "streamed-images"
        output.mkdir()
        prepared = prepare_dataset(str(IMAGE_MODEL.parent), str(output), str(IMAGE_MODEL), hashlib.sha256(IMAGE_MODEL.read_bytes()).hexdigest(), settings)
        self.assertEqual(prepared["format"], "image_folder")
        manifest = json.loads((output / "validation-manifest.json").read_text())
        tensor = manifest["stream"]["inputs"][0]
        images = np.fromfile(output / tensor["path"], dtype="<f4").reshape(-1, 3, 1, 1)
        labels = np.fromfile(output / manifest["stream"]["labels_path"], dtype="<u4")
        session = ort.InferenceSession(str(IMAGE_MODEL), providers=["CPUExecutionProvider"])
        predictions = [int(session.run(["scores"], {"image": image[None, ...]})[0].argmax(axis=1)[0]) for image in images]
        np.testing.assert_array_equal(np.asarray(predictions, dtype=np.uint32), labels)
        self.assertEqual(prepared["sample_count"], 4)
        native = self._run_native_stream(IMAGE_MODEL, output, manifest, contract)
        self.assertEqual(native["sample_count"], len(labels))
        self.assertEqual(native["correct_count"], len(labels))

        mapped_output = self.root / "streamed-images-explicit-labels"
        mapped_output.mkdir()
        mapped = prepare_dataset(str(IMAGE_MODEL.parent), str(mapped_output), str(IMAGE_MODEL),
                                 hashlib.sha256(IMAGE_MODEL.read_bytes()).hexdigest(),
                                 {**settings, "label_mapping": {"cat": 217, "dog": 701}})
        self.assertEqual(mapped["sample_count"], 4)
        mapped_manifest = json.loads((mapped_output / "validation-manifest.json").read_text())
        mapped_labels = np.fromfile(mapped_output / mapped_manifest["stream"]["labels_path"], dtype="<u4")
        self.assertTrue(set(mapped_labels).issubset({217, 701}))

        manifest_path = self.root / "images.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream); writer.writerow(["image_path", "label"])
            for label in ("cat", "dog"):
                for name in ("image.jpg", "image.png"):
                    writer.writerow([f"{label}/{name}", label])
        manifest_settings = {**settings, "image_manifest": True, "image_root": str(IMAGE_MODEL.parent),
            "source_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
        manifest_output = self.root / "streamed-image-manifest"
        manifest_output.mkdir()
        manifest_prepared = prepare_dataset(str(manifest_path), str(manifest_output), str(IMAGE_MODEL), hashlib.sha256(IMAGE_MODEL.read_bytes()).hexdigest(), manifest_settings)
        self.assertEqual(manifest_prepared["format"], "image_manifest")
        manifest = json.loads((manifest_output / "validation-manifest.json").read_text())
        tensor = manifest["stream"]["inputs"][0]
        images = np.fromfile(manifest_output / tensor["path"], dtype="<f4").reshape(-1, 3, 1, 1)
        labels = np.fromfile(manifest_output / manifest["stream"]["labels_path"], dtype="<u4")
        session = ort.InferenceSession(str(IMAGE_MODEL), providers=["CPUExecutionProvider"])
        predictions = [int(session.run(["scores"], {"image": image[None, ...]})[0].argmax(axis=1)[0]) for image in images]
        np.testing.assert_array_equal(np.asarray(predictions, dtype=np.uint32), labels)
        native = self._run_native_stream(IMAGE_MODEL, manifest_output, manifest, contract)
        self.assertEqual(native["sample_count"], len(labels))
        self.assertEqual(native["correct_count"], len(labels))

    def test_large_image_directory_external_sort_is_deterministic_and_cleans_temporary_runs(self) -> None:
        import tracemalloc

        root = self.root / "wide-image-directory"
        root.mkdir()
        for index in range(12_000):
            (root / f"sample-{11_999 - index:05d}.jpg").write_bytes(b"synthetic-path-entry")
        temp_root = Path(tempfile.gettempdir())
        before = set(temp_root.glob("quantforge-image-sort-*"))

        def consume() -> tuple[int, str, str]:
            count = 0
            first = last = ""
            for path in _iter_image_files(root):
                relative = path.relative_to(root).as_posix()
                first = first or relative
                last = relative
                count += 1
            return count, first, last

        tracemalloc.start()
        result = consume()
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertEqual(result, (12_000, "sample-00000.jpg", "sample-11999.jpg"))
        self.assertEqual(consume(), result)
        self.assertLess(peak, 32 * 1024 * 1024)
        self.assertEqual(set(temp_root.glob("quantforge-image-sort-*")), before)

        cancel = self.root / "cancel-image-sort.marker"
        cancel.write_text("cancel", encoding="utf-8")
        with self.assertRaisesRegex(DatasetFailure, "cancelled"):
            list(_iter_image_files(root, cancel_file=str(cancel)))
        self.assertEqual(set(temp_root.glob("quantforge-image-sort-*")), before)

    def test_image_directory_junction_is_resolved_before_containment_check(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows directory junction behavior")
        target = self.root / "junction-target"
        target.mkdir()
        junction = self.root / "junction-alias"
        created = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(junction), str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(created.returncode, 0, created.stderr or created.stdout)
        try:
            image = junction / "sample.png"
            image.write_bytes(b"synthetic path entry")
            self.assertFalse(image.resolve().is_relative_to(junction))
            self.assertEqual(list(_iter_image_files(junction)), [image])
        finally:
            junction.rmdir()

    def test_corrupt_image_is_not_silently_skipped(self) -> None:
        from dataset_io import _read_image_rows
        root = self.root / "corrupt"
        for label in ("a", "b"):
            (root / label).mkdir(parents=True)
            (root / label / "bad.png").write_bytes(b"not a PNG")
        with self.assertRaisesRegex(DatasetFailure, "cannot decode image"):
            _read_image_rows(root, {"image_preprocessing": {"resize": [1, 1], "color": "grayscale", "layout": "nchw", "dtype": "float32"}})

    def test_image_preprocessing_values_layout_scaling_normalization_and_crop(self) -> None:
        from PIL import Image
        from dataset_io import _read_image_rows
        root = self.root / "pixel-values"
        (root / "a").mkdir(parents=True); (root / "b").mkdir()
        pixels = np.asarray([[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                             [[255, 255, 255], [0, 0, 0], [128, 64, 32]],
                             [[10, 20, 30], [40, 50, 60], [70, 80, 90]]], dtype=np.uint8)
        Image.fromarray(pixels).save(root / "a" / "one.png")
        Image.fromarray(pixels).save(root / "b" / "two.jpg", quality=100, subsampling=0)
        base = {"resize": [3, 3], "color": "rgb", "layout": "nchw", "dtype": "float32", "scale": "none", "interpolation": "nearest"}
        nchw = _read_image_rows(root, {"image_preprocessing": base})["features"][0].reshape(3, 3, 3)
        np.testing.assert_array_equal(nchw[:, 0, 0], np.asarray([255, 0, 0], dtype=np.float32))
        nhwc_config = {**base, "layout": "nhwc", "center_crop": [1, 1], "mean": [10, 20, 30], "std": [5, 10, 15]}
        center = _read_image_rows(root, {"image_preprocessing": nhwc_config})["features"][0].reshape(1, 1, 3)
        np.testing.assert_array_equal(center[0, 0], np.asarray([-2.0, -2.0, -2.0], dtype=np.float32))
        uint8 = _read_image_rows(root, {"image_preprocessing": {**base, "dtype": "uint8"}})["features"]
        self.assertEqual(uint8.dtype, np.uint8)
        self.assertEqual(int(uint8[0, 0]), 255)

    def test_shortest_side_resize_preserves_aspect_and_explicit_output_indices(self) -> None:
        from PIL import Image
        from dataset_io import _preprocess_stream_image, _read_image_rows
        root = self.root / "imagenette-like"
        for label in ("n01440764", "n02102040"):
            (root / label).mkdir(parents=True)
            image = np.zeros((4, 8, 3), dtype=np.uint8)
            image[:, :4, 0] = 255
            image[:, 4:, 1] = 255
            Image.fromarray(image).save(root / label / "sample.png")
        config = {"resize_shortest_side": 4, "center_crop": [4, 4], "color": "rgb",
                  "layout": "nchw", "dtype": "float32", "scale": "none", "interpolation": "nearest"}
        mapping = {"n01440764": 0, "n02102040": 217}
        prepared = _read_image_rows(root, {"image_preprocessing": config, "label_mapping": mapping})
        np.testing.assert_array_equal(prepared["labels"], np.asarray([0, 217], dtype=np.uint32))
        expected = _preprocess_stream_image(root / "n01440764" / "sample.png", config)
        np.testing.assert_array_equal(prepared["features"][0], expected)
        self.assertEqual(int(expected.reshape(3, 4, 4)[0, 0, 0]), 255)
        self.assertEqual(int(expected.reshape(3, 4, 4)[1, 0, -1]), 255)
        with self.assertRaisesRegex(DatasetFailure, "label_mapping must map every observed class"):
            _read_image_rows(root, {"image_preprocessing": config, "label_mapping": {"n01440764": 0}})

    def test_image_invalid_preset_and_cancel_marker_are_actionable(self) -> None:
        from PIL import Image
        from dataset_io import _read_image_rows
        root = self.root / "image-errors"
        for label in ("a", "b"):
            (root / label).mkdir(parents=True)
            Image.new("RGB", (1, 1), (1, 2, 3)).save(root / label / "x.png")
        with self.assertRaisesRegex(DatasetFailure, "preset must be mnist or imagenet"):
            _read_image_rows(root, {"image_preprocessing": {"preset": "guess", "resize": [1, 1], "color": "rgb", "layout": "nchw", "dtype": "float32"}})
        cancel = self.root / "cancel.marker"; cancel.write_text("cancel", encoding="utf-8")
        with self.assertRaisesRegex(DatasetFailure, "cancelled"):
            _read_image_rows(root, {"cancel_file": str(cancel), "image_preprocessing": {"resize": [1, 1], "color": "rgb", "layout": "nchw", "dtype": "float32"}})


if __name__ == "__main__":
    unittest.main()
