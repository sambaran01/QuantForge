"""Bounded, explicit dataset readers and manifest preparation for ONNX classifiers."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any
import zipfile

MAX_SOURCE_BYTES = 512 * 1024 * 1024
MAX_ROWS = 100_000
MAX_FEATURES = 65_536
MAX_TENSOR_BYTES = 512 * 1024 * 1024


class DatasetFailure(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_SOURCE_BYTES:
                raise DatasetFailure("RESOURCE_LIMIT", "dataset source exceeds 512 MiB")
            digest.update(chunk)
    return digest.hexdigest(), size


def _safe_file(value: str, name: str) -> Path:
    try:
        path = Path(value).resolve(strict=True)
    except (OSError, TypeError, ValueError) as error:
        raise DatasetFailure("INVALID_INPUT", f"{name} path does not exist or cannot be resolved") from error
    if not path.is_file():
        raise DatasetFailure("INVALID_INPUT", f"{name} must be a regular file")
    if path.stat().st_size > MAX_SOURCE_BYTES:
        raise DatasetFailure("RESOURCE_LIMIT", f"{name} exceeds the 512 MiB source limit")
    return path


def _format(path: Path) -> str:
    suffix = path.suffix.lower()
    formats = {".csv": "csv", ".parquet": "parquet", ".npy": "npy", ".npz": "npz"}
    if suffix not in formats:
        raise DatasetFailure("UNSUPPORTED_MODEL", f"unsupported dataset extension: {suffix or '(none)'}")
    return formats[suffix]


def inspect_dataset(source_path: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Return actual source schema and a small preview; never infers a target column."""
    path = _safe_file(source_path, "dataset")
    file_format = _format(path)
    if file_format == "csv":
        return _inspect_csv(path)
    if file_format == "parquet":
        return _inspect_parquet(path)
    if file_format == "npy":
        labels_path = _safe_file(settings.get("labels_path", ""), "labels")
        return _inspect_numpy(path, labels_path, None, None, "npy")
    feature_array = settings.get("feature_array")
    label_array = settings.get("label_array")
    if not feature_array and not label_array:
        _validate_npz_expansion(path)
        try:
            import numpy as np
            with np.load(path, allow_pickle=False) as archive:
                arrays = [{"name": name, "shape": list(archive[name].shape), "dtype": str(archive[name].dtype)} for name in sorted(archive.files)]
            return {"schema_version": 1, "format": "npz", "source_path": str(path), "row_count": None,
                    "columns": [{"name": item["name"], "dtype": item["dtype"]} for item in arrays],
                    "arrays": arrays, "preview": [], "sha256": _hash_file(path)[0]}
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise DatasetFailure("INVALID_INPUT", f"could not inspect NPZ arrays: {error}") from error
    return _inspect_numpy(path, None, feature_array, label_array, "npz")


def _inspect_csv(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            if not header or any(not name for name in header) or len(set(header)) != len(header):
                raise DatasetFailure("INVALID_INPUT", "CSV header names must be non-empty and unique")
            preview = []
            row_count = 0
            numeric = [True for _ in header]
            integral = [True for _ in header]
            seen = [False for _ in header]
            for row in reader:
                if len(row) != len(header):
                    raise DatasetFailure("INVALID_INPUT", f"CSV row {row_count + 2} has {len(row)} fields; expected {len(header)}")
                row_count += 1
                if row_count > MAX_ROWS:
                    raise DatasetFailure("RESOURCE_LIMIT", f"CSV row count exceeds {MAX_ROWS}")
                for index, value in enumerate(row):
                    if not value.strip():
                        continue
                    seen[index] = True
                    if numeric[index]:
                        try:
                            parsed = float(value)
                            integral[index] = integral[index] and parsed.is_integer()
                        except ValueError:
                            numeric[index] = False
                if len(preview) < 8:
                    preview.append(dict(zip(header, row, strict=True)))
    except (OSError, UnicodeDecodeError, csv.Error, StopIteration) as error:
        if isinstance(error, StopIteration):
            raise DatasetFailure("INVALID_INPUT", "CSV dataset has no header") from error
        raise DatasetFailure("INVALID_INPUT", f"could not read CSV dataset: {error}") from error
    return {"schema_version": 1, "format": "csv", "source_path": str(path), "row_count": row_count,
            "columns": [{"name": name, "dtype": ("unknown" if not seen[index] else "int64" if numeric[index] and integral[index] else "float64" if numeric[index] else "string")} for index, name in enumerate(header)],
            "preview": preview, "sha256": _hash_file(path)[0]}


def _inspect_parquet(path: Path) -> dict[str, Any]:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise DatasetFailure("RUNTIME_UNAVAILABLE", "Parquet support is unavailable in the bundled worker") from error
    try:
        file = pq.ParquetFile(path)
        columns = [{"name": field.name, "dtype": str(field.type)} for field in file.schema_arrow]
        preview = []
        for batch in file.iter_batches(batch_size=8):
            rows = batch.to_pylist()
            preview.extend(rows[: 8 - len(preview)])
            if len(preview) >= 8:
                break
        return {"schema_version": 1, "format": "parquet", "source_path": str(path),
                "row_count": file.metadata.num_rows, "columns": columns, "preview": preview,
                "sha256": _hash_file(path)[0]}
    except (OSError, ValueError, RuntimeError) as error:
        raise DatasetFailure("INVALID_INPUT", f"could not read Parquet dataset: {error}") from error


def _inspect_numpy(path: Path, labels_path: Path | None, feature_array: Any,
                   label_array: Any, file_format: str) -> dict[str, Any]:
    try:
        import numpy as np
        if file_format == "npy":
            features = np.load(path, mmap_mode="r", allow_pickle=False)
            labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)
            keys = [path.name]
        else:
            _validate_npz_expansion(path)
            with np.load(path, allow_pickle=False) as archive:
                keys = sorted(archive.files)
                if not isinstance(feature_array, str) or feature_array not in archive:
                    raise DatasetFailure("INVALID_INPUT", "NPZ feature_array must name an existing array")
                if not isinstance(label_array, str) or label_array not in archive:
                    raise DatasetFailure("INVALID_INPUT", "NPZ label_array must name an existing array")
                features = archive[feature_array]
                labels = archive[label_array]
        _validate_arrays(features, labels)
        return {"schema_version": 1, "format": file_format, "source_path": str(path),
                "row_count": int(features.shape[0]),
                "columns": [{"name": str(key), "dtype": "array"} for key in keys],
                "feature_array": feature_array, "label_array": label_array,
                "feature_shape": list(features.shape), "feature_dtype": str(features.dtype),
                "label_shape": list(labels.shape), "label_dtype": str(labels.dtype),
                "preview": [{"features": np.asarray(features[i]).reshape(-1)[:32].tolist(), "label": _json_scalar(labels[i])}
                            for i in range(min(8, len(features)))], "sha256": _hash_file(path)[0]}
    except DatasetFailure:
        raise
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise DatasetFailure("INVALID_INPUT", f"could not read NumPy dataset: {error}") from error


def _validate_arrays(features: Any, labels: Any) -> None:
    import numpy as np
    if features.ndim < 2 or features.ndim > 8:
        raise DatasetFailure("INVALID_INPUT", "features array rank must be in 2..=8 including the sample dimension")
    if labels.ndim != 1 or features.shape[0] != labels.shape[0]:
        raise DatasetFailure("INVALID_INPUT", "labels must be a rank-1 array with the same sample count as features")
    if features.dtype.kind not in "iuf" or labels.dtype.kind not in "iu" and labels.dtype.kind not in "US":
        raise DatasetFailure("INVALID_INPUT", "features must be numeric and labels must be integer or string values")
    if features.nbytes > MAX_TENSOR_BYTES or len(labels) > MAX_ROWS:
        raise DatasetFailure("RESOURCE_LIMIT", "NumPy dataset exceeds configured row or 512 MiB tensor-byte bounds")


def _validate_npz_expansion(path: Path) -> None:
    """Reject compressed archives whose declared expanded payload exceeds the memory bound."""
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            expanded = sum(entry.file_size for entry in entries)
            if len(entries) > 128 or expanded > MAX_TENSOR_BYTES:
                raise DatasetFailure("RESOURCE_LIMIT", "NPZ archive exceeds the 512 MiB expanded-data limit")
            if any(entry.file_size and entry.compress_size == 0 for entry in entries):
                raise DatasetFailure("INVALID_INPUT", "NPZ archive contains an invalid compressed entry")
    except DatasetFailure:
        raise
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise DatasetFailure("INVALID_INPUT", f"could not inspect NPZ archive: {error}") from error


def _json_scalar(value: Any) -> int | float | str | bool:
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (int, float, str, bool)):
        return value
    return str(value)


def _read_records(path: Path, settings: dict[str, Any]) -> tuple[list[str], Any, Any, list[str], list[int]]:
    """Load a bounded matrix, labels, deterministic feature names, and source row indices."""
    import numpy as np
    fmt = _format(path)
    if fmt == "csv":
        feature_names = settings.get("feature_columns")
        target_name = settings.get("target_column")
        if not isinstance(feature_names, list) or not feature_names or any(not isinstance(name, str) for name in feature_names):
            raise DatasetFailure("INVALID_INPUT", "CSV/Parquet requires an explicit ordered feature_columns list")
        if len(set(feature_names)) != len(feature_names) or not isinstance(target_name, str) or target_name in feature_names:
            raise DatasetFailure("INVALID_INPUT", "target_column must be explicit and separate from unique ordered features")
        if fmt == "parquet":
            columns, matrix, targets = _read_parquet(path, feature_names, target_name)
        else:
            columns, matrix, targets = _read_csv(path, feature_names, target_name)
    elif fmt == "parquet":
        feature_names = settings.get("feature_columns")
        target_name = settings.get("target_column")
        if not isinstance(feature_names, list) or not feature_names or not isinstance(target_name, str):
            raise DatasetFailure("INVALID_INPUT", "CSV/Parquet requires explicit ordered feature_columns and target_column")
        columns, matrix, targets = _read_parquet(path, feature_names, target_name)
    elif fmt == "npy":
        labels_path = _safe_file(settings.get("labels_path", ""), "labels")
        features = np.load(path, mmap_mode="r", allow_pickle=False)
        labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)
        _validate_arrays(features, labels)
        columns = [f"feature_{index}" for index in range(int(np.prod(features.shape[1:])))]
        matrix = np.asarray(features).reshape((features.shape[0], -1), order="C")
        targets = np.asarray(labels)
        feature_names = columns
    else:
        feature_array = settings.get("feature_array")
        label_array = settings.get("label_array")
        if not isinstance(feature_array, str) or not isinstance(label_array, str):
            raise DatasetFailure("INVALID_INPUT", "NPZ requires explicit feature_array and label_array names")
        _validate_npz_expansion(path)
        with np.load(path, allow_pickle=False) as archive:
            if feature_array not in archive or label_array not in archive:
                raise DatasetFailure("INVALID_INPUT", "NPZ feature or label array name does not exist")
            features, targets = archive[feature_array], archive[label_array]
        _validate_arrays(features, targets)
        columns = [f"feature_{index}" for index in range(int(np.prod(features.shape[1:])))]
        matrix = np.asarray(features).reshape((features.shape[0], -1), order="C")
        feature_names = columns
    if matrix.ndim != 2 or matrix.shape[1] < 1 or matrix.shape[1] > MAX_FEATURES:
        raise DatasetFailure("INVALID_INPUT", "classification features must form a non-empty bounded row-major matrix")
    labels = _map_labels(targets, settings.get("label_mapping"))
    if matrix.shape[0] != len(labels) or matrix.shape[0] < 2 or matrix.shape[0] > MAX_ROWS:
        raise DatasetFailure("INVALID_INPUT", "dataset must contain 2..=100000 aligned feature and label rows")
    return columns, matrix, labels, list(feature_names), list(range(matrix.shape[0]))


def _read_csv(path: Path, feature_names: list[str], target_name: str) -> tuple[list[str], Any, Any]:
    import numpy as np
    rows: list[list[float]] = []
    labels: list[str] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            header = reader.fieldnames or []
            if len(header) != len(set(header)) or any(not field for field in header):
                raise DatasetFailure("INVALID_INPUT", "CSV header names must be non-empty and unique")
            required = [*feature_names, target_name]
            missing = [name for name in required if name not in header]
            if missing:
                raise DatasetFailure("INVALID_INPUT", f"CSV is missing requested field(s): {', '.join(missing)}")
            for row_index, row in enumerate(reader):
                if row_index >= MAX_ROWS:
                    raise DatasetFailure("RESOURCE_LIMIT", f"CSV row count exceeds {MAX_ROWS}")
                try:
                    rows.append([float(row[name]) if row[name].strip() else math.nan for name in feature_names])
                except (ValueError, AttributeError) as error:
                    raise DatasetFailure("INVALID_INPUT", f"CSV feature row {row_index + 2} contains a non-numeric value") from error
                if (row_index + 1) * len(feature_names) * 8 > MAX_TENSOR_BYTES:
                    raise DatasetFailure("RESOURCE_LIMIT", "CSV feature matrix exceeds the 512 MiB memory bound")
                labels.append(row[target_name])
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise DatasetFailure("INVALID_INPUT", f"could not read CSV dataset: {error}") from error
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.nbytes > MAX_TENSOR_BYTES:
        raise DatasetFailure("RESOURCE_LIMIT", "CSV feature matrix exceeds the 512 MiB memory bound")
    if any(not value.strip() for value in labels):
        raise DatasetFailure("INVALID_INPUT", "classification target contains a missing label")
    try:
        numeric_labels = [float(value) for value in labels]
        if any(not value.is_integer() for value in numeric_labels):
            raise ValueError("class labels must be integers")
        target_values = np.asarray(numeric_labels, dtype=np.int64)
    except (ValueError, OverflowError):
        target_values = np.asarray(labels, dtype=str)
    return feature_names, matrix, target_values


def _read_parquet(path: Path, feature_names: list[str], target_name: str) -> tuple[list[str], Any, Any]:
    import numpy as np
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise DatasetFailure("RUNTIME_UNAVAILABLE", "Parquet support is unavailable in the bundled worker") from error
    try:
        file = pq.ParquetFile(path)
        available = set(file.schema_arrow.names)
        missing = [name for name in [*feature_names, target_name] if name not in available]
        if missing:
            raise DatasetFailure("INVALID_INPUT", f"Parquet is missing requested field(s): {', '.join(missing)}")
        feature_batches = []
        labels = []
        row_count = 0
        matrix_bytes = 0
        for batch in file.iter_batches(batch_size=4096, columns=[*feature_names, target_name]):
            rows = batch.select(feature_names).to_pydict()
            try:
                feature_batches.append(np.column_stack([[float(value) if value is not None else math.nan for value in rows[name]] for name in feature_names]))
            except (ValueError, TypeError) as error:
                raise DatasetFailure("INVALID_INPUT", "Parquet feature columns must be numeric") from error
            labels.extend(batch.column(batch.schema.get_field_index(target_name)).to_pylist())
            row_count += batch.num_rows
            matrix_bytes += feature_batches[-1].nbytes
            if row_count > MAX_ROWS:
                raise DatasetFailure("RESOURCE_LIMIT", f"Parquet row count exceeds {MAX_ROWS}")
            if matrix_bytes > MAX_TENSOR_BYTES:
                raise DatasetFailure("RESOURCE_LIMIT", "Parquet feature matrix exceeds the 512 MiB memory bound")
        return feature_names, np.concatenate(feature_batches, axis=0), np.asarray(labels)
    except DatasetFailure:
        raise
    except (OSError, ValueError, RuntimeError) as error:
        raise DatasetFailure("INVALID_INPUT", f"could not read Parquet dataset: {error}") from error


def _map_labels(targets: Any, mapping: Any) -> Any:
    import numpy as np
    if targets.ndim != 1:
        raise DatasetFailure("INVALID_INPUT", "classification target must be a rank-1 array or column")
    if targets.dtype.kind in "iu":
        labels = np.asarray(targets, dtype=np.int64)
        if mapping not in (None, {}):
            raise DatasetFailure("INVALID_INPUT", "label_mapping is only valid for string class labels")
    elif targets.dtype.kind in "USO":
        if not isinstance(mapping, dict) or not mapping:
            raise DatasetFailure("INVALID_INPUT", "string class labels require an explicit label_mapping")
        if any(not isinstance(key, str) or type(value) is not int or value < 0 for key, value in mapping.items()) or len(set(mapping.values())) != len(mapping):
            raise DatasetFailure("INVALID_INPUT", "label_mapping must map each class name to a unique non-negative integer")
        values = [str(value) for value in targets.tolist()]
        missing = sorted(set(values) - set(mapping))
        if missing:
            raise DatasetFailure("INVALID_INPUT", f"label_mapping has no entry for class '{missing[0]}'")
        labels = np.asarray([mapping[value] for value in values], dtype=np.int64)
    else:
        raise DatasetFailure("INVALID_INPUT", "classification labels must be integer values or explicitly mapped strings")
    if np.any(labels < 0) or np.any(labels > np.iinfo(np.uint32).max):
        raise DatasetFailure("INVALID_INPUT", "classification labels must fit unsigned 32-bit class indices")
    return labels.astype(np.uint32)


def prepare_dataset(source_path: str, output_directory: str, model_path: str,
                    model_sha256: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Prepare disjoint train/calibration and held-out manifests for the existing evaluator."""
    import numpy as np
    if settings.get("typed_contract") is not None:
        return _prepare_typed_dataset(source_path, output_directory, model_path, model_sha256, settings)
    source = _safe_file(source_path, "dataset")
    output = Path(output_directory).resolve(strict=True)
    if not output.is_dir() or any(output.iterdir()):
        raise DatasetFailure("INVALID_INPUT", "dataset output directory must exist and be empty")
    source_sha256, source_bytes = _hash_file(source)
    if settings.get("source_sha256") != source_sha256:
        raise DatasetFailure("INVALID_INPUT", "dataset source SHA-256 does not match request")
    labels_path_value = settings.get("labels_path")
    labels_path = _safe_file(labels_path_value, "labels") if labels_path_value else None
    labels_sha256 = _hash_file(labels_path)[0] if labels_path else None
    if labels_path and settings.get("labels_sha256") != labels_sha256:
        raise DatasetFailure("INVALID_INPUT", "labels source SHA-256 does not match request")

    try:
        import onnx
        import onnxruntime as ort
        from google.protobuf.message import DecodeError
        model = Path(model_path).resolve(strict=True)
        model_digest, _ = _hash_file(model)
        if model_digest != model_sha256:
            raise DatasetFailure("INVALID_INPUT", "model SHA-256 does not match request")
        onnx.checker.check_model(str(model), full_check=True)
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
            raise DatasetFailure("UNSUPPORTED_MODEL", "dataset preparation currently supports one input and one output tensor")
        model_input = session.get_inputs()[0]
        model_output = session.get_outputs()[0]
        if model_input.type != "tensor(float)" or model_output.type != "tensor(float)":
            raise DatasetFailure("UNSUPPORTED_MODEL", "classification evaluator currently requires float32 model input and output")
        input_shape = model_input.shape
        if len(input_shape) < 2 or len(input_shape) > 8 or input_shape[0] not in (1, "batch", None):
            raise DatasetFailure("UNSUPPORTED_MODEL", "model input must have one sample per inference and a leading batch dimension")
        sample_shape = []
        for dimension in input_shape[1:]:
            if not isinstance(dimension, int) or dimension <= 0:
                raise DatasetFailure("UNSUPPORTED_MODEL", "non-batch model input dimensions must be fixed positive integers")
            sample_shape.append(dimension)
        if len(model_output.shape) != 2 or model_output.shape[0] not in (1, "batch", None) or not isinstance(model_output.shape[1], int) or model_output.shape[1] < 2:
            raise DatasetFailure("UNSUPPORTED_MODEL", "classification output must be float32 scores shaped [batch, classes]")
    except DatasetFailure:
        raise
    except (ImportError, OSError, ValueError, RuntimeError, DecodeError) as error:
        raise DatasetFailure("UNSUPPORTED_MODEL", f"could not validate ONNX model inputs: {error}") from error

    _, features, labels, feature_names, row_indices = _read_records(source, settings)
    input_features = math.prod(sample_shape)
    if features.shape[1] != input_features:
        raise DatasetFailure("INVALID_INPUT", f"selected feature count {features.shape[1]} does not match model input shape {sample_shape} ({input_features} values)")
    if int(labels.max()) >= model_output.shape[1]:
        raise DatasetFailure("INVALID_INPUT", f"label index {int(labels.max())} exceeds model class count {model_output.shape[1]}")
    if not np.issubdtype(features.dtype, np.number):
        raise DatasetFailure("INVALID_INPUT", "features must be numeric")
    fraction = settings.get("validation_fraction", 0.2)
    seed = settings.get("seed", 0)
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1 or type(fraction) not in (int, float) or not 0.05 <= fraction <= 0.5:
        raise DatasetFailure("INVALID_INPUT", "seed must be uint32 and validation_fraction must be in [0.05, 0.5]")
    # Identical raw feature rows stay in one partition: the Rust leakage guard
    # treats identical tensor bytes as overlapping evidence even if row IDs differ.
    groups: dict[str, list[int]] = {}
    for index in row_indices:
        row_bytes = np.asarray(features[index], dtype="<f8").tobytes(order="C")
        group = hashlib.sha256(row_bytes).hexdigest()
        groups.setdefault(group, []).append(index)
    ordered_groups = sorted(
        groups.items(),
        key=lambda item: hashlib.sha256(f"quantforge-split-v1\0{seed}\0{item[0]}".encode()).hexdigest(),
    )
    if len(ordered_groups) < 2:
        raise DatasetFailure("INVALID_INPUT", "dataset needs at least two distinct feature rows to create disjoint partitions")
    validation_count = max(1, min(len(row_indices) - 1, round(len(row_indices) * fraction)))
    validation_indices: set[int] = set()
    for _, indices in ordered_groups[:-1]:
        if len(validation_indices) >= validation_count:
            break
        validation_indices.update(indices)
    calibration_indices = [index for index in row_indices if index not in validation_indices]
    validation_order = [index for index in row_indices if index in validation_indices]
    if len(calibration_indices) < 1 or len(validation_order) < 1:
        raise DatasetFailure("INVALID_INPUT", "deterministic split must leave at least one calibration and one evaluation row")
    missing = np.isnan(features)
    preprocessing_setting = settings.get("preprocessing", {"kind": "none"})
    if not isinstance(preprocessing_setting, dict) or preprocessing_setting.get("kind") not in {"none", "standardize", "min_max"}:
        raise DatasetFailure("INVALID_INPUT", "preprocessing.kind must be none, standardize, or min_max")
    if missing.any():
        if settings.get("missing_value_policy", "reject") != "impute" or type(settings.get("impute_value")) not in (int, float) or not math.isfinite(float(settings["impute_value"])):
            raise DatasetFailure("INVALID_INPUT", "missing feature values require an explicit finite impute_value")
        features = features.copy()
        features[missing] = float(settings["impute_value"])
        missing_policy = "impute"
    else:
        missing_policy = settings.get("missing_value_policy", "reject")
        if missing_policy not in {"reject", "impute"}:
            raise DatasetFailure("INVALID_INPUT", "missing_value_policy must be reject or impute")
    if not np.isfinite(features).all():
        raise DatasetFailure("INVALID_INPUT", "features contain infinite values")
    operation: dict[str, Any] | None = None
    train = features[calibration_indices]
    kind = preprocessing_setting["kind"]
    if kind == "standardize":
        means = train.mean(axis=0)
        scales = train.std(axis=0)
        scales[scales == 0] = 1.0
        features = (features - means) / scales
        operation = {"op": "standardize", "means": means.tolist(), "scales": scales.tolist()}
    elif kind == "min_max":
        minima = train.min(axis=0)
        maxima = train.max(axis=0)
        ranges = maxima - minima
        ranges[ranges == 0] = 1.0
        features = (features - minima) / ranges
        operation = {"op": "min_max", "minima": minima.tolist(), "ranges": ranges.tolist()}
    elif missing_policy == "impute":
        operation = {"op": "impute", "value": float(settings["impute_value"])}
    if not np.isfinite(features).all():
        raise DatasetFailure("INVALID_INPUT", "preprocessing produced a non-finite feature")
    preprocessing_metadata = {"requested": preprocessing_setting, "applied": operation, "missing_value_policy": missing_policy,
                              "split_seed": seed, "validation_fraction": float(fraction), "feature_order": feature_names}
    preprocessing_id = hashlib.sha256(json.dumps(preprocessing_metadata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    dataset_id = f"dataset-{source_sha256[:24]}"
    if labels_sha256:
        dataset_id = f"dataset-{hashlib.sha256((source_sha256 + labels_sha256).encode()).hexdigest()[:24]}"
    tensor_shape = [1, *sample_shape]
    contract_base = {"schema_version": 1, "dataset_id": dataset_id, "manifest_sha256": None,
                     "tensors": [{"name": model_input.name, "element_type": "float32", "shape": tensor_shape}],
                     "feature_order": "row_major", "preprocessing": {"id": preprocessing_id, "operations": []},
                     "missing_values": "reject", "categorical_encodings": {}, "target": {"source": "manifest_label", "label_mapping": {}}}

    samples_dir = output / "samples"
    samples_dir.mkdir()
    calibration_rows = _write_partition(samples_dir, calibration_indices, features, labels, model_input.name)
    validation_rows = _write_partition(samples_dir, validation_order, features, labels, model_input.name)
    calibration_manifest = {"schema_version": 1, "dataset_id": dataset_id, "split": "calibration", "preprocessing_id": preprocessing_id, "samples": calibration_rows}
    validation_manifest = {"schema_version": 1, "dataset_id": dataset_id, "split": "test", "preprocessing_id": preprocessing_id, "samples": validation_rows}
    calibration_contract = {"schema_version": 1, "model_sha256": model_sha256, "dataset_id": dataset_id,
                           "split": "calibration", "preprocessing": {"id": preprocessing_id, "metadata": preprocessing_metadata},
                           "tensors": [{"name": model_input.name, "shape": tensor_shape, "dtype": "float32"}],
                           "samples": [{"id": row["id"], "input_sha256": row["input_sha256"],
                                        "inputs": {model_input.name: {"path": row["input_path"], "sha256": row["input_sha256"]}}} for row in calibration_rows],
                           "input_contract": {**contract_base, "partition": "calibration"}}
    validation_contract = {**contract_base, "partition": "test"}
    _write_json(output / "calibration-manifest.json", calibration_manifest)
    _write_json(output / "validation-manifest.json", validation_manifest)
    _write_json(output / "calibration-contract.json", calibration_contract)
    _write_json(output / "input-contract.json", validation_contract)
    _write_json(output / "dataset-config.json", {"schema_version": 1, "source_path": str(source), "format": _format(source),
        "source_sha256": source_sha256, "source_bytes": source_bytes, "labels_source_sha256": labels_sha256,
        "model_sha256": model_sha256, "dataset_id": dataset_id, "preprocessing_id": preprocessing_id,
        "preprocessing": preprocessing_metadata, "sample_count": len(labels), "calibration_count": len(calibration_rows),
        "evaluation_count": len(validation_rows), "calibration_ids": [row["id"] for row in calibration_rows],
        "evaluation_ids": [row["id"] for row in validation_rows], "seed": seed, "input_name": model_input.name,
        "input_shape": tensor_shape, "class_count": model_output.shape[1]})
    return {"dataset_id": dataset_id, "format": _format(source), "sample_count": len(labels),
            "calibration_count": len(calibration_rows), "evaluation_count": len(validation_rows),
            "source_sha256": source_sha256, "labels_sha256": labels_sha256,
            "preprocessing_id": preprocessing_id, "output_files": ["calibration-manifest.json", "validation-manifest.json", "calibration-contract.json", "input-contract.json", "dataset-config.json"],
            "input_name": model_input.name, "input_shape": tensor_shape, "class_count": model_output.shape[1]}


def _prepare_typed_dataset(source_path: str, output_directory: str, model_path: str,
                           model_sha256: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Prepare schema-v2, hash-bound named tensor rows from existing numeric readers."""
    import numpy as np
    source = _safe_file(source_path, "dataset")
    output = Path(output_directory).resolve(strict=True)
    if not output.is_dir() or any(output.iterdir()):
        raise DatasetFailure("INVALID_INPUT", "dataset output directory must exist and be empty")
    source_sha256, source_bytes = _hash_file(source)
    if settings.get("source_sha256") != source_sha256:
        raise DatasetFailure("INVALID_INPUT", "dataset source SHA-256 does not match request")
    labels_path = _safe_file(settings.get("labels_path", ""), "labels") if settings.get("labels_path") else None
    labels_sha256 = _hash_file(labels_path)[0] if labels_path else None
    if labels_path and settings.get("labels_sha256") != labels_sha256:
        raise DatasetFailure("INVALID_INPUT", "labels source SHA-256 does not match request")
    try:
        import onnxruntime as ort
        model = Path(model_path).resolve(strict=True)
        if _hash_file(model)[0] != model_sha256:
            raise DatasetFailure("INVALID_INPUT", "model SHA-256 does not match request")
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    except DatasetFailure:
        raise
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        raise DatasetFailure("UNSUPPORTED_MODEL", f"could not load model with CPU ONNX Runtime: {error}") from error
    contract = settings.get("typed_contract")
    if not isinstance(contract, dict) or contract.get("schema_version") != 2:
        raise DatasetFailure("INVALID_INPUT", "typed_contract must be a version-2 tensor contract")
    model_inputs = {item.name: item for item in session.get_inputs()}
    model_outputs = {item.name: item for item in session.get_outputs()}
    tensors = contract.get("inputs")
    outputs = contract.get("outputs")
    if not isinstance(tensors, list) or not 1 <= len(tensors) <= 64 or not isinstance(outputs, list):
        raise DatasetFailure("INVALID_INPUT", "typed contract must declare model inputs and outputs")
    if {item.get("name") for item in tensors if isinstance(item, dict)} != set(model_inputs):
        raise DatasetFailure("UNSUPPORTED_MODEL", "typed contract input names must exactly match the ONNX Runtime model inputs")
    if {item.get("name") for item in outputs if isinstance(item, dict)} != set(model_outputs):
        raise DatasetFailure("UNSUPPORTED_MODEL", "typed contract output names must exactly match the ONNX Runtime model outputs")
    ort_types = {"tensor(float)": "float32", "tensor(float16)": "float16", "tensor(double)": "float64",
                 "tensor(int32)": "int32", "tensor(int64)": "int64", "tensor(uint8)": "uint8",
                 "tensor(int8)": "int8", "tensor(bool)": "bool"}
    numpy_types = {"float32": "<f4", "float16": "<f2", "float64": "<f8", "int32": "<i4",
                   "int64": "<i8", "uint8": "u1", "int8": "i1", "bool": "?"}
    _, features, labels, feature_names, row_indices = _read_records(source, settings)
    name_index = {name: index for index, name in enumerate(feature_names)}
    converted: dict[str, Any] = {}
    mapping_meta = []
    for spec in tensors:
        if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
            raise DatasetFailure("INVALID_INPUT", "each typed input requires a name and source mapping")
        name = spec["name"]
        runtime_input = model_inputs[name]
        dtype = spec.get("element_type")
        if ort_types.get(runtime_input.type) != dtype or dtype not in numpy_types:
            raise DatasetFailure("UNSUPPORTED_MODEL", f"input {name} dtype does not match the requested supported tensor dtype")
        dimensions = spec.get("shape")
        if not isinstance(dimensions, list) or not dimensions or len(dimensions) != len(runtime_input.shape) or dimensions[0] not in (1, "batch"):
            raise DatasetFailure("UNSUPPORTED_MODEL", f"input {name} must have a fixed per-sample shape and a batch dimension of 1 or symbolic batch")
        sample_shape = []
        for index, (actual, declared) in enumerate(zip(runtime_input.shape, dimensions, strict=True)):
            if index == 0:
                if isinstance(actual, int) and actual != 1:
                    raise DatasetFailure("UNSUPPORTED_MODEL", f"fixed batch size {actual} is unsupported for input {name}")
                continue
            if not isinstance(declared, int) or declared < 1 or (isinstance(actual, int) and declared != actual):
                raise DatasetFailure("INVALID_INPUT", f"input {name} dimension {index} must match its static model dimension")
            sample_shape.append(declared)
        source_fields = spec.get("source")
        if not isinstance(source_fields, str) or not source_fields:
            raise DatasetFailure("INVALID_INPUT", f"input {name} requires source with comma-separated dataset fields")
        fields = [part.strip() for part in source_fields.split(",")]
        if any(field not in name_index for field in fields):
            raise DatasetFailure("INVALID_INPUT", f"input {name} source references an unavailable dataset field")
        expected = math.prod(sample_shape)
        if len(fields) != expected:
            raise DatasetFailure("INVALID_INPUT", f"input {name} maps {len(fields)} fields but its sample shape requires {expected} elements")
        values = np.asarray(features[:, [name_index[field] for field in fields]], dtype=np.float64)
        if not np.isfinite(values).all():
            raise DatasetFailure("INVALID_INPUT", f"input {name} contains non-finite values")
        if dtype.startswith("int") or dtype == "uint8" or dtype == "bool":
            if not np.equal(values, np.trunc(values)).all():
                raise DatasetFailure("INVALID_INPUT", f"input {name} explicit conversion to {dtype} would lose fractional values")
            limits = np.iinfo(np.dtype(numpy_types[dtype])) if dtype != "bool" else None
            if dtype == "bool" and not np.isin(values, [0, 1]).all():
                raise DatasetFailure("INVALID_INPUT", f"input {name} bool conversion accepts only 0 or 1")
            if limits and (values.min() < limits.min or values.max() > limits.max):
                raise DatasetFailure("INVALID_INPUT", f"input {name} values are outside the {dtype} range")
        cast = values.astype(np.dtype(numpy_types[dtype]), copy=False)
        converted[name] = cast.reshape((len(labels), *sample_shape))
        mapping_meta.append({"name": name, "source": fields, "element_type": dtype, "shape": [1, *sample_shape], "layout": spec.get("layout", "explicit")})

    fraction = settings.get("validation_fraction", 0.2)
    seed = settings.get("seed", 0)
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1 or type(fraction) not in (int, float) or not 0.05 <= fraction <= 0.5:
        raise DatasetFailure("INVALID_INPUT", "seed must be uint32 and validation_fraction must be in [0.05, 0.5]")
    groups: dict[str, list[int]] = {}
    for row in row_indices:
        raw = b"".join(np.asarray(converted[name][row]).tobytes(order="C") for name in sorted(converted))
        groups.setdefault(hashlib.sha256(raw).hexdigest(), []).append(row)
    ordered = sorted(groups.items(), key=lambda item: hashlib.sha256(f"quantforge-split-v2\0{seed}\0{item[0]}".encode()).hexdigest())
    if len(ordered) < 2:
        raise DatasetFailure("INVALID_INPUT", "dataset needs two distinct tensor rows for disjoint calibration and evaluation splits")
    validation_count = max(1, min(len(row_indices) - 1, round(len(row_indices) * fraction)))
    validation: set[int] = set()
    for _, members in ordered[:-1]:
        if len(validation) >= validation_count:
            break
        validation.update(members)
    calibration_rows = [row for row in row_indices if row not in validation]
    validation_rows = [row for row in row_indices if row in validation]
    if not calibration_rows or not validation_rows:
        raise DatasetFailure("INVALID_INPUT", "typed split must leave calibration and validation samples")
    dataset_id = f"dataset-{hashlib.sha256((source_sha256 + (labels_sha256 or '')).encode()).hexdigest()[:24]}"
    preprocess_id = hashlib.sha256(json.dumps({"source_sha256": source_sha256, "mappings": mapping_meta, "seed": seed, "validation_fraction": float(fraction)}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    samples_dir = output / "samples"
    samples_dir.mkdir()
    manifests = {}
    calibration_contract_samples = []
    for split, row_ids in (("calibration", calibration_rows), ("test", validation_rows)):
        samples = []
        for row in row_ids:
            sample_id = f"row-{row:08d}"
            named = {}
            for name in sorted(converted):
                relative = f"samples/{sample_id}-{name}.bin"
                payload = converted[name][row].tobytes(order="C")
                (output / relative).write_bytes(payload)
                named[name] = {"path": relative, "sha256": hashlib.sha256(payload).hexdigest(),
                               "element_type": next(item["element_type"] for item in mapping_meta if item["name"] == name),
                               "shape": list(converted[name].shape[1:])}
            primary = named[sorted(named)[0]]
            sample = {"id": sample_id, "label": int(labels[row]), "input_path": primary["path"], "input_sha256": primary["sha256"], "inputs": named}
            samples.append(sample)
            if split == "calibration":
                calibration_contract_samples.append({"id": sample_id, "label": int(labels[row]), "inputs": named})
        manifests[split] = {"schema_version": 2, "dataset_id": dataset_id, "split": split,
                            "preprocessing_id": preprocess_id, "samples": samples}
    _write_json(output / "calibration-manifest.json", manifests["calibration"])
    _write_json(output / "validation-manifest.json", manifests["test"])
    _write_json(output / "input-contract.json", contract)
    _write_json(output / "calibration-contract.json", {"schema_version": 2, "model_sha256": model_sha256,
        "dataset_id": dataset_id, "split": "calibration", "preprocessing_id": preprocess_id,
        "inputs": mapping_meta, "samples": calibration_contract_samples, "quantization_eligible": False,
        "quantization_reason": "Current calibration and quantization strategies require the legacy single float32 input contract."})
    config = {"schema_version": 2, "source_path": str(source), "format": _format(source), "source_sha256": source_sha256,
        "source_bytes": source_bytes, "labels_source_sha256": labels_sha256, "model_sha256": model_sha256,
        "dataset_id": dataset_id, "preprocessing_id": preprocess_id, "sample_count": len(labels),
        "calibration_count": len(calibration_rows), "evaluation_count": len(validation_rows), "seed": seed,
        "tensor_contract": contract, "input_mappings": mapping_meta, "quantization_eligible": False}
    _write_json(output / "dataset-config.json", config)
    return {"dataset_id": dataset_id, "format": _format(source), "sample_count": len(labels),
        "calibration_count": len(calibration_rows), "evaluation_count": len(validation_rows),
        "source_sha256": source_sha256, "labels_sha256": labels_sha256, "preprocessing_id": preprocess_id,
        "input_mappings": mapping_meta, "quantization_eligible": False,
        "output_files": ["calibration-manifest.json", "validation-manifest.json", "calibration-contract.json", "input-contract.json", "dataset-config.json"]}


def _write_partition(directory: Path, indices: list[int], features: Any, labels: Any, input_name: str) -> list[dict[str, Any]]:
    rows = []
    for index in indices:
        sample_id = f"row-{index:08d}"
        relative = f"samples/{sample_id}.bin"
        path = directory / f"{sample_id}.bin"
        values = features[index].astype("<f4", copy=False)
        payload = values.tobytes(order="C")
        digest = hashlib.sha256(payload).hexdigest()
        path.write_bytes(payload)
        rows.append({"id": sample_id, "label": int(labels[index]), "input_path": relative, "input_sha256": digest})
    return rows


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
