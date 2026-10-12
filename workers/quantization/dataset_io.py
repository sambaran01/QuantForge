"""Bounded, explicit dataset readers and manifest preparation for ONNX classifiers."""

from __future__ import annotations

import csv
import hashlib
import heapq
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any
import zipfile

MAX_SOURCE_BYTES = 512 * 1024 * 1024
MAX_STREAM_FILE_BYTES = 16 * 1024 * 1024 * 1024
MAX_ROWS = 100_000
MAX_FEATURES = 65_536
MAX_TENSOR_BYTES = 512 * 1024 * 1024
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _publish_progress(stage: str, processed: int, total: int | None = None, batch_size: int | None = None,
                      started: float | None = None) -> None:
    """Coalesced sidecar telemetry consumed by the desktop poller; failures never block inference."""
    destination = os.environ.get("QUANTFORGE_PROGRESS_FILE")
    if not destination:
        return
    elapsed = max(0.0, time.monotonic() - (started if started is not None else time.monotonic()))
    data = {"stage": stage, "records_processed": processed, "total_records": total,
            "throughput_records_per_second": processed / elapsed if elapsed else 0.0,
            "elapsed_ms": int(elapsed * 1000), "active_batch_size": batch_size,
            "status": "running", "memory_bytes": None}
    temporary = Path(destination + f".{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        os.replace(temporary, destination)
    except OSError:
        temporary.unlink(missing_ok=True)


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


def _hash_stream_file(path: Path) -> tuple[str, int]:
    """Hash a streaming source or payload incrementally under a 16 GiB file cap."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_STREAM_FILE_BYTES:
                raise DatasetFailure("RESOURCE_LIMIT", "stream source or tensor payload exceeds 16 GiB")
            digest.update(chunk)
    return digest.hexdigest(), size


def _safe_file(value: str, name: str, max_bytes: int = MAX_SOURCE_BYTES) -> Path:
    try:
        path = Path(value).resolve(strict=True)
    except (OSError, TypeError, ValueError) as error:
        raise DatasetFailure("INVALID_INPUT", f"{name} path does not exist or cannot be resolved") from error
    if not path.is_file():
        raise DatasetFailure("INVALID_INPUT", f"{name} must be a regular file")
    if path.stat().st_size > max_bytes:
        raise DatasetFailure("RESOURCE_LIMIT", f"{name} exceeds the {max_bytes // (1024 * 1024)} MiB source limit")
    return path


def _format(path: Path) -> str:
    suffix = path.suffix.lower()
    formats = {".csv": "csv", ".parquet": "parquet", ".npy": "npy", ".npz": "npz"}
    if suffix not in formats:
        raise DatasetFailure("UNSUPPORTED_MODEL", f"unsupported dataset extension: {suffix or '(none)'}")
    return formats[suffix]


def inspect_dataset(source_path: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Return actual source schema and a small preview; never infers a target column."""
    source_candidate = Path(source_path).resolve(strict=True)
    if source_candidate.is_dir():
        return _inspect_image_folder(source_candidate, settings)
    path = _safe_file(source_path, "dataset", MAX_STREAM_FILE_BYTES)
    file_format = _format(path)
    if file_format == "csv" and settings.get("image_manifest"):
        return _inspect_image_manifest(path, settings)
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
        try:
            arrays = _inspect_npz_headers(path)
            source_hash, source_bytes = _hash_stream_file(path)
            return {"schema_version": 1, "format": "npz", "source_path": str(path), "row_count": None,
                    "columns": [{"name": item["name"], "dtype": item["dtype"]} for item in arrays],
                    "arrays": arrays, "preview": [], "source_bytes": source_bytes, "sha256": source_hash}
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise DatasetFailure("INVALID_INPUT", f"could not inspect NPZ arrays: {error}") from error
    if file_format == "npz":
        return _inspect_npz_selected(path, feature_array, label_array, settings)
    return _inspect_numpy(path, None, feature_array, label_array, "npz")


def _image_files(root: Path) -> list[Path]:
    files = []
    for path in _iter_image_files(root):
        files.append(path)
        if len(files) > MAX_ROWS:
            raise DatasetFailure("RESOURCE_LIMIT", f"materialized image preparation is capped at {MAX_ROWS} files; enable streaming mode")
    return files


def _image_source_digest(root: Path, files: list[Path]) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little")); digest.update(relative)
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                total += len(chunk)
                digest.update(chunk)
    return digest.hexdigest(), total


def _image_sort_key(relative: str) -> tuple[str, str]:
    return relative.casefold(), relative


def _iter_image_files(root: Path, *, cancel_file: str | None = None,
                      temporary_disk_budget_bytes: int = 4 * 1024 * 1024 * 1024):
    """Globally sort safe image paths using bounded external-sort runs."""
    try:
        resolved_root = root.resolve(strict=True)
    except OSError as error:
        raise DatasetFailure("INVALID_INPUT", f"cannot resolve image dataset directory '{root}': {error}") from error
    if not resolved_root.is_dir():
        raise DatasetFailure("INVALID_INPUT", "image dataset root is not a directory")
    chunk_limit = 8192
    merge_fan_in = 32
    chunk: list[tuple[str, str]] = []
    checked = 0
    with tempfile.TemporaryDirectory(prefix="quantforge-image-sort-") as temporary:
        temp_root = Path(temporary)
        runs: list[Path] = []
        temporary_bytes = 0

        def cancelled() -> None:
            if cancel_file and Path(cancel_file).is_file():
                raise DatasetFailure("CANCELLED", "streaming image preparation was cancelled")

        def write_run(items: list[tuple[str, str]], run_path: Path) -> None:
            nonlocal temporary_bytes
            items.sort()
            with run_path.open("w", encoding="utf-8", newline="\n") as target:
                for folded, relative in items:
                    cancelled()
                    line = json.dumps([folded, relative], ensure_ascii=False, separators=(",", ":")) + "\n"
                    encoded_size = len(line.encode("utf-8"))
                    if temporary_bytes + encoded_size > temporary_disk_budget_bytes:
                        raise DatasetFailure("RESOURCE_LIMIT", "image path sorting exceeds the configured temporary disk budget")
                    target.write(line)
                    temporary_bytes += encoded_size

        def discovered_images(directory: Path, depth: int = 0):
            nonlocal checked
            if depth > 256:
                raise DatasetFailure("RESOURCE_LIMIT", "image dataset directory nesting exceeds 256 levels")
            cancelled()
            try:
                iterator = os.scandir(directory)
            except OSError as error:
                raise DatasetFailure("INVALID_INPUT", f"cannot enumerate image directory '{directory}': {error}") from error
            with iterator:
                for entry in iterator:
                    checked += 1
                    if checked % 128 == 0:
                        cancelled()
                    path = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        yield from discovered_images(path, depth + 1)
                    elif path.suffix.lower() in IMAGE_EXTENSIONS:
                        resolved = path.resolve(strict=True)
                        # Resolve both sides before containment checks. On Windows,
                        # temp and junction paths can differ in case or spelling
                        # from the canonical path returned for a child.
                        if not resolved.is_relative_to(resolved_root) or not resolved.is_file():
                            raise DatasetFailure("INVALID_INPUT", "image dataset contains an unsafe or non-file path")
                        # Keep the path rooted in the caller's spelling so callers
                        # can derive stable relative names on case-insensitive filesystems.
                        yield path

        for image_path in discovered_images(root):
            relative = image_path.relative_to(root).as_posix()
            chunk.append(_image_sort_key(relative))
            if len(chunk) >= chunk_limit:
                run_path = temp_root / f"run-{len(runs):08d}.jsonl"
                write_run(chunk, run_path)
                runs.append(run_path)
                chunk = []

        if not runs:
            for _folded, relative in sorted(chunk):
                yield root / Path(relative)
            return
        if chunk:
            run_path = temp_root / f"run-{len(runs):08d}.jsonl"
            write_run(chunk, run_path)
            runs.append(run_path)

        generation = 0
        while len(runs) > merge_fan_in:
            merged_runs = []
            for group_index in range(0, len(runs), merge_fan_in):
                cancelled()
                group = runs[group_index:group_index + merge_fan_in]
                output = temp_root / f"merge-{generation:04d}-{len(merged_runs):08d}.jsonl"
                streams = [path.open("r", encoding="utf-8") for path in group]
                iterators = []
                for stream in streams:
                    def rows(handle=stream):
                        for line in handle:
                            folded, relative = json.loads(line)
                            yield folded, relative
                    iterators.append(rows())
                try:
                    with output.open("w", encoding="utf-8", newline="\n") as target:
                        for folded, relative in heapq.merge(*iterators):
                            cancelled()
                            line = json.dumps([folded, relative], ensure_ascii=False, separators=(",", ":")) + "\n"
                            encoded_size = len(line.encode("utf-8"))
                            if temporary_bytes + encoded_size > temporary_disk_budget_bytes:
                                raise DatasetFailure("RESOURCE_LIMIT", "image path sorting exceeds the configured temporary disk budget")
                            target.write(line)
                            temporary_bytes += encoded_size
                finally:
                    for stream in streams:
                        stream.close()
                for path in group:
                    size = path.stat().st_size
                    path.unlink()
                    temporary_bytes -= size
                merged_runs.append(output)
            runs = merged_runs
            generation += 1

        streams = [path.open("r", encoding="utf-8") for path in runs]
        iterators = []
        for stream in streams:
            def rows(handle=stream):
                for line in handle:
                    folded, relative = json.loads(line)
                    yield folded, relative
            iterators.append(rows())
        try:
            for _folded, relative in heapq.merge(*iterators):
                cancelled()
                yield root / Path(relative)
        finally:
            for stream in streams:
                stream.close()


def _stream_image_manifest_records(manifest: Path, root: Path, settings: dict[str, Any]):
    path_column = settings.get("image_path_column", "image_path")
    label_column = settings.get("image_label_column", "label")
    try:
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or path_column not in reader.fieldnames or label_column not in reader.fieldnames:
                raise DatasetFailure("INVALID_INPUT", "image manifest is missing configured path or label columns")
            for index, row in enumerate(reader):
                raw_value = row.get(path_column)
                label = row.get(label_column)
                if not raw_value or not label:
                    raise DatasetFailure("INVALID_INPUT", f"image manifest row {index + 2} has an empty path or label")
                raw = Path(raw_value)
                resolved = raw.resolve(strict=True) if raw.is_absolute() else (root / raw).resolve(strict=True)
                if not resolved.is_relative_to(root) or resolved.suffix.lower() not in IMAGE_EXTENSIONS or not resolved.is_file():
                    raise DatasetFailure("INVALID_INPUT", f"image manifest row {index + 2} has an invalid or out-of-root path")
                yield resolved, label
    except DatasetFailure:
        raise
    except (OSError, UnicodeError, csv.Error) as error:
        raise DatasetFailure("INVALID_INPUT", f"cannot read streaming image manifest: {error}") from error


def _stream_image_fingerprint(root: Path, records, manifest: Path | None = None, cancel_file: str | None = None) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    if manifest is not None:
        manifest_hash, manifest_size = _hash_stream_file(manifest)
        digest.update(manifest_hash.encode("ascii"))
        total += manifest_size
    for index, (path, _label) in enumerate(records):
        if index % 128 == 0 and cancel_file and Path(cancel_file).is_file():
            raise DatasetFailure("CANCELLED", "streaming image preparation was cancelled")
        if manifest is not None:
            image_hash, size = _hash_file(path)
            digest.update(image_hash.encode("ascii"))
            total += size
        else:
            relative = path.relative_to(root).as_posix().encode("utf-8")
            digest.update(len(relative).to_bytes(8, "little"))
            digest.update(relative)
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_STREAM_FILE_BYTES:
                        raise DatasetFailure("RESOURCE_LIMIT", "streaming image dataset exceeds the 16 GiB source bound")
                    digest.update(chunk)
        if total > MAX_STREAM_FILE_BYTES:
            raise DatasetFailure("RESOURCE_LIMIT", "streaming image dataset exceeds the 16 GiB source bound")
    return digest.hexdigest(), total


def _inspect_image_folder(root: Path, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    settings = settings or {}
    classes = sorted((path for path in root.iterdir() if path.is_dir()), key=lambda path: (path.name.casefold(), path.name))
    if len(classes) < 2:
        raise DatasetFailure("INVALID_INPUT", "image folder must contain at least two class directories")
    if len(classes) > 65_536:
        raise DatasetFailure("RESOURCE_LIMIT", "image dataset has more than 65,536 class directories")
    counts = {path.name: 0 for path in classes}
    preview = []
    record_count = 0
    digest = hashlib.sha256()
    total = 0
    for path in _iter_image_files(root, cancel_file=settings.get("cancel_file"),
                                  temporary_disk_budget_bytes=settings.get("image_sort_disk_budget_bytes", 4 * 1024 * 1024 * 1024)):
        relative = path.relative_to(root)
        if relative.parts[0] in counts:
            counts[relative.parts[0]] += 1
        record_count += 1
        if len(preview) < 8:
            preview.append(str(relative))
        relative_bytes = relative.as_posix().encode("utf-8")
        digest.update(len(relative_bytes).to_bytes(8, "little")); digest.update(relative_bytes)
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_STREAM_FILE_BYTES:
                    raise DatasetFailure("RESOURCE_LIMIT", "image dataset exceeds the 16 GiB source bound")
                digest.update(chunk)
    if not record_count or any(count == 0 for count in counts.values()):
        raise DatasetFailure("INVALID_INPUT", "every image class directory must contain at least one JPEG or PNG")
    return {"schema_version": 1, "format": "image_folder", "source_path": str(root), "row_count": record_count,
            "classes": list(counts), "class_counts": counts, "sha256": digest.hexdigest(), "source_bytes": total,
            "preview": [{"path": path, "label": Path(path).parts[0]} for path in preview]}


def _inspect_image_manifest(manifest: Path, settings: dict[str, Any]) -> dict[str, Any]:
    root = Path(settings.get("image_root", manifest.parent)).resolve(strict=True)
    path_column, label_column = settings.get("image_path_column", "image_path"), settings.get("image_label_column", "label")
    try:
        with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or path_column not in reader.fieldnames or label_column not in reader.fieldnames:
                raise DatasetFailure("INVALID_INPUT", "image manifest must include configured image path and label columns")
            labels = {}
            preview = []
            row_count = 0
            for index, row in enumerate(reader):
                raw = Path(row[path_column])
                image = (root / raw).resolve(strict=True) if not raw.is_absolute() else raw.resolve(strict=True)
                if not image.is_relative_to(root) or image.suffix.lower() not in IMAGE_EXTENSIONS or not image.is_file():
                    raise DatasetFailure("INVALID_INPUT", f"image manifest row {index + 2} has an invalid or out-of-root JPEG/PNG path")
                label = row[label_column]
                if not label:
                    raise DatasetFailure("INVALID_INPUT", f"image manifest row {index + 2} has an empty label")
                labels[label] = labels.get(label, 0) + 1
                row_count += 1
                if len(preview) < 8:
                    preview.append((image, label))
                if len(labels) > 65_536:
                    raise DatasetFailure("RESOURCE_LIMIT", "image dataset has more than 65,536 distinct class labels")
    except (OSError, UnicodeError, csv.Error) as error:
        raise DatasetFailure("INVALID_INPUT", f"could not read image manifest: {error}") from error
    if row_count < 2 or len(labels) < 2:
        raise DatasetFailure("INVALID_INPUT", "image manifest requires at least two samples and two classes")
    root = Path(settings.get("image_root", manifest.parent)).resolve(strict=True)
    fingerprint, total = _stream_image_fingerprint(root, _stream_image_manifest_records(manifest, root, settings), manifest)
    return {"schema_version": 1, "format": "image_manifest", "source_path": str(manifest), "image_root": str(root),
            "row_count": row_count, "classes": sorted(labels, key=lambda label: (label.casefold(), label)), "class_counts": labels,
            "sha256": fingerprint, "source_bytes": total,
            "preview": [{"path": str(image.relative_to(root)), "label": label} for image, label in preview]}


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
                if row_count > 10_000_000:
                    raise DatasetFailure("RESOURCE_LIMIT", "CSV inspection exceeds the 10-million-row streaming bound")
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
            "preview": preview, "sha256": _hash_stream_file(path)[0]}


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
                "sha256": _hash_stream_file(path)[0]}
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
        if features.ndim < 2 or features.ndim > 8:
            raise DatasetFailure("INVALID_INPUT", "features array rank must be in 2..=8 including the sample dimension")
        if labels.ndim != 1 or features.shape[0] != labels.shape[0]:
            raise DatasetFailure("INVALID_INPUT", "labels must be a rank-1 array with the same sample count as features")
        if features.dtype.kind not in "iuf" or labels.dtype.kind not in "iu" and labels.dtype.kind not in "US":
            raise DatasetFailure("INVALID_INPUT", "features must be numeric and labels must be integer or string values")
        return {"schema_version": 1, "format": file_format, "source_path": str(path),
                "row_count": int(features.shape[0]),
                "columns": [{"name": str(key), "dtype": "array"} for key in keys],
                "feature_array": feature_array, "label_array": label_array,
                "feature_shape": list(features.shape), "feature_dtype": str(features.dtype),
                "label_shape": list(labels.shape), "label_dtype": str(labels.dtype),
                "preview": [{"features": np.asarray(features[i]).reshape(-1)[:32].tolist(), "label": _json_scalar(labels[i])}
                            for i in range(min(8, len(features)))], "sha256": _hash_stream_file(path)[0]}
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


def _validate_npz_expansion(path: Path, settings: dict[str, Any] | None = None) -> None:
    """Validate ZIP metadata against explicit disk staging bounds, not a RAM tensor limit."""
    settings = settings or {}
    total_limit = settings.get("npz_expanded_limit_bytes", 16 * 1024 * 1024 * 1024)
    entry_limit = settings.get("npz_entry_limit_bytes", 8 * 1024 * 1024 * 1024)
    if not isinstance(total_limit, int) or not isinstance(entry_limit, int) or not (1 <= entry_limit <= total_limit <= 16 * 1024 * 1024 * 1024):
        raise DatasetFailure("INVALID_INPUT", "NPZ expanded-data limits must be positive integers, with each at most 16 GiB")
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            expanded = sum(entry.file_size for entry in entries)
            if len(entries) > 128 or expanded > total_limit:
                raise DatasetFailure("RESOURCE_LIMIT", f"NPZ archive exceeds configured expanded-data limit ({total_limit} bytes)")
            for entry in entries:
                normalized = Path(entry.filename.replace("\\", "/"))
                if normalized.is_absolute() or ".." in normalized.parts or entry.is_dir():
                    raise DatasetFailure("INVALID_INPUT", "NPZ archive contains a directory or unsafe entry path")
                if entry.file_size > entry_limit:
                    raise DatasetFailure("RESOURCE_LIMIT", f"NPZ entry {entry.filename!r} exceeds configured per-entry limit ({entry_limit} bytes)")
            if any(entry.file_size and entry.compress_size == 0 for entry in entries):
                raise DatasetFailure("INVALID_INPUT", "NPZ archive contains an invalid compressed entry")
    except DatasetFailure:
        raise
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise DatasetFailure("INVALID_INPUT", f"could not inspect NPZ archive: {error}") from error


def _inspect_npz_headers(path: Path) -> list[dict[str, Any]]:
    """Read NPY headers from zip members without materializing array payloads."""
    import numpy as np
    _validate_npz_expansion(path)
    arrays = []
    with zipfile.ZipFile(path) as archive:
        for entry in sorted(archive.infolist(), key=lambda item: item.filename):
            if not entry.filename.endswith(".npy"):
                raise DatasetFailure("INVALID_INPUT", f"NPZ entry {entry.filename!r} is not an NPY array")
            with archive.open(entry) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version in {(2, 0), (3, 0)}:
                    shape, _fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise DatasetFailure("INVALID_INPUT", f"unsupported NPY header version {version}")
            arrays.append({"name": entry.filename[:-4], "shape": list(shape), "dtype": str(dtype)})
    return arrays


def _inspect_npz_selected(path: Path, feature_array: Any, label_array: Any,
                          settings: dict[str, Any]) -> dict[str, Any]:
    """Stage only configured NPZ members to disk and inspect them through read-only maps."""
    import numpy as np
    if not isinstance(feature_array, str) or not isinstance(label_array, str):
        raise DatasetFailure("INVALID_INPUT", "NPZ feature_array and label_array must name existing arrays")
    if feature_array == label_array:
        raise DatasetFailure("INVALID_INPUT", "NPZ feature and label arrays must differ")
    _validate_npz_expansion(path, settings)
    disk_budget = settings.get("npz_disk_budget_bytes", 16 * 1024 * 1024 * 1024)
    if type(disk_budget) is not int or not 1 <= disk_budget <= 16 * 1024 * 1024 * 1024:
        raise DatasetFailure("INVALID_INPUT", "npz_disk_budget_bytes must be between 1 byte and 16 GiB")
    with tempfile.TemporaryDirectory(prefix="quantforge-npz-inspect-") as temporary:
        stage = Path(temporary)
        with zipfile.ZipFile(path) as archive:
            entries = {entry.filename: entry for entry in archive.infolist()}
            names = [f"{feature_array}.npy", f"{label_array}.npy"]
            if any(name not in entries or Path(name).name != name for name in names):
                raise DatasetFailure("INVALID_INPUT", "NPZ feature_array or label_array does not name a safe existing array")
            expanded = sum(entries[name].file_size for name in names)
            if expanded > disk_budget or shutil.disk_usage(stage).free < expanded:
                raise DatasetFailure("RESOURCE_LIMIT", "selected NPZ arrays exceed the available/configured disk staging budget")
            for name in names:
                entry = entries[name]
                with archive.open(entry) as compressed, (stage / name).open("wb") as output:
                    remaining = entry.file_size
                    while remaining:
                        if settings.get("cancel_file") and Path(settings["cancel_file"]).is_file():
                            raise DatasetFailure("CANCELLED", "NPZ inspection was cancelled during bounded staging")
                        block = compressed.read(min(1024 * 1024, remaining))
                        if not block:
                            raise DatasetFailure("INVALID_INPUT", "NPZ member ended before declared size")
                        output.write(block)
                        remaining -= len(block)
                    if compressed.read(1):
                        raise DatasetFailure("INVALID_INPUT", "NPZ member exceeded declared size")
        try:
            features = np.load(stage / names[0], mmap_mode="r", allow_pickle=False)
            labels = np.load(stage / names[1], mmap_mode="r", allow_pickle=False)
            _validate_stream_inspection_arrays(features, labels)
            arrays = _inspect_npz_headers(path)
            source_hash, source_bytes = _hash_stream_file(path)
            result = {"schema_version": 1, "format": "npz", "source_path": str(path),
                "row_count": int(features.shape[0]), "columns": [{"name": item["name"], "dtype": "array"} for item in arrays],
                "arrays": arrays, "feature_array": feature_array, "label_array": label_array,
                "feature_shape": list(features.shape), "feature_dtype": str(features.dtype),
                "label_shape": list(labels.shape), "label_dtype": str(labels.dtype),
                "preview": [{"features": np.asarray(features[i]).reshape(-1)[:32].tolist(), "label": _json_scalar(labels[i])}
                            for i in range(min(8, len(features)))], "source_bytes": source_bytes, "sha256": source_hash}
            del features, labels
            return result
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise DatasetFailure("INVALID_INPUT", f"could not inspect selected NPZ arrays: {error}") from error


def _validate_stream_inspection_arrays(features: Any, labels: Any) -> None:
    if features.ndim < 2 or features.ndim > 8 or labels.ndim != 1 or features.shape[0] != labels.shape[0]:
        raise DatasetFailure("INVALID_INPUT", "NPZ features must be rank 2..8 and labels rank 1 with aligned rows")
    if features.dtype.kind not in "iuf" or labels.dtype.kind not in "iuUS":
        raise DatasetFailure("INVALID_INPUT", "NPZ features must be numeric and labels integer or string values")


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
    """Prepare schema-v2, hash-bound named tensor rows from numeric or image readers."""
    import numpy as np
    source = Path(source_path).resolve(strict=True)
    if settings.get("streaming") is True:
        return _prepare_streaming_csv(source, output_directory, model_path, model_sha256, settings)
    image_mode = source.is_dir() or bool(settings.get("image_manifest"))
    if not image_mode and not source.is_file():
        raise DatasetFailure("INVALID_INPUT", "dataset source must be a regular file or an image folder")
    output = Path(output_directory).resolve(strict=True)
    if not output.is_dir() or any(output.iterdir()):
        raise DatasetFailure("INVALID_INPUT", "dataset output directory must exist and be empty")
    if image_mode:
        image_rows = _read_image_rows(source, settings)
        source_sha256, _manifest_bytes = (image_rows["sha256"], image_rows["source_bytes"]) if source.is_dir() else _hash_file(source)
        source_bytes = image_rows["source_bytes"]
        image_rows["dataset_fingerprint"] = image_rows["sha256"]
    else:
        source_sha256, source_bytes = _hash_file(source)
    if settings.get("source_sha256") != source_sha256 and not (source.is_dir() and settings.get("source_sha256") == "image-folder"):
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
    if image_mode:
        features, labels, feature_names = image_rows["features"], image_rows["labels"], ["image"]
        row_indices = list(range(len(labels)))
    else:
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
        if image_mode:
            if fields != ["image"] or len(tensors) != 1:
                raise DatasetFailure("INVALID_INPUT", "image datasets require one image tensor input mapped from source 'image'")
        elif any(field not in name_index for field in fields):
            raise DatasetFailure("INVALID_INPUT", f"input {name} source references an unavailable dataset field")
        expected = math.prod(sample_shape)
        if image_mode and features.shape[1] != expected:
            raise DatasetFailure("INVALID_INPUT", f"preprocessed image contains {features.shape[1]} values but input {name} shape requires {expected}")
        if not image_mode and len(fields) != expected:
            raise DatasetFailure("INVALID_INPUT", f"input {name} maps {len(fields)} fields but its sample shape requires {expected} elements")
        values = np.asarray(features if image_mode else features[:, [name_index[field] for field in fields]], dtype=np.float64)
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
    provenance_hash = image_rows.get("dataset_fingerprint", source_sha256) if image_mode else source_sha256
    dataset_id = f"dataset-{hashlib.sha256((provenance_hash + (labels_sha256 or '')).encode()).hexdigest()[:24]}"
    preprocess_id = hashlib.sha256(json.dumps({"source_sha256": provenance_hash, "mappings": mapping_meta,
        "image_preprocessing": image_rows.get("preprocessing") if image_mode else None,
        "seed": seed, "validation_fraction": float(fraction)}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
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
    image_static_eligible = image_mode and len(mapping_meta) == 1 and mapping_meta[0]["element_type"] == "float32"
    if image_static_eligible:
        image_name = mapping_meta[0]["name"]
        image_shape = [1, *converted[image_name].shape[1:]]
        calibration_samples = [{"id": sample["id"], "input_sha256": sample["inputs"][image_name]["sha256"],
            "inputs": {image_name: {"path": sample["inputs"][image_name]["path"], "sha256": sample["inputs"][image_name]["sha256"]}}}
            for sample in calibration_contract_samples]
        calibration_contract = {"schema_version": 1, "model_sha256": model_sha256, "dataset_id": dataset_id,
            "split": "calibration", "preprocessing": {"id": preprocess_id, "metadata": {"kind": "image", "settings": image_rows["preprocessing"]}},
            "tensors": [{"name": image_name, "shape": image_shape, "dtype": "float32"},],
            "samples": calibration_samples, "quantization_kind": "image_static_int8_v1", "quantization_eligible": True}
        quantization_reason = None
    else:
        calibration_contract = {"schema_version": 2, "model_sha256": model_sha256,
            "dataset_id": dataset_id, "split": "calibration", "preprocessing_id": preprocess_id,
            "inputs": mapping_meta, "samples": calibration_contract_samples, "quantization_eligible": False,
            "quantization_reason": "Image static INT8 currently requires one preprocessed float32 image input; other typed contracts remain inference-only."}
        quantization_reason = calibration_contract["quantization_reason"]
    _write_json(output / "calibration-contract.json", calibration_contract)
    config = {"schema_version": 2, "source_path": str(source), "format": "image_folder" if source.is_dir() else "image_manifest" if image_mode else _format(source), "source_sha256": source_sha256,
        "source_bytes": source_bytes, "labels_source_sha256": labels_sha256, "model_sha256": model_sha256,
        "dataset_id": dataset_id, "preprocessing_id": preprocess_id, "sample_count": len(labels),
        "calibration_count": len(calibration_rows), "evaluation_count": len(validation_rows), "seed": seed,
        "tensor_contract": contract, "input_mappings": mapping_meta, "image_preprocessing": image_rows.get("preprocessing") if image_mode else None,
        "dataset_fingerprint": image_rows.get("dataset_fingerprint") if image_mode else None,
        "quantization_eligible": image_static_eligible,
        "quantization_reason": quantization_reason}
    _write_json(output / "dataset-config.json", config)
    return {"dataset_id": dataset_id, "format": "image_folder" if source.is_dir() else "image_manifest" if image_mode else _format(source), "sample_count": len(labels),
        "calibration_count": len(calibration_rows), "evaluation_count": len(validation_rows),
        "source_sha256": source_sha256, "labels_sha256": labels_sha256, "preprocessing_id": preprocess_id,
        "input_mappings": mapping_meta, "image_preprocessing": image_rows.get("preprocessing") if image_mode else None,
        "dataset_fingerprint": image_rows.get("dataset_fingerprint") if image_mode else None,
        "quantization_eligible": image_static_eligible, "quantization_reason": quantization_reason,
        "output_files": ["calibration-manifest.json", "validation-manifest.json", "calibration-contract.json", "input-contract.json", "dataset-config.json"]}


def _prepare_streaming_csv(source: Path, output_directory: str, model_path: str,
                           model_sha256: str, settings: dict[str, Any]) -> dict[str, Any]:
    import tempfile
    if source.is_dir() or settings.get("image_manifest") is True:
        return _prepare_streaming_impl(source, output_directory, model_path, model_sha256, settings)
    if _format(source) != "npz":
        return _prepare_streaming_impl(source, output_directory, model_path, model_sha256, settings)
    stage = tempfile.TemporaryDirectory(prefix="quantforge-npz-stream-")
    staged_settings = {**settings, "_stream_staging_directory": stage.name}
    try:
        return _prepare_streaming_impl(source, output_directory, model_path, model_sha256, staged_settings)
    finally:
        stage.cleanup()


def _prepare_streaming_impl(source: Path, output_directory: str, model_path: str,
                            model_sha256: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Stage a single float32 CSV feature tensor and labels as compact hash-bound stream files."""
    import numpy as np
    image_mode = source.is_dir() or settings.get("image_manifest") is True
    dataset_format = "image_folder" if source.is_dir() else ("image_manifest" if image_mode else _format(source))
    if (not source.is_dir() and not source.is_file()) or dataset_format not in {"csv", "parquet", "npy", "npz", "image_folder", "image_manifest"}:
        raise DatasetFailure("UNSUPPORTED_MODEL", "bounded typed streaming supports numeric CSV, Parquet, NPY, NPZ and JPEG/PNG image sources")
    output = Path(output_directory).resolve(strict=True)
    if not output.is_dir() or any(output.iterdir()):
        raise DatasetFailure("INVALID_INPUT", "stream output directory must exist and be empty")
    contract = settings.get("typed_contract")
    if not isinstance(contract, dict) or contract.get("schema_version") != 2:
        raise DatasetFailure("INVALID_INPUT", "streaming preparation requires a typed tensor contract")
    inputs = contract.get("inputs")
    outputs = contract.get("outputs")
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 64 or not isinstance(outputs, list):
        raise DatasetFailure("INVALID_INPUT", "streaming requires between one and 64 typed model inputs")
    dtype_map = {"float32": "<f4", "float16": "<f2", "float64": "<f8", "int32": "<i4", "int64": "<i8", "uint8": "u1", "int8": "i1", "bool": "?"}
    mappings = []
    image_config = settings.get("image_preprocessing") if image_mode else None
    image_root = None
    image_record_iter = None
    image_classes = None
    image_digest = None
    image_source_bytes = None
    if image_mode:
        if not isinstance(image_config, dict):
            raise DatasetFailure("INVALID_INPUT", "streaming images require explicit image_preprocessing settings")
        try:
            from PIL import Image, ImageOps
        except ImportError as error:
            raise DatasetFailure("UNSUPPORTED_MODEL", "streaming image datasets require bundled Pillow") from error
        if source.is_dir():
            image_root = source
            image_classes = sorted((item.name for item in source.iterdir() if item.is_dir()), key=lambda name: (name.casefold(), name))
            sort_budget = settings.get("image_sort_disk_budget_bytes", 4 * 1024 * 1024 * 1024)
            if type(sort_budget) is not int or not 1024 * 1024 <= sort_budget <= 16 * 1024 * 1024 * 1024:
                raise DatasetFailure("INVALID_INPUT", "image_sort_disk_budget_bytes must be between 1 MiB and 16 GiB")
            image_record_iter = lambda: ((path, path.relative_to(source).parts[0]) for path in _iter_image_files(
                source, cancel_file=settings.get("cancel_file"), temporary_disk_budget_bytes=sort_budget))
            image_digest, image_source_bytes = _stream_image_fingerprint(source, image_record_iter(), cancel_file=settings.get("cancel_file"))
        else:
            image_root = Path(settings.get("image_root", source.parent)).resolve(strict=True)
            image_record_iter = lambda: _stream_image_manifest_records(source, image_root, settings)
            image_digest, image_source_bytes = _stream_image_fingerprint(image_root, image_record_iter(), source, settings.get("cancel_file"))
            image_classes = []
    for spec in inputs:
        fields = [name.strip() for name in spec.get("source", "").split(",")] if isinstance(spec.get("source"), str) else []
        shape = spec.get("shape")
        if image_mode and spec.get("source") == "image":
            fields = []
        valid_batch = isinstance(shape, list) and shape and (shape[0] in ("batch", None) or (type(shape[0]) is int and shape[0] > 0))
        if (not fields and not (image_mode and spec.get("source") == "image")) or spec.get("element_type") not in dtype_map or not isinstance(shape, list) or len(shape) < 2 or not valid_batch or any(type(dim) is not int or dim < 1 for dim in shape[1:]):
            raise DatasetFailure("INVALID_INPUT", f"stream mapping for {spec.get('name', '<unnamed>')} needs source columns, a supported dtype and static per-sample dimensions")
        elements = math.prod(shape[1:])
        if fields and len(fields) != elements:
            raise DatasetFailure("INVALID_INPUT", f"stream mapping for {spec.get('name')} has {len(fields)} source fields but requires {elements} elements")
        if image_mode and spec.get("source") == "image":
            color = image_config.get("color")
            layout = image_config.get("layout")
            image_dtype = image_config.get("dtype", "float32")
            resize = image_config.get("resize")
            shortest = image_config.get("resize_shortest_side")
            if color not in {"rgb", "grayscale"} or layout not in {"nchw", "nhwc"} or image_dtype != spec["element_type"] or (not isinstance(resize, list) and type(shortest) is not int):
                raise DatasetFailure("INVALID_INPUT", f"image preprocessing does not match input {spec.get('name')} color, layout, dtype or resize")
            channels = 1 if color == "grayscale" else 3
            output_size = image_config.get("center_crop") or resize
            if not isinstance(output_size, list) or len(output_size) != 2:
                raise DatasetFailure("INVALID_INPUT", "resize_shortest_side requires center_crop to define the model input dimensions")
            height, width = output_size
            expected = [channels, height, width] if layout == "nchw" else [height, width, channels]
            if shape[1:] != expected:
                raise DatasetFailure("INVALID_INPUT", f"image preprocessing produces {expected}, but model input {spec.get('name')} requires {shape[1:]}")
            if image_dtype not in {"float32", "uint8"}:
                raise DatasetFailure("UNSUPPORTED_MODEL", "stream image preprocessing supports float32 and uint8 inputs")
        mappings.append((spec, fields, dtype_map[spec["element_type"]], elements))
    if len({item[0].get("name") for item in mappings}) != len(mappings):
        raise DatasetFailure("INVALID_INPUT", "stream input names must be unique")
    feature_names = [field for _spec, fields, _dtype, _elements in mappings for field in fields]
    array_features = array_labels = None
    if dataset_format in {"npy", "npz"}:
        try:
            if dataset_format == "npy":
                array_features = np.load(source, mmap_mode="r", allow_pickle=False)
                labels_path = _safe_file(settings.get("labels_path", ""), "labels")
                if settings.get("labels_sha256") != _hash_file(labels_path)[0]:
                    raise DatasetFailure("INVALID_INPUT", "labels source SHA-256 does not match request")
                array_labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)
            else:
                _validate_npz_expansion(source, settings)
                feature_key, label_key = settings.get("feature_array"), settings.get("label_array")
                if not isinstance(feature_key, str) or not isinstance(label_key, str) or not feature_key or not label_key:
                    raise DatasetFailure("INVALID_INPUT", "streaming NPZ requires explicit feature_array and label_array names")
                stage_root = Path(settings.get("_stream_staging_directory", "")).resolve(strict=True)
                disk_budget = settings.get("npz_disk_budget_bytes", 16 * 1024 * 1024 * 1024)
                if not isinstance(disk_budget, int) or disk_budget < 1 or disk_budget > 16 * 1024 * 1024 * 1024:
                    raise DatasetFailure("INVALID_INPUT", "npz_disk_budget_bytes must be between 1 byte and 16 GiB")
                with zipfile.ZipFile(source) as archive:
                    entries = {entry.filename: entry for entry in archive.infolist()}
                    selected = [f"{feature_key}.npy", f"{label_key}.npy"]
                    if any(name not in entries or Path(name).name != name for name in selected):
                        raise DatasetFailure("INVALID_INPUT", "NPZ stream arrays are missing or have unsafe archive names")
                    if feature_key == label_key:
                        raise DatasetFailure("INVALID_INPUT", "NPZ feature and label arrays must differ")
                    selected_bytes = sum(entries[name].file_size for name in selected)
                    if selected_bytes > disk_budget:
                        raise DatasetFailure("RESOURCE_LIMIT", "selected NPZ arrays exceed the configured disk staging budget")
                    if shutil.disk_usage(stage_root).free < selected_bytes:
                        raise DatasetFailure("RESOURCE_LIMIT", "insufficient free disk space to stage selected NPZ arrays")
                    for name in selected:
                        entry = entries[name]
                        target_path = stage_root / name
                        with archive.open(entry) as compressed, target_path.open("wb") as staged:
                            remaining = entry.file_size
                            while remaining:
                                if settings.get("cancel_file") and Path(settings["cancel_file"]).is_file():
                                    raise DatasetFailure("CANCELLED", "NPZ staging was cancelled")
                                chunk = compressed.read(min(1024 * 1024, remaining))
                                if not chunk:
                                    raise DatasetFailure("INVALID_INPUT", "NPZ array ended before its declared size")
                                staged.write(chunk)
                                remaining -= len(chunk)
                            if compressed.read(1):
                                raise DatasetFailure("INVALID_INPUT", "NPZ array exceeded its declared expanded size")
                    array_features = np.load(stage_root / selected[0], mmap_mode="r", allow_pickle=False)
                    array_labels = np.load(stage_root / selected[1], mmap_mode="r", allow_pickle=False)
            if array_features.dtype.kind not in "iuf" or array_labels.dtype.kind not in "iuUS" or array_features.ndim < 2 or array_features.ndim > 8 or not array_features.flags.c_contiguous or array_labels.ndim != 1 or len(array_features) != len(array_labels):
                raise DatasetFailure("INVALID_INPUT", "stream arrays require aligned C-order numeric features and one-dimensional labels")
            if array_features.shape[0] > 10_000_000:
                raise DatasetFailure("RESOURCE_LIMIT", "stream array exceeds the 10-million-row safety bound")
            expected_fields = [f"feature_{index}" for index in range(math.prod(array_features.shape[1:]))]
            if any(field not in expected_fields for field in feature_names):
                raise DatasetFailure("INVALID_INPUT", "array tensor mappings must use the existing feature_0..feature_N field names")
        except DatasetFailure:
            raise
        except (OSError, ValueError, TypeError, zipfile.BadZipFile, KeyError) as error:
            raise DatasetFailure("INVALID_INPUT", f"cannot stage streaming array dataset: {error}") from error
    def iter_source_rows():
        if image_mode:
            for image_path, image_label in image_record_iter():
                yield {target: image_label, "__image_path": image_path}
        elif dataset_format in {"npy", "npz"}:
            feature_matrix = array_features.reshape((len(array_features), -1))
            for row_index in range(len(feature_matrix)):
                row = {f"feature_{index}": feature_matrix[row_index, index].item() for index in range(feature_matrix.shape[1])}
                row[ target ] = str(array_labels[row_index].item())
                yield row
        elif dataset_format == "csv":
            with source.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames or target not in reader.fieldnames or any(field not in reader.fieldnames for field in feature_names):
                    raise DatasetFailure("INVALID_INPUT", "stream CSV is missing mapped feature or target columns")
                yield from reader
        else:
            try:
                import pyarrow.parquet as pq
                parquet = pq.ParquetFile(source)
                names = parquet.schema_arrow.names
                if target not in names or any(field not in names for field in feature_names):
                    raise DatasetFailure("INVALID_INPUT", "stream Parquet is missing mapped feature or target columns")
                try:
                    for batch in parquet.iter_batches(batch_size=min(4096, settings.get("batch_size", 256)), columns=list(dict.fromkeys([*feature_names, target]))):
                        columns = {name: batch.column(index) for index, name in enumerate(batch.schema.names)}
                        for row_index in range(batch.num_rows):
                            yield {name: columns[name][row_index].as_py() for name in columns}
                finally:
                    parquet.close()
            except DatasetFailure:
                raise
            except (ImportError, OSError, ValueError, RuntimeError) as error:
                raise DatasetFailure("INVALID_INPUT", f"cannot stream Parquet row groups: {error}") from error
    target = settings.get("image_label_column", "label") if image_mode else settings.get("target_column")
    if not isinstance(target, str):
        raise DatasetFailure("INVALID_INPUT", "stream mapping requires target_column")
    fraction, seed = settings.get("validation_fraction", 0.2), settings.get("seed", 0)
    batch_size = settings.get("batch_size", 256)
    memory_budget = settings.get("memory_budget_bytes", 64 * 1024 * 1024)
    bytes_per_row = sum(elements * np.dtype(dtype).itemsize for _spec, _fields, dtype, elements in mappings) + 4
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1 or type(fraction) not in (float, int) or not 0.05 <= fraction <= 0.5:
        raise DatasetFailure("INVALID_INPUT", "stream split seed must be uint32 and held-out fraction must be in 0.05..=0.5")
    if type(batch_size) is not int or not 1 <= batch_size <= 1024:
        raise DatasetFailure("INVALID_INPUT", "stream batch_size must be in 1..=1024")
    if type(memory_budget) is not int or not bytes_per_row <= memory_budget <= 64 * 1024 * 1024:
        raise DatasetFailure("RESOURCE_LIMIT", f"stream memory budget must fit one {bytes_per_row}-byte sample and be at most 64 MiB")
    if bytes_per_row * batch_size > memory_budget:
        raise DatasetFailure("RESOURCE_LIMIT", f"configured batch requires {bytes_per_row * batch_size} bytes, exceeding the {memory_budget}-byte stream memory budget")
    for spec, _fields, _dtype, _elements in mappings:
        if type(spec["shape"][0]) is int and spec["shape"][0] != batch_size:
            raise DatasetFailure("INVALID_INPUT", f"batch_size must equal fixed model batch for input {spec['name']}")
    cancel_file = settings.get("cancel_file")
    def check_cancel() -> None:
        if cancel_file is not None:
            if not isinstance(cancel_file, str) or not cancel_file:
                raise DatasetFailure("INVALID_INPUT", "cancel_file must be a non-empty path")
            if Path(cancel_file).is_file():
                raise DatasetFailure("CANCELLED", "streaming dataset preparation was cancelled")
    try:
        import onnxruntime as ort
        model = Path(model_path).resolve(strict=True)
        if _hash_file(model)[0] != model_sha256:
            raise DatasetFailure("INVALID_INPUT", "model SHA-256 does not match request")
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        if len(session.get_inputs()) != len(mappings):
            raise DatasetFailure("UNSUPPORTED_MODEL", "stream input count differs from the ONNX model")
        ort_type = {"float32": "tensor(float)", "float16": "tensor(float16)", "float64": "tensor(double)", "int32": "tensor(int32)", "int64": "tensor(int64)", "uint8": "tensor(uint8)", "int8": "tensor(int8)", "bool": "tensor(bool)"}
        for actual, (spec, _fields, _dtype, _elements) in zip(session.get_inputs(), mappings, strict=True):
            shape = spec["shape"]
            if actual.name != spec.get("name") or actual.type != ort_type[spec["element_type"]] or len(actual.shape) != len(shape) or (type(shape[0]) is int and actual.shape[0] != shape[0]) or any(isinstance(got, int) and got != expected for got, expected in zip(actual.shape[1:], shape[1:], strict=True)):
                raise DatasetFailure("UNSUPPORTED_MODEL", f"stream mapping for {spec.get('name')} does not match ONNX input name, dtype, or shape")
    except DatasetFailure:
        raise
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        raise DatasetFailure("UNSUPPORTED_MODEL", f"cannot initialize the streaming ONNX model: {error}") from error
    source_hash, source_bytes = (image_digest, image_source_bytes) if image_mode else _hash_stream_file(source)
    requested_hash = settings.get("source_sha256")
    source_file_hash = _hash_stream_file(source)[0] if image_mode and source.is_file() else source_hash
    if requested_hash != source_hash and requested_hash != source_file_hash and not (source.is_dir() and requested_hash == "image-folder"):
        raise DatasetFailure("INVALID_INPUT", "dataset source SHA-256 does not match request")
    labels_seen: set[str] = set()
    row_count = 0
    validation_count = 0
    preparation_started = time.monotonic()
    try:
            for row in iter_source_rows():
                if row_count % 1024 == 0: check_cancel()
                if any(row.get(field) in (None, "") for field in feature_names) or row.get(target) in (None, ""):
                    raise DatasetFailure("INVALID_INPUT", f"stream CSV row {row_count + 2} has missing values")
                label_text = str(row[target])
                if len(label_text.encode("utf-8")) > 4096:
                    raise DatasetFailure("RESOURCE_LIMIT", "stream class label exceeds 4096 UTF-8 bytes")
                labels_seen.add(label_text); row_count += 1
                if len(labels_seen) > 65_536:
                    raise DatasetFailure("RESOURCE_LIMIT", "stream dataset has more than 65,536 distinct class labels")
                digest = hashlib.sha256(f"quantforge-stream-split-v1\0{seed}\0{row_count - 1}".encode()).digest()
                validation_count += int(int.from_bytes(digest[:8], "little") / 2**64 < float(fraction))
                if row_count > 10_000_000:
                    raise DatasetFailure("RESOURCE_LIMIT", "stream CSV exceeds the configured 10-million-row safety bound")
                if row_count % 8192 == 0:
                    _publish_progress("dataset_scan", row_count, None, batch_size, preparation_started)
    except (OSError, UnicodeError, csv.Error) as error:
        raise DatasetFailure("INVALID_INPUT", f"cannot scan streaming {dataset_format}: {error}") from error
    if row_count < 2 or len(labels_seen) < 2:
        raise DatasetFailure("INVALID_INPUT", "stream CSV requires at least two rows and two classes")
    adapter = contract.get("output_adapter", {})
    configured_labels = adapter.get("labels") if isinstance(adapter, dict) else None
    explicit_label_map = settings.get("label_mapping")
    if explicit_label_map is not None:
        if (not isinstance(explicit_label_map, dict) or set(explicit_label_map) != labels_seen
                or any(type(value) is not int or value < 0 or value > 65535 for value in explicit_label_map.values())
                or len(set(explicit_label_map.values())) != len(explicit_label_map)):
            raise DatasetFailure("INVALID_INPUT", "label_mapping must map every observed class to a unique index in 0..=65535")
        label_map = explicit_label_map
    elif isinstance(configured_labels, list) and all(isinstance(label, str) for label in configured_labels):
        classes = configured_labels if set(configured_labels) == labels_seen and len(configured_labels) == len(labels_seen) else sorted(labels_seen, key=lambda label: (label.casefold(), label))
    else:
        classes = sorted(labels_seen, key=lambda label: (label.casefold(), label))
    try:
        numeric_labels = {int(label) for label in labels_seen}
        if numeric_labels == set(range(len(labels_seen))):
            classes = [str(index) for index in range(len(labels_seen))]
    except ValueError:
        pass
    if explicit_label_map is None:
        label_map = {label: index for index, label in enumerate(classes)}
    if validation_count == 0 or validation_count == row_count:
        raise DatasetFailure("INVALID_INPUT", "deterministic streaming split did not produce both calibration and evaluation partitions")
    dataset_id = f"dataset-{hashlib.sha256((source_hash + str(seed)).encode()).hexdigest()[:24]}"
    preprocessing_id = hashlib.sha256(json.dumps({"source": source_hash, "inputs": inputs, "target": target, "seed": seed, "fraction": float(fraction), "image_preprocessing": image_config, "label_mapping": label_map}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    paths = {"calibration": [output / f"calibration-input-{index}.bin" for index in range(len(mappings))],
             "test": [output / f"validation-input-{index}.bin" for index in range(len(mappings))]}
    label_paths = {"calibration": output / "calibration-labels-u32.bin", "test": output / "validation-labels-u32.bin"}
    counts = {"calibration": 0, "test": 0}
    writers = {split: [path.open("wb") for path in paths[split]] for split in paths}
    label_writers = {split: label_paths[split].open("wb") for split in label_paths}
    feature_batch: dict[str, list[list[list[Any]]]] = {"calibration": [], "test": []}
    label_batch: dict[str, list[int]] = {"calibration": [], "test": []}
    def flush(split: str) -> None:
        if feature_batch[split]:
            rows = feature_batch[split]
            for input_index, (_spec, _fields, dtype, _elements) in enumerate(mappings):
                np.asarray([row[input_index] for row in rows], dtype=dtype).tofile(writers[split][input_index])
            counts[split] += len(rows); rows.clear()
            _publish_progress("dataset_prepare", counts["calibration"] + counts["test"], row_count, batch_size, preparation_started)
        if label_batch[split]:
            np.asarray(label_batch[split], dtype="<u4").tofile(label_writers[split]); label_batch[split].clear()
    try:
            for index, row in enumerate(iter_source_rows()):
                if index % 1024 == 0: check_cancel()
                digest = hashlib.sha256(f"quantforge-stream-split-v1\0{seed}\0{index}".encode()).digest()
                split = "test" if int.from_bytes(digest[:8], "little") / 2**64 < float(fraction) else "calibration"
                try:
                    values = []
                    for input_spec, fields, dtype, elements in mappings:
                        if image_mode and input_spec.get("source") == "image":
                            array = _preprocess_stream_image(row["__image_path"], image_config)
                            if array.size != elements:
                                raise DatasetFailure("INVALID_INPUT", f"preprocessed image element count does not match input {input_spec['name']}")
                            values.append(array.tolist())
                            continue
                        if input_spec["element_type"] == "bool":
                            raw = []
                            for field in fields:
                                value = str(row[field]).strip().casefold()
                                if value not in {"0", "1", "false", "true"}:
                                    raise ValueError("boolean values must be 0/1 or false/true")
                                raw.append(value in {"1", "true"})
                        else:
                            raw = [float(row[field]) if input_spec["element_type"].startswith("float") else int(row[field]) for field in fields]
                        converted = np.asarray(raw, dtype=dtype)
                        if len(raw) != elements or (input_spec["element_type"].startswith("float") and not np.isfinite(converted).all()):
                            raise DatasetFailure("INVALID_INPUT", f"stream CSV row {index + 2} input {input_spec['name']} has invalid values")
                        if input_spec["element_type"].startswith("int") or input_spec["element_type"] == "uint8":
                            limits = np.iinfo(converted.dtype)
                            if any(value < limits.min or value > limits.max for value in raw):
                                raise DatasetFailure("INVALID_INPUT", f"stream CSV row {index + 2} input {input_spec['name']} exceeds dtype range")
                        if input_spec["element_type"].startswith("float") and not np.isfinite(converted).all():
                            raise DatasetFailure("INVALID_INPUT", f"stream CSV row {index + 2} input {input_spec['name']} overflows dtype range")
                        values.append(converted.reshape(input_spec["shape"][1:]).tolist())
                except (TypeError, ValueError, OverflowError) as error:
                    raise DatasetFailure("INVALID_INPUT", f"stream CSV row {index + 2} contains a missing or invalid tensor value") from error
                feature_batch[split].append(values)
                label_batch[split].append(label_map[str(row[target])])
                if sum(len(items) for items in feature_batch.values()) >= batch_size:
                    flush("calibration"); flush("test")
            flush("calibration"); flush("test")
            if image_mode:
                verified_digest, _verified_bytes = _stream_image_fingerprint(image_root, image_record_iter(), source if source.is_file() else None, cancel_file)
                if verified_digest != image_digest:
                    raise DatasetFailure("INVALID_INPUT", "image dataset changed while streaming preparation was running")
    except Exception:
        for group in paths.values():
            for path in group:
                path.unlink(missing_ok=True)
        for path in label_paths.values():
            path.unlink(missing_ok=True)
        raise
    finally:
        for group in writers.values():
            for writer in group: writer.close()
        for writer in label_writers.values(): writer.close()
    float32_calibration = all(input_spec["element_type"] == "float32" for input_spec in inputs)
    requested_calibration_limit = settings.get("calibration_sample_limit", 64)
    calibration_seed = settings.get("calibration_seed", seed)
    calibration_strategy = settings.get("calibration_sampling_strategy", "reservoir_uniform")
    if type(requested_calibration_limit) is not int or not 1 <= requested_calibration_limit <= 10_000:
        raise DatasetFailure("INVALID_INPUT", "calibration_sample_limit must be in 1..=10,000")
    if type(calibration_seed) is not int or not 0 <= calibration_seed <= 2**32 - 1:
        raise DatasetFailure("INVALID_INPUT", "calibration_seed must be an unsigned 32-bit integer")
    if calibration_strategy != "reservoir_uniform":
        raise DatasetFailure("INVALID_INPUT", "calibration_sampling_strategy currently supports only reservoir_uniform")
    calibration_reason = None
    calibration_samples: list[dict[str, Any]] = []
    calibration_provenance = {"strategy": calibration_strategy, "seed": calibration_seed,
                              "requested_limit": requested_calibration_limit, "selected_count": 0,
                              "population_count": counts["calibration"]}
    if not float32_calibration:
        calibration_reason = "Static INT8 calibration currently requires every model input to be float32; this streamed tensor contract remains inference-only."
    else:
        sample_bytes = sum(elements * np.dtype(dtype).itemsize for _spec, _fields, dtype, elements in mappings)
        bounded_limit = min(requested_calibration_limit, counts["calibration"], memory_budget // sample_bytes)
        if bounded_limit < 1:
            calibration_reason = "No float32 calibration sample fits within the configured memory budget."
        else:
            import random
            rng = random.Random(calibration_seed)
            reservoir: list[int] = []
            try:
                for population_index in range(counts["calibration"]):
                    if population_index % 1024 == 0:
                        check_cancel()
                    if population_index < bounded_limit:
                        reservoir.append(population_index)
                    else:
                        selected_index = rng.randrange(population_index + 1)
                        if selected_index < bounded_limit:
                            reservoir[selected_index] = population_index
            except Exception:
                for group in paths.values():
                    for path in group:
                        path.unlink(missing_ok=True)
                for path in label_paths.values():
                    path.unlink(missing_ok=True)
                raise
            selected_rows = sorted(reservoir)
            calibration_dir = output / "calibration-samples"
            calibration_dir.mkdir()
            source_files = [path.open("rb") for path in paths["calibration"]]
            sample_byte_widths = [elements * np.dtype(dtype).itemsize for _spec, _fields, dtype, elements in mappings]
            try:
                for selected_position, population_index in enumerate(selected_rows):
                    if selected_position % 32 == 0:
                        check_cancel()
                    sample_inputs: dict[str, dict[str, str]] = {}
                    for input_index, ((input_spec, _fields, _dtype, _elements), source_file, width) in enumerate(zip(mappings, source_files, sample_byte_widths, strict=True)):
                        source_file.seek(population_index * width)
                        payload = source_file.read(width)
                        if len(payload) != width:
                            raise DatasetFailure("INVALID_INPUT", "calibration tensor stream ended before a sampled row")
                        relative = Path("calibration-samples") / f"{selected_position:05d}-input-{input_index}.bin"
                        target_path = output / relative
                        target_path.write_bytes(payload)
                        sample_inputs[input_spec["name"]] = {"path": relative.as_posix(), "sha256": hashlib.sha256(payload).hexdigest()}
                    sorted_inputs = sorted(sample_inputs)
                    sample_digest = sample_inputs[sorted_inputs[0]]["sha256"] if len(sorted_inputs) == 1 else hashlib.sha256(("quantforge-multi-input-v1\0" + "\0".join(f"{name}:{sample_inputs[name]['sha256']}" for name in sorted_inputs)).encode("utf-8")).hexdigest()
                    calibration_samples.append({"id": f"reservoir-{selected_position:05d}-row-{population_index}", "input_sha256": sample_digest, "inputs": sample_inputs})
            except Exception:
                shutil.rmtree(calibration_dir, ignore_errors=True)
                for group in paths.values():
                    for path in group:
                        path.unlink(missing_ok=True)
                for path in label_paths.values():
                    path.unlink(missing_ok=True)
                raise
            finally:
                for source_file in source_files:
                    source_file.close()
            calibration_provenance["selected_count"] = len(calibration_samples)
    def stream_item(split: str) -> dict[str, Any]:
        stream = {"sample_count": counts[split], "batch_size": batch_size,
            "labels_path": label_paths[split].name,
            "labels_sha256": _hash_stream_file(label_paths[split])[0],
            "inputs": [{"name": input_spec["name"], "path": paths[split][index].name, "sha256": _hash_stream_file(paths[split][index])[0], "element_type": input_spec["element_type"], "sample_shape": input_spec["shape"][1:]} for index, (input_spec, _fields, _dtype, _elements) in enumerate(mappings)]}
        return {"schema_version": 3, "dataset_id": dataset_id, "split": split,
            "preprocessing_id": preprocessing_id, "samples": [], "stream": stream}
    _write_json(output / "calibration-manifest.json", stream_item("calibration"))
    _write_json(output / "validation-manifest.json", stream_item("test"))
    _write_json(output / "input-contract.json", contract)
    calibration_contract = {"schema_version": 1, "model_sha256": model_sha256,
        "dataset_id": dataset_id, "split": "calibration",
        "preprocessing": {"id": preprocessing_id, "metadata": {"format": dataset_format, "input_mappings": inputs,
            "image_preprocessing": image_config, "sampling": calibration_provenance}},
        "tensors": [{"name": input_spec["name"], "shape": [1, *input_spec["shape"][1:]], "dtype": "float32"}
                    for input_spec, _fields, _dtype, _elements in mappings] if float32_calibration else [],
        "samples": calibration_samples,
        "quantization_eligible": bool(float32_calibration and calibration_samples),
        "quantization_reason": calibration_reason,
        "quantization_kind": "bounded_stream_reservoir_v1" if float32_calibration and calibration_samples else None}
    if not float32_calibration:
        calibration_contract = {"schema_version": 2, "model_sha256": model_sha256, "dataset_id": dataset_id,
            "split": "calibration", "quantization_eligible": False, "quantization_reason": calibration_reason,
            "preprocessing_id": preprocessing_id, "inputs": inputs, "samples": []}
    _write_json(output / "calibration-contract.json", calibration_contract)
    _write_json(output / "dataset-config.json", {"schema_version": 3, "source_path": str(source), "format": dataset_format,
        "source_sha256": source_hash, "source_bytes": source_bytes, "dataset_id": dataset_id,
        "sample_count": row_count, "calibration_count": counts["calibration"], "evaluation_count": counts["test"],
        "seed": seed, "batch_size": batch_size, "memory_budget_bytes": memory_budget,
        "input_mappings": inputs, "label_mapping": label_map, "image_preprocessing": image_config, "streaming": True,
        "calibration_sampling": calibration_provenance, "quantization_eligible": bool(float32_calibration and calibration_samples),
        "quantization_reason": calibration_reason})
    return {"dataset_id": dataset_id, "format": dataset_format, "sample_count": row_count,
        "calibration_count": counts["calibration"], "evaluation_count": counts["test"],
        "source_sha256": source_hash, "streaming": True, "batch_size": batch_size,
        "quantization_eligible": bool(float32_calibration and calibration_samples), "quantization_reason": calibration_reason,
        "memory_budget_bytes": memory_budget,
        "calibration_sampling": calibration_provenance,
        "output_files": ["calibration-manifest.json", "validation-manifest.json", "calibration-contract.json", "input-contract.json", "dataset-config.json", *[path.name for group in paths.values() for path in group], "calibration-labels-u32.bin", "validation-labels-u32.bin", *([path.relative_to(output).as_posix() for path in (output / "calibration-samples").glob("*.bin")] if calibration_samples else [])]}


def _preprocess_stream_image(path: Path, config: dict[str, Any]) -> Any:
    import numpy as np
    try:
        from PIL import Image, ImageOps
    except ImportError as error:
        raise DatasetFailure("UNSUPPORTED_MODEL", "streaming image datasets require bundled Pillow") from error
    preset = config.get("preset")
    defaults = {"mnist": {"color": "grayscale", "mean": [0.0], "std": [1.0]},
                "imagenet": {"color": "rgb", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}
    if preset is not None and preset not in defaults:
        raise DatasetFailure("INVALID_INPUT", "image preprocessing preset must be mnist or imagenet")
    merged = {**defaults.get(preset, {}), **config}
    color, layout, dtype = merged.get("color"), merged.get("layout"), merged.get("dtype", "float32")
    size, crop = merged.get("resize"), merged.get("center_crop")
    shortest = merged.get("resize_shortest_side")
    if color not in {"rgb", "grayscale"} or layout not in {"nchw", "nhwc"} or dtype not in {"float32", "uint8"}:
        raise DatasetFailure("INVALID_INPUT", "image color/layout/dtype must be rgb or grayscale, nchw or nhwc, and float32 or uint8")
    if (size is None) == (shortest is None) or (size is not None and (not isinstance(size, list) or len(size) != 2 or any(type(value) is not int or value < 1 or value > 4096 for value in size))) or (shortest is not None and (type(shortest) is not int or shortest < 1 or shortest > 4096)):
        raise DatasetFailure("INVALID_INPUT", "image resize requires exactly one of resize [height,width] or resize_shortest_side in 1..=4096")
    if crop is not None and (not isinstance(crop, list) or len(crop) != 2 or any(type(value) is not int or value < 1 or value > (min(size) if size is not None else shortest) for value in crop)):
        raise DatasetFailure("INVALID_INPUT", "image center_crop must fit within the resized image")
    resampling = {"nearest": Image.Resampling.NEAREST, "bilinear": Image.Resampling.BILINEAR,
                  "bicubic": Image.Resampling.BICUBIC, "lanczos": Image.Resampling.LANCZOS}.get(merged.get("interpolation", "bilinear"))
    if resampling is None:
        raise DatasetFailure("INVALID_INPUT", "image interpolation must be nearest, bilinear, bicubic, or lanczos")
    channels = 1 if color == "grayscale" else 3
    try:
        mean = np.asarray(merged.get("mean", [0.0] * channels), dtype=np.float32)
        std = np.asarray(merged.get("std", [1.0] * channels), dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise DatasetFailure("INVALID_INPUT", "image mean/std values must be numeric") from error
    if mean.shape != (channels,) or std.shape != (channels,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise DatasetFailure("INVALID_INPUT", "image mean/std arrays must match channel count and std must be positive")
    if dtype == "uint8" and (np.any(mean != 0) or np.any(std != 1) or merged.get("scale", "none") != "none"):
        raise DatasetFailure("INVALID_INPUT", "uint8 image input requires no scaling or normalization")
    if dtype == "float32" and merged.get("scale", "zero_one") not in {"none", "zero_one"}:
        raise DatasetFailure("INVALID_INPUT", "float32 image scale must be none or zero_one")
    try:
        with Image.open(path) as opened:
            if opened.width < 1 or opened.height < 1 or opened.width * opened.height > 40_000_000:
                raise DatasetFailure("RESOURCE_LIMIT", f"image '{path.name}' exceeds the 40-megapixel decode limit")
            image = ImageOps.exif_transpose(opened).convert("RGB" if color == "rgb" else "L")
            if shortest is not None:
                scale = shortest / min(image.width, image.height)
                image = image.resize((int(image.width * scale), int(image.height * scale)), resampling)
            else:
                image = image.resize((size[1], size[0]), resampling)
            if crop:
                left, top = (image.width - crop[1]) // 2, (image.height - crop[0]) // 2
                image = image.crop((left, top, left + crop[1], top + crop[0]))
            array = np.asarray(image)
    except DatasetFailure:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise DatasetFailure("INVALID_INPUT", f"cannot decode image '{path.name}': {error}") from error
    if channels == 1:
        array = array[:, :, None]
    if dtype == "uint8":
        result = array
    else:
        result = array.astype(np.float32)
        if merged.get("scale", "zero_one") == "zero_one":
            result /= np.float32(255.0)
        result = (result - mean.reshape(1, 1, channels)) / std.reshape(1, 1, channels)
    if layout == "nchw":
        result = np.transpose(result, (2, 0, 1))
    return np.ascontiguousarray(result).reshape(-1)


def _read_image_rows(source: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Decode and preprocess a small image dataset deterministically; reject any corrupt sample."""
    import numpy as np
    try:
        from PIL import Image, ImageOps
    except ImportError as error:
        raise DatasetFailure("UNSUPPORTED_MODEL", "image datasets require the bundled Pillow decoder") from error
    if source.is_dir():
        root = source
        classes = sorted((path.name for path in root.iterdir() if path.is_dir()), key=lambda name: (name.casefold(), name))
        if len(classes) < 2:
            raise DatasetFailure("INVALID_INPUT", "image folder must contain at least two class directories")
        records = [(path, path.relative_to(root).parts[0]) for path in _image_files(root)]
        digest, source_bytes = _image_source_digest(root, [path for path, _ in records])
    else:
        preview = _inspect_image_manifest(source, settings)
        root = Path(preview["image_root"])
        records = []
        with source.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if len(records) >= MAX_ROWS:
                    raise DatasetFailure("RESOURCE_LIMIT", f"materialized image preparation is capped at {MAX_ROWS} files; enable streaming mode")
                raw = Path(row[settings.get("image_path_column", "image_path")])
                image = raw.resolve(strict=True) if raw.is_absolute() else (root / raw).resolve(strict=True)
                records.append((image, row[settings.get("image_label_column", "label")]))
        classes = preview["classes"]
        digest, source_bytes = preview["sha256"], preview["source_bytes"]
    config = settings.get("image_preprocessing")
    if not isinstance(config, dict):
        raise DatasetFailure("INVALID_INPUT", "image_preprocessing must explicitly configure resize, color, layout, and dtype")
    preset = config.get("preset")
    defaults = {"mnist": {"color": "grayscale", "mean": [0.0], "std": [1.0]},
                "imagenet": {"color": "rgb", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}
    if preset is not None and preset not in defaults:
        raise DatasetFailure("INVALID_INPUT", "image preprocessing preset must be mnist or imagenet")
    merged = {**defaults.get(preset, {}), **config}
    color = merged.get("color")
    layout = merged.get("layout")
    dtype = merged.get("dtype", "float32")
    size = merged.get("resize")
    shortest = merged.get("resize_shortest_side")
    if color not in {"rgb", "grayscale"} or layout not in {"nchw", "nhwc"} or dtype not in {"float32", "uint8"}:
        raise DatasetFailure("INVALID_INPUT", "image color must be rgb/grayscale, layout nchw/nhwc, and dtype float32/uint8")
    if (size is None) == (shortest is None) or (size is not None and (not isinstance(size, list) or len(size) != 2 or any(type(value) is not int or value < 1 or value > 4096 for value in size))) or (shortest is not None and (type(shortest) is not int or shortest < 1 or shortest > 4096)):
        raise DatasetFailure("INVALID_INPUT", "image preprocessing requires exactly one of resize [height,width] or resize_shortest_side in 1..=4096")
    crop = merged.get("center_crop")
    if crop is not None and (not isinstance(crop, list) or len(crop) != 2 or any(type(v) is not int or v < 1 or v > (min(size) if size is not None else shortest) for v in crop)):
        raise DatasetFailure("INVALID_INPUT", "center_crop must be a valid [height,width] within resized image")
    interpolation = merged.get("interpolation", "bilinear")
    resampling = {"nearest": Image.Resampling.NEAREST, "bilinear": Image.Resampling.BILINEAR,
                  "bicubic": Image.Resampling.BICUBIC, "lanczos": Image.Resampling.LANCZOS}.get(interpolation)
    if resampling is None:
        raise DatasetFailure("INVALID_INPUT", "image interpolation must be nearest, bilinear, bicubic, or lanczos")
    channels = 1 if color == "grayscale" else 3
    mean_values, std_values = merged.get("mean", [0.0] * channels), merged.get("std", [1.0] * channels)
    if not isinstance(mean_values, list) or not isinstance(std_values, list):
        raise DatasetFailure("INVALID_INPUT", "image mean and std must be channel-value arrays")
    try:
        mean = np.asarray(mean_values, dtype=np.float32)
        std = np.asarray(std_values, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise DatasetFailure("INVALID_INPUT", "image mean and std must contain numeric values") from error
    if mean.shape != (channels,) or std.shape != (channels,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise DatasetFailure("INVALID_INPUT", f"image mean/std must each contain {channels} finite values and std must be positive")
    if dtype == "uint8" and (np.any(mean != 0) or np.any(std != 1) or merged.get("scale", "none") != "none"):
        raise DatasetFailure("INVALID_INPUT", "uint8 image output supports only scale='none', mean=0, and std=1")
    if dtype == "float32" and merged.get("scale", "zero_one") not in {"none", "zero_one"}:
        raise DatasetFailure("INVALID_INPUT", "float32 image scale must be none or zero_one")
    if len(records) < 2 or len(records) > MAX_ROWS:
        raise DatasetFailure("RESOURCE_LIMIT", f"image dataset sample count must be in 2..={MAX_ROWS} for this materialized preparation path")
    explicit_mapping = settings.get("label_mapping")
    if explicit_mapping is not None:
        if (not isinstance(explicit_mapping, dict) or set(explicit_mapping) != set(classes)
                or any(type(value) is not int or value < 0 or value > 65535 for value in explicit_mapping.values())
                or len(set(explicit_mapping.values())) != len(explicit_mapping)):
            raise DatasetFailure("INVALID_INPUT", "label_mapping must map every observed class to a unique index in 0..=65535")
        mapping = explicit_mapping
    else:
        mapping = {label: index for index, label in enumerate(classes)}
    output_shape = crop or size
    if output_shape is None:
        raise DatasetFailure("INVALID_INPUT", "resize_shortest_side requires center_crop to define the model input dimensions")
    element_bytes = 1 if dtype == "uint8" else 4
    expected_bytes = len(records) * channels * output_shape[0] * output_shape[1] * element_bytes
    if expected_bytes > MAX_TENSOR_BYTES:
        raise DatasetFailure("RESOURCE_LIMIT", "preprocessed image tensors exceed 512 MiB")
    output = np.empty((len(records), channels * output_shape[0] * output_shape[1]), dtype=np.uint8 if dtype == "uint8" else np.float32)
    labels = np.empty(len(records), dtype=np.uint32)
    for index, (path, label) in enumerate(records):
        cancel_file = settings.get("cancel_file")
        if cancel_file is not None:
            if not isinstance(cancel_file, str) or not cancel_file:
                raise DatasetFailure("INVALID_INPUT", "cancel_file must be a non-empty path")
            if Path(cancel_file).is_file():
                raise DatasetFailure("CANCELLED", "image dataset preparation was cancelled")
        if label not in mapping:
            raise DatasetFailure("INVALID_INPUT", f"image dataset label '{label}' is not in the deterministic class mapping")
        try:
            with Image.open(path) as opened:
                if opened.width < 1 or opened.height < 1 or opened.width * opened.height > 40_000_000:
                    raise DatasetFailure("RESOURCE_LIMIT", f"image '{path.name}' exceeds the 40-megapixel decode limit")
                image = ImageOps.exif_transpose(opened).convert("RGB" if color == "rgb" else "L")
                if shortest is not None:
                    scale = shortest / min(image.width, image.height)
                    image = image.resize((int(image.width * scale), int(image.height * scale)), resampling)
                else:
                    image = image.resize((size[1], size[0]), resampling)
                if crop:
                    left, top = (image.width - crop[1]) // 2, (image.height - crop[0]) // 2
                    image = image.crop((left, top, left + crop[1], top + crop[0]))
                array = np.asarray(image)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise DatasetFailure("INVALID_INPUT", f"cannot decode image '{path.name}': {error}") from error
        if channels == 1:
            array = array[..., None]
        if layout == "nchw":
            array = np.transpose(array, (2, 0, 1))
        if dtype == "float32":
            array = array.astype(np.float32)
            if merged.get("scale", "zero_one") == "zero_one":
                array /= 255.0
            shape = (channels, *(crop or size)) if layout == "nchw" else (*(crop or size), channels)
            reshape = (channels, -1) if layout == "nchw" else (-1, channels)
            if layout == "nchw":
                array = (array.reshape(reshape) - mean[:, None]) / std[:, None]
            else:
                array = (array.reshape(reshape) - mean) / std
        output[index] = array.reshape(-1)
        labels[index] = mapping[label]
    return {"features": output, "labels": labels, "sha256": digest, "source_bytes": source_bytes,
            "preprocessing": {**merged, "class_mapping": mapping, "sample_count": len(records)}}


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
