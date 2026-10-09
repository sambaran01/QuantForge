# Reproducibility and provenance

Every experiment exports a versioned `manifest.json`, `results.json`, raw timing data and optional HTML report. Pin the ONNX Runtime, quantizer toolchain and relevant dependency versions. Hash the model and required external data, dataset manifest, preprocessing spec, candidate recipes and output artifacts.

## Minimum manifest fields

```json
{
  "schema_version": "1.0",
  "product": "QuantForge",
  "model_sha256": "<sha256>",
  "validation_manifest_sha256": "<sha256>",
  "calibration_manifest_sha256": "<sha256>",
  "preprocessing_sha256": "<sha256>",
  "seed": 42,
  "objective": "p50-latency",
  "constraints": {"max_size_bytes": 268435456, "max_accuracy_loss_fraction": 0.01},
  "environment": {"cpu": "<cpu>", "os": "<os>", "onnxruntime": "<version>", "threads": 4},
  "selected_candidate_sha256": "<sha256-or-null>"
}
```

## Replay requirements

Store the exact candidate recipe, calibration method/sample IDs, graph-optimization settings, input shapes, quantization exclusions, worker versions and benchmark procedure. Reports include each external tensor file's model-relative location, byte length and SHA-256, together with the size-accounting method; absolute local paths are kept out of exported reports. A rerun should reproduce configuration and functional outputs where deterministic, but latency will vary with thermals, scheduler, frequency scaling and background tasks. Report these limitations.

## Privacy

Avoid embedding raw user data, absolute private paths or model weights in HTML reports unless explicitly requested. Export manifests using portable relative paths and hashes when possible.
