# Data model and persistence

## Entities

- **ModelArtifact:** SHA-256, ONNX path, external data references, byte size, input/output metadata, toolchain.
- **DatasetManifest:** SHA-256, sample IDs, split (`calibration`/`validation`), preprocessing hash, label mapping.
- **Experiment:** ID, creation time, objective, constraints, baseline ID, hardware fingerprint, status.
- **Candidate:** ID, parent ID, transform recipe, calibration references, status, rejection reason, artifact hash.
- **Evaluation:** candidate ID, metric name/value, sample count, screening/full marker, validity checks.
- **Benchmark:** candidate ID, raw per-round timings, percentiles, CPU/thread/runtime metadata.
- **Report:** selected candidate, alternatives, warnings, provenance, manifest version.

## Storage

SQLite for relational metadata and indexes; content-addressed directories for immutable model artifacts and raw results. Use temporary directories for in-progress workers; only commit successful artifacts after checksum validation. Maintain schema migrations and retention/cleanup rules. Do not store full private datasets unless the user explicitly requests import/copy.

## Artifact size accounting

Sum the ONNX file and any required external tensor data files for the runnable artifact. Do not count reports or calibration data as model size. Record both bytes and human-readable MiB; do not conflate decimal MB with MiB.

## Integrity

Hash source model, external data, dataset manifest and referenced sample IDs, preprocessing specification, worker binary/version and transformation recipe. Use canonical serialization for fingerprints and prevent unsafe relative paths in external-data references.

The autopilot queue keys duplicates by the complete set of source-model, recipe, calibration-identifier, toolchain, and settings SHA-256 digests. The current queue accepts these digests as typed inputs; it does not yet compute them.
