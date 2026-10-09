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

The Rust core now has a versioned SQLite experiment journal with transactional experiment creation/status changes, append-only lifecycle events, JSON configuration, model/dataset fingerprints, and a query for queued/running work after restart. Schema version 2 uses foreign keys, WAL mode, busy timeout, JSON validity checks, a digest-indexed artifact table, and named experiment-to-artifact roles. SQLite files remain local and offline. Do not store full private datasets unless the user explicitly requests import/copy.

`ArtifactStore` streams source files into a temporary object while calculating SHA-256, caps individual files at 16 GiB, and atomically places completed objects under `<first-two-digest-hex>/<full-sha256>`. It deduplicates repeated content and verifies size, digest-derived path and file hash before returning objects or indexing them. Database paths remain relative to the store root. If metadata persistence fails after import, the immutable content-addressed file may remain unreferenced.

`ExperimentStore::collect_unreferenced_artifacts` removes indexed objects with no experiment-role references. It serializes against attachment using an immediate SQLite transaction, commits metadata removal before deleting files, and reports missing files. A crash after commit can leave an unindexed object; automatic filesystem sweeps of unindexed objects and stale `.incoming-*` files are not implemented.

## Artifact size accounting

Sum the ONNX file and each unique required external tensor data file for the runnable artifact. Rust `onnx_artifact::inspect_onnx_artifact` scans protobuf metadata without reading raw tensor payloads, safely resolves relative external paths below the model directory, validates referenced offsets and lengths, deduplicates repeated file references, and reports the method string. It rejects malformed metadata, missing/escaping data, and artifacts above 16 GiB. Do not count reports or calibration data as model size. Record both bytes and human-readable MiB; do not conflate decimal MB with MiB.

## Integrity

Hash source model, external data, dataset manifest and referenced sample IDs, preprocessing specification, worker binary/version and transformation recipe. Use canonical serialization for fingerprints and prevent unsafe relative paths in external-data references.

The Rust core currently provides a strict version-1 portable JSON `DatasetManifest`: dataset ID, split name, preprocessing ID, and samples with stable ID, label, slash-separated relative input path, and SHA-256 of input bytes. Manifest files are capped at 8 MiB and 100,000 entries; an individual referenced input is capped at 512 MiB. Input paths are resolved below an authorized root with canonical containment checks, then content hashes are verified before use. Split validation requires matching dataset and preprocessing IDs, different split names, and no shared sample IDs or content hashes.

Calibration sampling ranks each sample by SHA-256 over a domain/version prefix, little-endian seed, length-prefixed sample ID and input digest. It returns the lowest `N` ranks in deterministic order; the seed, manifest hash and selected IDs belong in experiment provenance.

`InputContractV1` is the shared, serializable description of tensor names, element types, fixed or symbolic dimensions, feature ordering, preprocessing operations, missing-value policy, categorical encodings, target extraction and provenance/partition metadata. Rust evaluation validates this contract against the currently supported UCI preprocessing adapter. Static calibration requests may embed the same contract; Rust and the Python worker check that its input tensors and preprocessing identifier agree with the calibration tensor contract. Legacy calibration requests without the nested contract remain accepted during migration. The contract currently describes and cross-validates preprocessing; it does not yet provide a general preprocessing executor or connect the manifest sampler to arbitrary datasets. Calibration and held-out data remain separate through the existing split/overlap checks.

Candidate fingerprints hash source-model, recipe, calibration-identifier, toolchain, and settings bytes as independent SHA-256 components; callers provide canonical structured encodings.
