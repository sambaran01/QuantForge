# System architecture

```mermaid
flowchart TD
  UI[Tauri + React UI] --> CORE[Rust application core]
  CLI[Rust CLI] --> CORE
  CORE --> DB[(SQLite experiment metadata)]
  CORE --> STORE[Content-addressed artifact store]
  CORE --> SCHED[Autopilot scheduler]
  SCHED --> Q[Quantization worker: packaged Python + ONNX tools]
  SCHED --> B[C++ benchmark worker: ONNX Runtime CPU]
  SCHED --> E[Evaluation runner / metric adapter]
  Q --> STORE
  B --> STORE
  E --> STORE
```

## Ownership

**Rust:** typed domain model, worker lifecycle, timeouts, cancellation, job queue, caching, data validation, persistence, UI/CLI interfaces and reports. **C++:** ONNX Runtime session construction, CPU inference, optional operator profiling and high-resolution timing. **Python worker:** ONNX Runtime quantization/calibration APIs, version-pinned and bundled with application.

## Process boundaries

Launch workers as subprocesses; send versioned JSON requests through stdin or a local IPC channel; receive structured result and logs separately. Do not pass arbitrary shell commands. Benchmark one process at a time; candidate creation may run in parallel under memory/CPU limits.

The core `worker` module provides bounded stdin/stdout/stderr handling, exit-code capture, cancellation and timeout termination. `run_protocol_worker` validates request-ID and protocol-version correlation. The Windows C++ worker retains protocol v1 operations and adds protocol v2 typed multi-input/multi-output inference, benchmarking, profiling, and stream evaluation. Rust `TensorContractV2` describes tensor names, dtypes, dimensions, layouts, source mappings, and classification output interpretation. The shared evaluation adapter dispatches v1, v2, and schema-v3 stream manifests for CLI and Autopilot. Stream payload hashes are checked before one native session reads aligned typed batches. CSV, Parquet, C-order NPY, staged NPZ, and image readers share the same stream storage and evaluation contract. Float32-only stream contracts can provide bounded deterministic calibration samples to the existing static QDQ candidate path; other typed mappings carry explicit quantization-ineligible reasons. Native streaming reports incremental classification metrics and benchmarks a prepared batch without measuring dataset decoding. SQLite schema v4+ stores typed mappings and provenance; later profiling evidence is additive, and legacy rows remain readable. The desktop polls a coalesced progress sidecar for streaming stages and inference batches. It reports native-worker working set only; whole process-tree memory remains unmeasured. See `../datasets/STREAMING.md` for exact bounds and scale evidence.

## Image dataset integration

Raw-image ingestion reuses typed manifests and the existing evaluator. Python decodes JPEG/PNG folder or CSV-manifest samples, applies explicit preprocessing and writes hash-bound typed sample tensors. A compatible float32 CNN fixture has verified image-based static QDQ calibration and Autopilot candidate evaluation. This remains materialized and inherits the image path's 100,000-sample/512-MiB ceiling.

The schema-v3 out-of-core path uses shared hash-bound named tensor files for CSV, Parquet row batches, C-order NPY memory maps, NPZ disk-backed selected-array staging, and JPEG/PNG image folder or manifest preparation. Native protocol-v2 execution handles ordered mixed-dtype multi-input batches in one ONNX Runtime session, incremental score-matrix top-1/top-k, binary and class-index metrics, and fixed-batch padding. Static QDQ calibration is available for float32-only stream contracts via a deterministic bounded reservoir; operator support remains model-specific. Image-folder enumeration uses disk-backed external sorting with bounded fan-in. NPZ expanded payloads are limited by explicit archive, entry, and temporary-disk budgets and only selected arrays are staged. See `../datasets/STREAMING.md` for exact limits and measured scope.

Operator profiling runs in a separate instrumented `typed_profile` session, persists actual ONNX Runtime events in SQLite schema v5, and exposes summaries/heatmaps in Graph Explorer. Profile time is distinct from uninstrumented benchmark latency; optimized/fused event identities may not map to original graph nodes. See `../engineering/PROFILING.md`.

## Cross-platform distribution

Windows: signed installer eventually; main executable, benchmark worker, quantizer worker, runtime DLLs. Linux: AppImage and/or `.deb` with ELF binaries, shared objects and bundled resources. Docker is optional for developer CI, never required for end users.

## Constraints and decisions

All model evaluation runs on local hardware. Keep ONNX Runtime version and optimization passes pinned. Separate search strategy from execution provider. Use content hashes for deduplication and artifact integrity. Full feature contracts are in AUTOPILOT.md, WORKER_PROTOCOL.md, and DATA_MODEL.md.
