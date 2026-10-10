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

The core `worker` module provides bounded stdin/stdout/stderr handling, exit-code capture, cancellation and timeout termination. `run_protocol_worker` validates request-ID and protocol-version correlation. The Windows C++ worker retains protocol v1 operations and adds protocol v2 typed multi-input/multi-output inference plus typed benchmarking. Rust `TensorContractV2` describes tensor names, dtypes, dimensions, layouts, source mappings, and classification output interpretation. The shared evaluation adapter dispatches v1 and v2 dataset contracts for both CLI and Autopilot. Typed batches are aligned and hash-verified before ONNX Runtime execution; typed benchmark samples use an existing prepared batch, one ORT session, and exclude dataset decoding. Typed reports feed the existing candidate comparison and finalist remeasurement path. SQLite schema v4 stores the typed contract, protocol version, mappings, provenance, and reproducibility paths additively; legacy rows remain protocol v1. The existing Python quantizer remains limited to the legacy single-input float32 calibration contract, so typed Autopilot runs identify INT8 as ineligible and can rank measured FP32/runtime-profile candidates. The desktop dataset workflow accepts and saves/restores schema-v2 tensor contracts and displays eligibility in persisted reports. Portable packaged typed desktop interaction remains to be verified.

## Image dataset integration

The initial raw-image ingestion slice reuses the typed dataset manifest and existing evaluation path. Python decodes JPEG/PNG image-folder or CSV-manifest samples, applies explicit preprocessing and writes hash-bound typed sample tensors. This remains materialized and inherits the existing 100,000-row / 512-MiB ceiling. Out-of-core dataset processing and ONNX Runtime operator profiling are not implemented yet.

## Cross-platform distribution

Windows: signed installer eventually; main executable, benchmark worker, quantizer worker, runtime DLLs. Linux: AppImage and/or `.deb` with ELF binaries, shared objects and bundled resources. Docker is optional for developer CI, never required for end users.

## Constraints and decisions

All model evaluation runs on local hardware. Keep ONNX Runtime version and optimization passes pinned. Separate search strategy from execution provider. Use content hashes for deduplication and artifact integrity. Full feature contracts are in AUTOPILOT.md, WORKER_PROTOCOL.md, and DATA_MODEL.md.
