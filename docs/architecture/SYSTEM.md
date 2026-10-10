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

The core `worker` module provides bounded stdin/stdout/stderr handling, exit-code capture, cancellation and timeout termination. `run_protocol_worker` validates request-ID and protocol-version correlation. The Windows C++ worker retains protocol v1 float32 inference/evaluation and adds protocol v2 typed multi-input/multi-output inference using the pinned ONNX Runtime CPU package. Rust `TensorContractV2` describes input/output names, dtypes, dimensions, layouts, source mappings, and classification output interpretation. The CLI and Models screen can run typed payloads; labels enable top-1/top-k, binary threshold, or class-index metrics over the supplied batch. `dataset prepare` emits hash-bound schema-v2 per-input files for the existing numeric CSV/Parquet/NPY/NPZ readers, and `evaluate typed` validates and feeds aligned bounded batches into the v2 worker. Typed datasets are not yet used by Autopilot candidate ranking or the desktop dataset workflow; typed experiment persistence is available at schema v4 but the typed dataset workflow does not yet populate it. Existing Autopilot remains on v1 single-input float32. Rust CLI `optimize` and `autopilot` run baseline and selected static QDQ/dynamic INT8 candidates, persist outcomes and compare complete evidence. Windows CPU hardware/thread and ONNX Runtime provider metadata are recorded, and candidate benchmarks are serialized. The desktop exposes local model inspection, graph exploration, experiment history, optimize/autopilot launch, typed inference, cooperative cancellation, comparison, report export, and progress events. A staged portable resource layout passed actual CLI inference, CPU benchmarking and quantizer-worker discovery checks. Clean-machine and installed-package validation remain pending.

## Cross-platform distribution

Windows: signed installer eventually; main executable, benchmark worker, quantizer worker, runtime DLLs. Linux: AppImage and/or `.deb` with ELF binaries, shared objects and bundled resources. Docker is optional for developer CI, never required for end users.

## Constraints and decisions

All model evaluation runs on local hardware. Keep ONNX Runtime version and optimization passes pinned. Separate search strategy from execution provider. Use content hashes for deduplication and artifact integrity. Full feature contracts are in AUTOPILOT.md, WORKER_PROTOCOL.md, and DATA_MODEL.md.
