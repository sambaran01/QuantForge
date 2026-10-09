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

The core `worker` module provides bounded stdin/stdout/stderr handling, exit-code capture, cancellation and timeout termination. `run_protocol_worker` adds typed response decoding and request-ID correlation. The Windows C++ worker supports model inspection, bounded float32 inference, and serial latency sampling using the pinned ONNX Runtime CPU package. Rust CLI `optimize` and `autopilot` run baseline and selected static QDQ/dynamic INT8 candidates, persist outcomes and compare complete evidence. They support the pinned UCI adapter and a manifest-backed single-input float32 adapter with shared `Scale` preprocessing for calibration and evaluation. Windows CPU hardware/thread and ONNX Runtime provider metadata are recorded, and candidate benchmarks are serialized. An initial Tauri + React desktop scaffold exposes local model inspection, experiment history, optimize/autopilot launch, cooperative cancellation, comparison, report export, and monotonic elapsed-progress events with configurable experiment/candidate budgets. Progress includes the active run and latest persisted candidate stage read from the same SQLite journal, without a parallel progress state model. A staged portable resource layout passed actual CLI inference, CPU benchmarking and quantizer-worker discovery checks. Live Tauri event delivery, broader dataset/preprocessing support and installed-package validation remain pending.

## Cross-platform distribution

Windows: signed installer eventually; main executable, benchmark worker, quantizer worker, runtime DLLs. Linux: AppImage and/or `.deb` with ELF binaries, shared objects and bundled resources. Docker is optional for developer CI, never required for end users.

## Constraints and decisions

All model evaluation runs on local hardware. Keep ONNX Runtime version and optimization passes pinned. Separate search strategy from execution provider. Use content hashes for deduplication and artifact integrity. Full feature contracts are in AUTOPILOT.md, WORKER_PROTOCOL.md, and DATA_MODEL.md.
