# QuantForge

**Hardware-aware, offline-first neural network optimization workbench.**

QuantForge helps ML students and engineers optimize supported ONNX models for a specific CPU, while tracking model size, predictive accuracy, and inference latency. It is a native desktop application with a scriptable CLI, not a cloud service.

> **Status:** Foundation implementation. The Rust CLI, constraint checks, candidate lifecycle, deterministic queue, optimize-configuration validation, and typed worker protocol exist. Optimization execution, ONNX workers, real benchmarks, and production builds are not implemented yet. Results in design documents are illustrative, not claims of measured performance.

## Core promise

Given an ONNX model, a compatible labeled evaluation dataset, preprocessing configuration, and a hardware target, QuantForge explores supported optimizations and returns the lowest-latency **measured feasible** candidate under user constraints. If none passes, it reports why.

**Default example:** max artifact size **256 MiB** (268,435,456 bytes), max top-1 accuracy loss **1 percentage point** against the baseline, optimize **median steady-state CPU inference latency**. These are defaults, not universal model metrics.

## Planned stack

- **UI:** Tauri 2, React, TypeScript, Vite
- **Controller / CLI:** Rust workspace; Tokio for async process orchestration, SQLite for metadata
- **Native benchmark worker:** C++17/20 + ONNX Runtime C++ API
- **Optimization worker:** bundled Python runtime + ONNX Runtime quantization tools (isolated subprocess)
- **Distribution:** Windows x64 executable is the current target; Linux AppImage / `.deb` is deferred

## Planned workflow

1. Import a supported ONNX model and define input/output contracts.
2. Configure preprocessing, labeled validation dataset, accuracy metric, and target hardware.
3. Run baseline accuracy, artifact-size, and CPU-latency measurements.
4. Generate supported graph/quantization candidates, screening conservatively.
5. Fully evaluate feasible candidates; benchmark serially and rank by measured median latency.
6. Export the chosen ONNX artifact, evaluation report, and reproducibility manifest.

## Repository guide

- [Agent instructions](AGENTS.md) · [Current state](STATE.md) · [Roadmap](ROADMAP.md)
- [Documentation index](docs/README.md) · [Demo plan](DEMO.md)
- [Architecture](docs/architecture/SYSTEM.md) · [Autopilot design](docs/architecture/AUTOPILOT.md)
- [Getting started](docs/development/GETTING_STARTED.md) · [Contributing](CONTRIBUTING.md)

## Non-goals for v1

No arbitrary PyTorch import, GPU inference, LLM-specific quantization, training, kernel invention, cloud accounts, or promise of universal speedups. QuantForge starts with CPU-compatible ONNX classification models and explicitly supported operators.

## License

License not yet selected. See [licensing decision](docs/decisions/0001-license-pending.md); do not assume the repository is open-source licensed until a LICENSE file is added.
