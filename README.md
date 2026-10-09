# QuantForge

**Hardware-aware, offline-first neural network optimization workbench.**

QuantForge helps ML students and engineers optimize supported ONNX models for a specific CPU, while tracking model size, predictive accuracy, and inference latency. It is a native desktop application with a scriptable CLI, not a cloud service.

> **Status:** Early Windows x64 implementation. Rust orchestration and a C++ ONNX Runtime 1.30.0 worker support model inspection, bounded float32 inference, serial CPU latency sampling, and top-1 evaluation for the pinned UCI Optdigits adapter plus a narrow manifest-backed single-input float32 adapter. The manifest path supports deterministic `Scale` preprocessing shared by calibration and held-out evaluation. `quantforge optimize` and `quantforge autopilot` evaluate baseline, static QDQ and dynamic INT8 candidates, persist evidence in SQLite, enforce accuracy/size constraints, and rank measured results. Autopilot supports deterministic candidate-family, CPU thread-count and graph-optimization grids, deadlines and Ctrl+C cancellation; it searches all four ORT graph levels by default and chooses a bounded thread profile from detected physical/logical processor counts unless explicitly configured. The only supported provider is CPUExecutionProvider, and its availability is checked at runtime. Static INT8 supports fixed-shape float32 calibration tensors, QDQ/QOperator formats and MinMax/Entropy/Percentile methods. General input types, preprocessing, multi-input models, and the desktop app and Windows package remain incomplete. The pinned Optdigits model's cross-domain adaptation is not its MNIST validation score. Measurements are machine-specific and make no general performance claims.

## Core promise

Given an ONNX model, a compatible labeled evaluation dataset, preprocessing configuration, and a hardware target, QuantForge explores supported optimizations and returns the lowest-latency **measured feasible** candidate under user constraints. If none passes, it reports why.

**Default example:** max artifact size **256 MiB** (268,435,456 bytes), max top-1 accuracy loss **1 percentage point** against the baseline, optimize **median steady-state CPU inference latency**. These are defaults, not universal model metrics.

## Planned stack

- **UI:** Tauri 2, React, TypeScript, Vite
- **Controller / CLI:** Rust workspace; Tokio for async process orchestration, SQLite for metadata
- **Native benchmark worker:** C++20 + ONNX Runtime C++ API, currently Windows x64/MSVC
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
