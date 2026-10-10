# QuantForge

## Current verified vNext scope (2026-10-10)

Image folder and CSV-manifest datasets support deterministic JPEG/PNG preprocessing and typed classification evaluation. A compatible float32 CNN fixture completed static image calibration/quantization and candidate evaluation. Numeric CSV has an opt-in schema-v3 streaming Autopilot path for one dynamic-batch float32 input and score-matrix output; the real held-out run exceeded one million records with measured worker memory evidence. Protocol-v2 ONNX Runtime operator profiles persist in SQLite and display in the Graph Explorer. These slices have limits: image preparation and non-CSV sources remain materialized; streaming does not yet cover Parquet/NPY/NPZ/images/mixed or multi-input tensors; profiling has component and real worker integration tests but has not been exercised through an automated packaged desktop window. See `STATE.md`, `docs/datasets/STREAMING.md`, and `docs/engineering/PROFILING.md` for evidence and limitations.

**Hardware-aware, offline-first neural network optimization workbench.**

QuantForge helps ML students and engineers optimize supported ONNX models for a specific CPU, while tracking model size, predictive accuracy, and inference latency. It is a native desktop application with a scriptable CLI, not a cloud service.

The Models screen also provides an ONNX Graph Explorer backed by the bundled protobuf parser. It displays declared graph topology, tensor names/shapes/dtypes, operator attributes, initializer metadata, and graph quantization evidence. Missing or symbolic shapes remain explicit; initializer payloads are not loaded. The fresh packaged desktop was exercised with a real ONNX fixture: graph extraction, search, fit-view, selection, and node inspection worked. Large-model responsiveness and nested subgraph exploration remain limited.

> **Status:** Early Windows x64 implementation. Rust orchestration and a C++ ONNX Runtime 1.30.0 worker support model inspection, legacy v1 float32 inference/benchmarking/evaluation, and versioned v2 typed batched inference. The v2 path accepts multiple named inputs and outputs with float32, float16, float64, int32, int64, uint8, int8, and bool tensors, validates declared names/dtypes/shapes, and supports dynamic batch dimensions. The CLI `infer` command and Models screen accept a local typed tensor payload; Rust can interpret selected outputs as score matrices (top-1/top-k), binary logits/probabilities, or class indices when labels are included. CSV/Parquet/NPY/NPZ preparation can emit schema-v2 named, hash-bound tensor files from an explicit `typed_contract`; `quantforge evaluate typed` evaluates those files through real protocol-v2 ONNX Runtime batches with score, binary, or class-index adapters. Typed preparation reports `quantization_eligible=false` because current quantization/calibration requires the legacy single-input float32 contract. Typed dataset evaluation is not yet connected to Autopilot ranking, typed experiment persistence, or the desktop dataset mapping flow; pinned Optdigits and Autopilot remain on the v1 path. Custom tabular datasets are read by the bundled Python worker, split deterministically into disjoint calibration and held-out partitions, and materialized before evaluation. Image-folder and CSV image-manifest preparation accepts JPEG/PNG with explicit RGB/grayscale, resize/crop, NCHW/NHWC, float32/uint8 scaling and channel normalization settings; this initial path shares typed evaluation and is bounded by the existing 100,000-row/512-MiB materialization limits. The production package includes PyArrow for Parquet. Persisted experiment evaluation remains classification-only, one float32 input and one float32 score output shaped `[batch, classes]`; dataset ceiling remains 100,000 rows / 512 MiB. The pinned Optdigits model's cross-domain adaptation is not its MNIST validation score. Measurements are machine-specific and make no general performance claims.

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

## Windows developer build commands

The Cargo `xtask` alias is the unified Windows x64 build entry point. Run these from the repository root:

```powershell
cargo xtask build cli
cargo xtask build desktop
cargo xtask build all
cargo xtask test
cargo xtask package
cargo xtask doctor
cargo xtask verify
cargo xtask clean --dry-run
```

`cargo xtask package` builds from the current source and stages the portable application in `releases\windows-x64\`. It requires a clean Git tree; `--allow-dirty` is for local verification and the manifest records dirty-source provenance. The package command reuses the repository's Windows PowerShell release script. Developer builds require Rust/MSVC, CMake, Node.js/npm, and the project quantization-worker environment. End users launch `releases\windows-x64\QuantForge.exe` directly and do not need those build tools. `cargo xtask clean` only targets known generated build directories and never removes the portable release, experiments, datasets, or unknown directories.

## Non-goals for v1

No arbitrary PyTorch import, GPU inference, LLM-specific quantization, training, kernel invention, cloud accounts, or promise of universal speedups. QuantForge starts with CPU-compatible ONNX classification models and explicitly supported operators.

## License

License not yet selected. See [licensing decision](docs/decisions/0001-license-pending.md); do not assume the repository is open-source licensed until a LICENSE file is added.
