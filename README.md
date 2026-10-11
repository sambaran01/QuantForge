# QuantForge

## Real-Model Compatibility & Benchmarks

Five external model–CSV pairs were inspected on Windows 11 with an Intel Core i5-1235U, ONNX Runtime 1.30.0 `CPUExecutionProvider`, and the packaged QuantForge CLI. All CSVs loaded, but every supplied ONNX file fails protobuf parsing in both reference ONNX Runtime and QuantForge. No inference, optimization, accuracy, or latency result can be measured from these bytes.

| Model | Inference | Optimization | Accuracy/Metric | Baseline p50 | Best p50 | Model Size | Outcome |
|---|---|---|---|---|---|---:|---|
| Digits Random Forest | Failed | Not eligible | Not measured | Not measured | Not measured | 4,223,636 B | Invalid ONNX protobuf |
| Iris Random Forest | Failed | Not eligible | Not measured | Not measured | Not measured | 87,041 B | Invalid ONNX protobuf |
| Letter MLP | Failed | Not eligible | Not measured | Not measured | Not measured | 160,615 B | Invalid ONNX protobuf |
| Pendigits MLP | Failed | Not eligible | Not measured | Not measured | Not measured | 145,296 B | Invalid ONNX protobuf |
| Tiny Shakespeare BiLSTM | Failed | Not eligible | Not measured | Not measured | Not measured | 4,718,921 B | Invalid ONNX protobuf |

The [methodology and reproduction instructions](benchmarks/real-models/README.md), [compatibility evidence](benchmarks/real-models/compatibility.json), and [machine-readable results](benchmarks/real-models/results.json) record file hashes and every observed failure. Dataset provenance is unknown, so any future metric on these CSVs must be labeled provided-dataset evaluation. The model input/output contracts, including the BiLSTM task, remain unknown until intact ONNX binaries are supplied. No benchmark iterations or accuracy comparisons were run.

Separately, five **newly trained replacement ONNX classifiers** were exported from the readable CSVs and passed reference-output parity and packaged CLI evaluation. Their held-out metrics, 500-sample native benchmarks, Autopilot outcomes, and artifact reload evidence are in [replacement-results.json](benchmarks/real-models/replacement-results.json). The new Tiny Shakespeare model is a window classifier, not a BiLSTM; none of these runs establishes compatibility of the original supplied models.

## Current verified vNext scope (2026-10-11)

Image folder and CSV-manifest datasets support deterministic JPEG/PNG preprocessing and typed classification evaluation. Compatible float32 CNN fixtures completed static image QDQ calibration and candidate evaluation. The opt-in schema-v3 streaming path prepares CSV, Parquet, NPY, NPZ, image folders, and image manifests into hash-bound named tensor streams; native ONNX Runtime streaming supports mixed typed inputs, dynamic/fixed batches, score, binary, and class-index adapters. Float32 stream calibration uses bounded deterministic reservoir sampling and the existing Autopilot static INT8 path. Fresh CSV and Parquet source-reader tests each streamed one million records through real ONNX Runtime inference; see `docs/datasets/STREAMING.md` for hardware, model, exact measurements, and caveats. Whole process-tree RAM is not measured. NPZ archives have explicit expanded-size and staging-disk limits. Protocol-v2 ONNX Runtime operator profiles persist in SQLite and display in Graph Explorer; profile overhead is separately measured and remains instrumentation-dependent. Interactive packaged desktop workflows remain unverified.

**Hardware-aware, offline-first neural network optimization workbench.**

QuantForge helps ML students and engineers optimize supported ONNX models for a specific CPU, while tracking model size, predictive accuracy, and inference latency. It is a native desktop application with a scriptable CLI, not a cloud service.

The Models screen also provides an ONNX Graph Explorer backed by the bundled protobuf parser. It displays declared graph topology, tensor names/shapes/dtypes, operator attributes, initializer metadata, and graph quantization evidence. Missing or symbolic shapes remain explicit; initializer payloads are not loaded. The fresh packaged desktop was exercised with a real ONNX fixture: graph extraction, search, fit-view, selection, and node inspection worked. Large-model responsiveness and nested subgraph exploration remain limited.

> **Status:** QuantForge is an offline-first Windows x64 implementation with a shared Rust Autopilot pipeline and bundled ONNX Runtime CPU workers. It supports legacy protocol-v1 classification and protocol-v2 named typed tensors. The image dataset path accepts JPEG/PNG class folders and CSV manifests, with explicit RGB/grayscale, resize, center crop, NCHW/NHWC, float32/uint8, scaling, and mean/std configuration. Static QDQ INT8 quantization is verified for compatible float32 CNN fixtures, including RGB and grayscale examples; compatibility is model/operator specific. Materialized image evaluation retains sample/tensor limits; opt-in schema-v3 streaming handles image sources with bounded preprocessing and external path sorting. The desktop image workflow is integrated with configuration save/restore and automated UI/backend tests, but packaged interactive GUI workflows have not been exercised in this environment. See `STATE.md` and `docs/datasets/IMAGES.md` for verified contracts and release evidence.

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
