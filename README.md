# QuantForge

QuantForge is an offline-first Windows x64 workbench for measuring and optimizing CPU inference of compatible ONNX models.

It is intended for ML engineers, systems engineers, and students who need evidence about a model on a particular CPU. QuantForge inspects graphs, prepares declared dataset contracts, measures baselines and candidates under identical workloads, enforces accuracy and size constraints, and exports only validated artifacts. It does not assume that smaller or quantized means faster.

## Contents

- [Capabilities](#capabilities)
- [Architecture](#architecture)
- [Workflow and Autopilot](#workflow-and-autopilot)
- [Supported inputs](#supported-inputs)
- [Real-world benchmark: ResNet18](#real-world-benchmark-resnet18)
- [Additional Benchmarks: Tabular and Sequence Models](#additional-benchmarks-tabular-and-sequence-models)
- [Desktop screenshots](#desktop-screenshots)
- [Installation and usage](#installation-and-usage)
- [Testing and reproducibility](#testing-and-reproducibility)
- [Limitations](#limitations)
- [Repository structure](#repository-structure)

## Capabilities

- Offline Tauri desktop workflow and scriptable Rust CLI.
- ONNX model loading, metadata inspection, operator graph inspection, and Graph Explorer.
- CPU inference through the bundled C++ ONNX Runtime worker.
- Baseline and candidate timing with recorded CPU, runtime, batch, thread, and graph settings.
- Autopilot search over baseline, supported static QDQ INT8, dynamic INT8, CPU thread counts, and graph optimization levels.
- Accuracy- and size-constrained candidate comparison; slower or inaccurate candidates can be rejected.
- CSV, Parquet, NPY, NPZ, JPEG/PNG image folders, and JPEG/PNG image manifests through explicit typed contracts.
- Bounded-memory preparation and streaming evaluation with hash-bound manifests and disjoint calibration/validation partitions.
- Separate ONNX Runtime operator profiling, SQLite experiment history, content-addressed artifacts, JSON reports, and selected-model export/reload.

Compatibility is contract-driven. QuantForge does not claim support for every ONNX operator, tensor type, architecture, or ML task.

## Why QuantForge exists

CPU optimization is workload- and hardware-dependent. Quantization can reduce model size while increasing latency or changing predictions. QuantForge measures the baseline and candidates against the same prepared samples and CPU configuration, then records why candidates were accepted or rejected. In the ResNet18 benchmark, QDQ reduced size by 74.76% but increased p50 latency from 71.212 ms to 82.605 ms and exceeded the one-percentage-point accuracy-loss limit, so FP32 remained selected.

## Technology stack

| Component | Role |
|---|---|
| Rust 2021 | CLI, orchestration, worker supervision, constraints, persistence, reports, and Tauri commands |
| C++20 | Native ONNX Runtime CPU worker, typed inference, timing, streaming evaluation, and profiling |
| Python 3.12 environment | Dataset preparation and version-pinned quantization/calibration |
| ONNX Runtime 1.30.0 | CPU execution, timing, and profiling |
| Tauri 2 | Windows desktop shell |
| React 19 + TypeScript | Desktop UI, reports, Graph Explorer, profiling, and history |
| SQLite | Experiment journal, candidate evidence, profiling data, and artifact references |
| CMake/MSVC | Native Windows x64 worker build |

## Architecture

```mermaid
flowchart TD
    U[User] --> UI[Tauri + React UI]
    U --> CLI[quantforge CLI]
    UI --> R[Rust core and Tauri commands]
    CLI --> R
    R --> A[Autopilot orchestrator]
    R --> D[Dataset ingestion and preprocessing]
    D --> M[Hash-bound tensor manifests]
    A --> Q[Packaged Python quantization worker]
    A --> W[C++ ONNX Runtime CPU worker]
    M --> W
    W --> B[Benchmark and profiling evidence]
    R --> DB[(SQLite experiment history)]
    R --> S[Content-addressed artifact store]
    B --> DB
    Q --> S
    W --> S
    S --> E[Exported and reloadable ONNX artifact]
```

Rust owns contracts, scheduling, cancellation, worker lifecycles, persistence, reports, and UI/CLI coordination. Python performs supported quantization and calibration. C++ owns ONNX Runtime CPU sessions and timing, streaming evaluation, and profiling. Workers are supervised subprocesses using versioned JSON messages. Optimization workflows stay local and offline.

## Workflow and Autopilot

1. Import an ONNX model and inspect graph inputs, outputs, operators, shapes, and dtypes.
2. Configure a supported dataset and explicit input/output contract.
3. Prepare disjoint calibration and validation partitions with hashes and preprocessing metadata.
4. Establish baseline inference, accuracy, size, and timing.
5. Generate eligible quantization, thread, and graph-optimization candidates.
6. Evaluate each candidate under comparable CPU settings.
7. Persist accuracy, latency, size, runtime metadata, and validation evidence.
8. Reject invalid, too-large, too-inaccurate, slower-than-policy, or timed-out candidates.
9. Rank feasible candidates and retain baseline when it is best.
10. Inspect reports, export the selected ONNX artifact, and reload it through ONNX Runtime.

Autopilot uses absolute accuracy limits such as `1pp` and size limits such as `256MiB = 268435456` bytes. A feasible candidate is not automatically an improvement. Quantization is model/operator dependent, and unsupported attempts remain explicit outcomes.

## Supported inputs

QuantForge accepts ONNX models and explicit typed contracts. The verified paths cover single-input classification, score/probability outputs, image preprocessing, and named tensors. Direct PyTorch `.pt`/`.pth`, scikit-learn `.pkl`, arbitrary framework checkpoints, GPU providers, and unsupported ONNX operators are not direct inputs.

| Dataset source | Supported use |
|---|---|
| CSV | Numeric rows with explicit feature and target columns |
| Parquet | Numeric rows through the bounded reader |
| NPY | C-order numeric arrays with declared mapping |
| NPZ | Explicit feature/label arrays with archive and staging limits |
| JPEG/PNG folder | Class-folder image preparation |
| JPEG/PNG image manifest | CSV manifest with validated image paths and labels |

Preprocessing, labels, tensor shapes, dtypes, and output adapters must be declared or established by the supported contract. Sequence data is not automatically a language-generation task.

## Real-world benchmark: ResNet18

The completed benchmark used the unmodified ONNX Model Zoo `resnet18-v1-7.onnx` and supplied Imagenette2-320 data. Input `data` is float32 `[N,3,224,224]`; output is float32 `[N,1000]). Preprocessing was RGB decode, shortest-side resize to 256, 224×224 center crop, [0,1] scaling, ImageNet mean/std normalization, and NCHW conversion. Imagenette synsets were mapped to sparse ImageNet-1K indices.

Calibration used 500 deterministic training images. FP32 and QDQ accuracy used all 3,925 validation images. QOperator used a separate deterministic 1,000-image validation subset. Accuracy is **Imagenette subset top-1 on the provided dataset**, not full ImageNet validation accuracy.

Host/runtime: 12th Gen Intel Core i5-1235U, Windows 11 x64, ONNX Runtime 1.30.0, CPUExecutionProvider, batch 1, one intra-op thread, graph optimizations disabled, 50 warmups, five trials of 100 timed calls. Latency excludes decoding and model loading.

| Candidate | Accuracy | Delta | p50 / p95 / p99 | Size | Decision |
|---|---:|---:|---:|---:|---|
| FP32 | 2,953/3,925 · 75.2357% | 0 pp | 71.212 / 87.395 / 102.093 ms | 46,820,737 B | Autopilot selected |
| INT8 QDQ | 2,908/3,925 · 74.0892% | −1.1465 pp | 82.605 / 105.166 / 122.617 ms | 11,816,432 B | Rejected |
| INT8 QOperator | 744/1,000 · 74.4% | −1.2 pp on same subset | 685.299 / 707.149 / 814.506 ms | 11,805,421 B | Separate test; rejected |

QDQ was 74.76% smaller but slower and outside the one-point accuracy limit. QOperator was tested separately, not in the desktop two-candidate Autopilot run. The desktop experiment sampled a 716,169,216-byte simultaneous process-tree peak; per-candidate process-tree peaks were not retained.

**Smaller models are not automatically faster models.**

See [detailed methodology](benchmarks/resnet18-imagenette/README.md) and [results.json](benchmarks/resnet18-imagenette/results.json).

## Additional Benchmarks: Tabular and Sequence Models

The five original supplied ONNX files were corrupted protobufs and failed ONNX checker, reference ONNX Runtime loading, and packaged inspection. They were not successfully evaluated. New replacement ONNX classifiers were trained from the readable CSVs. These results validate supported workflows; they do not validate the original files.

| Model | Held-out accuracy | Baseline p50 / p95 / p99 (ms) | Selected configuration | Selected p50 / p95 / p99 (ms) | Model size |
|---|---:|---:|---|---:|---:|
| Digits Random Forest | 226/232 (97.41%) | 0.31085 / 0.45497 / 0.73693 | Baseline, 2 threads | 0.26290 / 0.32280 / N/A | 924,517 B |
| Iris Random Forest | 17/20 (85.00%) | 0.01390 / 0.01490 / 0.01860 | Baseline, 2 threads | 0.01390 / 0.01490 / N/A | 21,857 B |
| Letter MLP | 2341/2536 (92.31%) | 0.06130 / 0.06670 / 0.07382 | Baseline, 2 threads, basic graph passes | 0.05055 / 0.05521 / N/A | 12,441 B |
| Pendigits MLP | 1715/1797 (95.44%) | 0.05170 / 0.06011 / 0.07092 | Baseline, 1 thread, basic graph passes | 0.04230 / 0.06431 / N/A | 8,265 B |
| Tiny Shakespeare window Random Forest | 184/1200 (15.33%) | 0.34295 / 0.41604 / 0.60057 | Baseline | 0.34295 / 0.41604 / 0.60057 | 16,943,080 B |

These are provided-dataset held-out scores for newly trained models. Selected p99 N/A values were not retained in the original candidate summaries. They measure prepared model inference, not complete dataset processing. No INT8 speedup was demonstrated. Tiny Shakespeare is a 48-position window Random Forest, not a BiLSTM or language-generation model; its 15.33% score is reported transparently.

Median baseline-to-selected ratios were approximately 1.18× for Digits, 1.21× for Letter, and 1.22× for Pendigits. Iris showed no measurable p50 improvement; Tiny Shakespeare retained baseline.

| Dataset | Reference dataset |
|---|---|
| Digits | [scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) |
| Iris | [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris) |
| Letter Recognition | [UCI Letter Recognition](https://archive.ics.uci.edu/dataset/59/letter+recognition) |
| Pen-Based Digits | [UCI Pen-Based Recognition](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits) |
| Tiny Shakespeare | [Karpathy tinyshakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) |

The links are reference sources; exact provenance of the supplied CSVs is not asserted. See [replacement results](benchmarks/real-models/replacement-results.json), [compatibility report](benchmarks/real-models/compatibility.json), and [methodology](benchmarks/real-models/README.md).

## Desktop screenshots

Real screenshots from the completed ResNet18 GUI workflow:

| Model inspection | Dataset configuration |
|---|---|
| ![Model inspection](benchmarks/resnet18-imagenette/screenshots/02-model-inspection.png) | ![Dataset configuration](benchmarks/resnet18-imagenette/screenshots/03-dataset-configuration.png) |

| Autopilot | Candidate comparison |
|---|---|
| ![Autopilot](benchmarks/resnet18-imagenette/screenshots/05-autopilot-running.png) | ![Candidate comparison](benchmarks/resnet18-imagenette/screenshots/06-candidate-comparison.png) |

| Operator profiler | Graph Explorer |
|---|---|
| ![Operator profiler](benchmarks/resnet18-imagenette/screenshots/08-operator-profiler.png) | ![Graph Explorer](benchmarks/resnet18-imagenette/screenshots/09-graph-explorer.png) |

| Exported model |
|---|
| ![Exported model](benchmarks/resnet18-imagenette/screenshots/10-exported-model.png) |

## Installation and usage

### Prerequisites

The supported release target is Windows 10/11 x64 with Rust stable/Cargo, MSVC/Visual Studio 2022 C++ tools, CMake 3.21+, Node.js/npm, and WebView2 for Tauri. `scripts/Provision-WindowsNative.ps1` provisions the pinned ONNX Runtime CPU SDK. Python is needed for the developer quantization environment and reproducibility scripts; packaged users use bundled workers.

### Build and package

```powershell
cargo fmt --all -- --check
cargo build --workspace --release --locked --offline
.\scripts\Provision-WindowsNative.ps1
cargo xtask test
cargo xtask package
cargo xtask verify
```

See [packaging documentation](docs/release/PACKAGING.md).

### CLI

```powershell
quantforge --version
quantforge inspect --model model.onnx --json
quantforge baseline --model mnist-12.onnx --dataset optdigits.tes --preprocess docs/datasets/uci-optdigits8-to-mnist28-v1.json --output runs/base --json
quantforge evaluate tensors --model classifier.onnx --manifest validation.json --contract input-contract.json --input-root samples --output runs/tensor-eval --json
quantforge quantize dynamic --model model.onnx --output runs/dynamic-int8 --per-channel --reduce-range --op-type MatMul --json
quantforge autopilot --model model.onnx --dataset heldout.csv --calibration calibration.json --validation validation.json --preprocess preprocess.json --metric top1-accuracy --candidates baseline,static-int8,dynamic-int8 --max-size 256MiB --max-accuracy-loss 1pp --objective p50-latency --output runs/auto1 --json
quantforge compare --output runs/experiment --experiment experiment-id --json
quantforge report --run runs/experiment --format html
```

The pinned Optdigits adapter and typed named-tensor path are supported. Calibration and validation must be disjoint, and this build accepts only `CPUExecutionProvider`. See [CLI documentation](docs/product/CLI.md), [image datasets](docs/datasets/IMAGES.md), and [streaming datasets](docs/datasets/STREAMING.md).

### Desktop development

```powershell
cd apps/desktop
npm ci
npm run dev
npm run typecheck
npm run lint
npm test
```

## Testing and reproducibility

Saved verification evidence includes `cargo xtask test`, locked offline release packaging, `cargo xtask verify`, a 789-file package manifest check, 136 x64 PE checks, and a six-second desktop startup smoke. The benchmark reports retain hashes, manifests, runtime versions, CPU/thread/warmup/timing settings, and independent ONNX Runtime parity checks.

This README-only pass did not rerun the application, tests, packaging, inference, quantization, Autopilot, or GUI. Claims are cross-checked against saved source, reports, and screenshots.

## Limitations

- Verification is CPU-focused; GPU providers are not supported by the current CLI contract.
- INT8 eligibility and performance depend on model operators, graph structure, tensor types, and preprocessing.
- Dataset mappings and preprocessing must be explicit; arbitrary task semantics are not inferred from filenames.
- Per-candidate process-tree memory peaks are unavailable in the saved ResNet18 runs.
- Replacement-model results do not establish compatibility of the original corrupted ONNX files or generalization performance.
- Linux packaging, clean-machine installation, GPU backends, arbitrary framework checkpoints, and universal ONNX architecture coverage are outside the verified scope.

## Repository structure

```text
crates/                    Rust core, Autopilot, and CLI
native/benchmark-worker/   C++ ONNX Runtime CPU worker and tests
workers/quantization/      Python preparation, quantization, and inspection
apps/desktop/              Tauri + React desktop application
benchmarks/                Compatibility and real-model reports
docs/                      Architecture, datasets, evaluation, profiling, release
schemas/                   Versioned JSON/message schemas
scripts/                   Windows provisioning and packaging
xtask/                     Test, package, and verification commands
```

## Project status

QuantForge is an implemented Windows x64 CPU optimization workbench with shared Rust orchestration, bundled native and Python workers, a Tauri desktop UI, and reproducible benchmark evidence. It has been validated with a real ResNet18/Imagenette workflow and newly trained replacement fixtures. That evidence demonstrates measured compatibility for those contracts; it does not promise universal ONNX support, production readiness on every machine, or guaranteed quantization speedups.

## Further documentation

- [System architecture](docs/architecture/SYSTEM.md)
- [Autopilot contract](docs/architecture/AUTOPILOT.md)
- [Evaluation](docs/engineering/EVALUATION.md)
- [Benchmarking](docs/engineering/BENCHMARKING.md)
- [Profiling](docs/engineering/PROFILING.md)
- [Reproducibility](docs/engineering/REPRODUCIBILITY.md)
- [Security](docs/engineering/SECURITY.md)
- [Testing](docs/development/TESTING.md)
- [Current verified state](STATE.md)

