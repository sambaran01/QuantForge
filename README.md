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
- [License](#license)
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

The supported build and release target is Windows 10/11 x64. A source build needs Rust stable with the MSVC target, Visual Studio 2022 C++ build tools, CMake 3.21+ with CTest, Node.js 22.12+ with npm, 64-bit Python 3.12, and the WebView2 runtime for Tauri. The native provisioning script downloads the pinned ONNX Runtime 1.30.0 CPU SDK and verifies its hash. End users of a packaged release do not need Rust, CMake, Node.js, or Python.

### First-time source setup

```powershell
# Initial dependency acquisition uses the network. Later builds can use the
# downloaded Cargo, npm, Python, and ONNX Runtime dependencies offline.
cargo fetch --locked
cargo fetch --manifest-path apps/desktop/src-tauri/Cargo.toml --locked
.\scripts\Provision-WindowsNative.ps1

python -m venv build\quantization-build-env
$workerPython = (Resolve-Path .\build\quantization-build-env\Scripts\python.exe).Path
& $workerPython -m pip install --disable-pip-version-check --require-hashes -r workers\quantization\requirements.txt

Push-Location apps\desktop
npm ci
Pop-Location
```

`cargo xtask test` uses the environment at `build\quantization-build-env` when it exists. The `requirements.txt` file pins and hashes the Python worker's runtime/test dependencies. `npm ci` restores the frontend exactly from its lockfile. Initial provisioning needs network access; the offline-first claim applies after these dependencies have been acquired.

### Test, build, and run

```powershell
cargo xtask test

$cli = (Resolve-Path .\target\release\quantforge.exe).Path
$worker = (Resolve-Path .\build\native\benchmark-worker\Release\quantforge-benchmark-worker.exe).Path
& $cli --version
& $cli inspect --model .\native\benchmark-worker\tests\fixtures\tiny-classifier-1x3.onnx --worker $worker --json

Push-Location apps\desktop
npm run tauri -- dev
# In another terminal, or after stopping the development app:
npm run typecheck
npm run lint
npm test
npm run build
Pop-Location
```

The tracked `tiny-classifier-1x3.onnx` is a small inspection and test fixture, not a benchmark dataset. It verifies model loading and graph inspection; it does not by itself provide an optimization workload. For a real run, supply a compatible ONNX model plus the matching dataset, calibration/validation manifests, and preprocessing contract. See [CLI workflows and contracts](docs/product/CLI.md), [image datasets](docs/datasets/IMAGES.md), and [streaming datasets](docs/datasets/STREAMING.md). The CLI commands in this README use the built executable path because Cargo does not install `quantforge.exe` onto `PATH`.

### CLI

```powershell
$cli = (Resolve-Path .\target\release\quantforge.exe).Path
& $cli --version
& $cli inspect --model .\path\to\model.onnx --json
& $cli baseline --model .\path\to\mnist-12.onnx --dataset .\path\to\optdigits.tes --preprocess docs\datasets\uci-optdigits8-to-mnist28-v1.json --output runs\base --json
& $cli evaluate tensors --model .\path\to\classifier.onnx --manifest .\path\to\validation.json --contract .\path\to\input-contract.json --input-root .\path\to\samples --output runs\tensor-eval --json
& $cli quantize dynamic --model .\path\to\model.onnx --output runs\dynamic-int8 --per-channel --reduce-range --op-type MatMul --json
& $cli autopilot --model .\path\to\model.onnx --dataset .\path\to\heldout.csv --calibration .\path\to\calibration.json --validation .\path\to\validation.json --preprocess .\path\to\preprocess.json --metric top1-accuracy --candidates baseline,static-int8,dynamic-int8 --max-size 256MiB --max-accuracy-loss 1pp --objective p50-latency --output runs\auto1 --json
& $cli compare --output runs\experiment --experiment experiment-id --json
& $cli report --run runs\experiment --format html
```

The example paths above stand for local inputs and are not files shipped in the repository. The pinned Optdigits adapter requires the exact model named by its preprocessing specification. Calibration and final validation must use disjoint samples, and this build accepts only `CPUExecutionProvider`. Successful Autopilot runs persist measurements and a selected artifact under the output directory; the desktop's Export action writes a verified selected model and report to a user-chosen destination. See [CLI documentation](docs/product/CLI.md) for command semantics and output details.

### Desktop development

`npm run tauri -- dev` launches the desktop shell and its Vite server. Build the CLI and workers first with `cargo xtask build cli` if you have not already run `cargo xtask test`. `npm run dev` alone starts only the frontend development server; it is useful for frontend-only work, but it is not the native application.

### Package a Windows release

```powershell
cargo xtask package
cargo xtask verify
```

Packaging requires the native and Python dependencies to be provisioned as described above and a clean Git working tree. See [release packaging](docs/release/PACKAGING.md) for the manifest, runtime files, and limitations.

## Testing and reproducibility

Historical verification evidence includes `cargo xtask test`, locked release packaging, `cargo xtask verify`, package manifest and x64 PE checks, and desktop startup/workflow smokes. Those records describe their named source commits and are not a substitute for rerunning checks on the current checkout. The benchmark reports retain hashes, manifests, runtime versions, CPU/thread/warmup/timing settings, and independent ONNX Runtime parity checks.

The 2026-11-02 fresh-clone audit reran build and test checks from a remote clone; its exact results and unverified workflows are recorded in [STATE.md](STATE.md). It did not rerun the large ResNet18 benchmark or change saved benchmark evidence.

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

## License

QuantForge project-authored software is licensed under the Apache License, Version 2.0; see [LICENSE](LICENSE). Repository licensing does not change repository visibility or access permissions. Third-party components, model files, datasets, and other supplied materials may have separate terms; retain and follow their applicable license and attribution notices.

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

