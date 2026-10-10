# ROADMAP.md — QuantForge delivery plan

Estimates are planning targets for one developer, not promises. **Do not mark milestones complete until tests and evidence exist.**

| Milestone | Target | Deliverable | Acceptance criteria |
|---|---|---|---|
| M0 Foundation | Weeks 1–2 | Rust workspace, CLI, protocol, CI | CLI starts on Windows x64; unit tests, Clippy, and format checks pass. Linux support is deferred. |
| M1 Baseline | Weeks 3–4 | ONNX import, dataset adapter, accuracy and native CPU benchmark | One pinned ONNX classification model evaluated end-to-end; baseline report reproducible |
| M2 Quantization | Weeks 5–6 | Dynamic and static INT8 workers | At least two supported variants; unsupported cases fail safely; model correctness verified |
| M3 Autopilot | Weeks 7–9 | Constrained search, selective quantization, ranking, cancellation | Search respects 256 MiB/1 pp defaults; infeasible runs return reasoned reports |
| M4 Desktop | Weeks 10–12 | Tauri UI, graphs, experiment browser | Users can run and inspect local experiments without CLI; keyboard usable |
| M5 Windows Release | Weeks 13–15 | Windows package, reports, docs | Clean-machine offline install/run on Windows x64; checksumed release; Windows CI and smoke tests |

Linux builds and packages are deferred beyond the current release target. Existing portable source and CI configuration may remain, but Linux verification is not a Windows milestone gate.

## Backlog by priority

### P0 — necessary for credible MVP
- [ ] Define and validate ONNX input/output contract, task metric and preprocessing pipeline (UCI Optdigits v1 adapter implemented; general manifest and preprocessing adapters remain).
- [ ] Capture baseline, operator compatibility, CPU feature flags and runtime versions (top-1 baseline currently captures model/dataset/preprocessing hashes and runtime; CPU metadata and operator profiling remain).
- [x] Run subprocess workers with cancellation, timeout, exit-code and stderr capture (Rust runner implemented; Windows descendant termination falls back to direct-child kill if System32 `taskkill.exe` fails).
- [x] Candidate fingerprinting and duplicate suppression (SHA-256 component hashing and streaming artifact hashing implemented; canonical structured input serialization remains caller-owned).
- [x] Deterministic calibration sample selection and calibration/validation non-overlap checks by stable sample ID and content hash (manifest utilities and static quantization supervisor check implemented; calibration contract v1 binds tensor provenance).
- [ ] Accuracy threshold, artifact-size check and serial latency benchmarking.
- [ ] Finalist rebenchmark and failure/inconclusive report.
- [ ] Reproducibility manifest and exported model integrity verification.
- [ ] SQLite experiment journal, lifecycle recovery, and content-addressed artifact index (baseline CLI lifecycle, verified model/report indexing, indexed unreferenced-object pruning, explicit interrupted-run recovery, and age-gated filesystem orphan sweep implemented; checkpoint resume remains).
- [ ] Dynamic and static INT8 quantization workers (dynamic signed INT8 and fixed-shape float32 static QDQ/QOperator paths, Rust supervisor, public CLI commands and standalone Windows packaging smoke-tested; candidate held-out accuracy integration and desktop installer attachment remain).

### M1 Windows implementation slices
- [x] Pin and provision the Windows x64 ONNX Runtime CPU C++ package with integrity verification.
- [x] Build a C++20 worker that validates protocol v1, inspects ONNX input/output metadata, runs bounded float32 inference, and reports serial latency percentiles.
- [x] Verify the worker against a tiny generated ONNX graph and malformed input cases.
- [x] Connect the Rust engine to the compiled native worker in a Windows CLI integration test and expose model inspection through the CLI.
- [x] Select a licensed held-out dataset and implement matching preprocessing and top-1 accuracy evaluation for the ONNX Zoo MNIST model with UCI Optdigits test split (explicitly cross-domain; not its original MNIST score).
- [x] Produce an end-to-end baseline report that includes model plus external-data size and reproducibility metadata (bounded ONNX protobuf accounting reports external paths/sizes/hashes; observed accuracy remains an empirical point estimate without uncertainty intervals).
- [x] Connect representative-input CPU benchmark results and hardware/thread provenance to the baseline report (serial 1-thread workload, 50 warm-ups, five rounds of 100, raw samples retained; measurement is local and no speedup claim is made).

### P1 — differentiators
- [ ] Operator-level profiling and quantization sensitivity analysis.
- [ ] Pareto frontier and candidate comparison charts.
- [ ] Saved experiment resume and content-addressed cache.
- [ ] CLI JSON output for automation.

### P2 — future
- [ ] Hardware-specific candidate performance predictor.
- [ ] Additional task metrics and model families.
- [ ] GPU execution providers and advanced quantization methods.

## Release gates

See `docs/development/TESTING.md`, `docs/engineering/BENCHMARKING.md`, `docs/release/PACKAGING.md` and `DEMO.md`. No public speedup claims until supported by repeatable real-device results.

## vNext phase evidence (2026-10-10)

The statuses in this dated section are historical; later implementation evidence below supersedes the Phase 3/4 statements.

- [ ] Phase 2 image data: initial raw JPEG/PNG folder and CSV manifest reader, preprocessing, typed manifest generation, and real ONNX fixture tests are present. Autopilot/package/UI end-to-end acceptance has not been verified; current materialized size limits still apply.
- [ ] Phase 3 out-of-core reader: not started; existing preparation limits remain.
- [ ] Phase 4 ONNX Runtime operator profiling and Graph Explorer timing overlays: not started.

## vNext implementation follow-up (2026-10-10)

- [x] Image CSV manifests: tested JPEG and PNG, relative and absolute paths, deterministic labels, invalid/corrupt image rejection, and actual ONNX Runtime inference. Image folder Autopilot also ran a real static-QDQ image-calibration candidate through held-out evaluation. This is a fixture-specific compatibility result, not generic CNN quantization support.
- [x] Bounded numeric CSV path: schema-v3 compact hash-bound split files, dynamic single-float32 input, float32 score matrix, batch cap 1024 / 64 MiB, incremental top-1/top-k, shared Autopilot and SQLite report integration. Actual 1,003,966 held-out records ran through ONNX Runtime. Parquet, NPY/NPZ, images, mixed tensors and multi-input are still materialized/not supported by this stream implementation.
- [x] ONNX Runtime operator profiling: separate instrumented typed operation, actual event aggregation, SQLite v5 persistence/reload/export, and Graph Explorer hotspot panel/component coverage. Packaged desktop profiling interaction remains unverified.
- [ ] Complete packaged image/stream/profiling GUI flow; graphical UI enumeration was unavailable during this implementation run. Existing packaged release startup verification is separate from workflow verification.

## Phase 3 streaming follow-up (2026-10-11)

- [x] Shared schema-v3 hash-bound typed stream contract for CSV, Parquet, C-order NPY, NPZ disk staging, image folders, and CSV image manifests; native protocol-v2 worker executes bounded multi-input batches with eight tensor dtypes and dynamic/fixed batch handling.
- [x] Shared Autopilot streaming metrics for score matrices (top-1/top-k), binary and class-index outputs; fixed-batch padding does not affect metrics. Real native-worker tests cover all source families on small fixtures.
- [x] Deterministic bounded float32 calibration reservoir feeds the existing static QDQ candidate path; real typed CSV → Autopilot → quantized candidate evaluation/benchmark → SQLite compare/restore completed. Other input dtypes are explicitly quantization-ineligible.
- [x] Existing desktop Autopilot panel exposes streaming options and saved/restored calibration sampling limits/seeds. Automated React/backend integration is covered; packaged interactive stream UI remains unverified.
- [ ] Phase 3 scale/release gate remains partial: actual ONNX inference measurements now cover 10k/100k for both CSV and Parquet plus one million records for each. Process-tree peak RAM, per-row progress, full current-source release package verification, and packaged desktop streaming workflow remain outstanding. See `docs/datasets/STREAMING.md` and `STATE.md` for exact values and limits.

## Phase 3/4 follow-up (2026-10-11)

- [x] CSV and Parquet source-reader paths each processed 1,000,000 records through real ONNX Runtime inference; measured fixture results and caveats are in `docs/datasets/STREAMING.md`.
- [x] Deterministic image folder enumeration uses bounded external sort runs and bounded merge fan-in; cancellation and temporary-run cleanup are covered by a 12,000-path stress test.
- [x] NPZ archive limits are disk-backed and configurable, with header-only archive inspection; actual inference is verified from selected arrays in a >512 MiB expanded archive. Large selected-array throughput is not yet measured.
- [x] Tauri progress events expose stage, processed rows, total rows when known, throughput, elapsed time, active batch and native-worker working set; cancellation intent is displayed. Whole process-tree memory remains unmeasured.
- [x] Native profile events include total/mean/min/max/calls/share and instrumented wall-time/session metadata. A real CNN profile test covers Conv, GlobalAveragePool, Flatten and Gemm; Graph Explorer component coverage includes unmatched fused events and a searchable 3,000-node fixture.
- [ ] Phase 3 and Phase 4 remain partial pending simultaneous process-tree memory, packaged interactive streaming/profiler verification, real selected-large-array NPZ inference, profile mapping validation against transformed/fused model variants, and measured interactive graph responsiveness on a packaged application.
