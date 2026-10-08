# STATE.md — QuantForge current project state

**Last reviewed:** 2026-10-09
**Phase:** 1 — native inference
**Overall status:** M0 Windows foundation acceptance is locally verified. M1 is in progress: a named UCI Optdigits top-1 baseline and file-backed serial CPU benchmark now run through the Rust CLI and native worker. External tensor accounting, generic dataset manifests, calibration, quantization, and candidate optimization remain incomplete.
**Latest verified implementation commit:** `7079362` — `feat(evaluation): add UCI top1 baseline and CPU benchmark`.

## Verified implementation and checks

- [x] Product goals, v1 boundaries, and default optimization constraints documented.
- [x] Initial system architecture, Autopilot search plan, benchmarking and evaluation protocols drafted.
- [x] Roadmap, acceptance criteria, contribution and agent guidance drafted.
- [x] Rust workspace with `quantforge-core`, `quantforge-autopilot`, and `quantforge-cli` crates added.
- [x] CLI `--version` command and process-level smoke test added.
- [x] Default 256 MiB and 1 percentage-point constraints implemented with boundary unit tests.
- [x] Worker protocol v1 JSON Schema added and referenced from protocol documentation.
- [x] Windows/Linux CI workflow added for format, Clippy, tests, and release builds.
- [x] Windows local checks passed: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked --offline -- -D warnings`, `cargo test --workspace --locked --offline` (32 tests), `cargo build --workspace --release --locked --offline`, and the CLI `--version` smoke test.
- [x] Worker protocol schema JSON and workspace TOML parsed successfully; `git diff --check` passed.
- [x] Core existing-path resolver rejects traversal and absolute paths and checks canonical containment; focused tests added.
- [x] Candidate lifecycle state machine enforces ordered evaluation, stage-specific rejection/inconclusive outcomes, and terminal states.
- [x] Deterministic candidate-family queue deduplicates full caller-supplied candidate fingerprint components across queued and already-popped items.
- [x] CLI optimize arguments parse explicit size units, absolute percentage-point accuracy loss, required data paths and bounded run settings; execution remains unavailable.
- [x] Core worker runner provides argument-array launch, bounded request/output, stderr/exit capture, timeout, cancellation, and Windows process-tree termination request.
- [x] Typed worker protocol v1 request/response serialization, validation, request-ID correlation, and JSON Schema conformance tests.
- [x] Candidate fingerprint generation using independently hashed SHA-256 components and bounded-memory streaming artifact hashing.
- [x] Windows x64 C++20 worker built against pinned ONNX Runtime 1.30.0 CPU package; the NuGet package SHA-512 is verified during provisioning.
- [x] Native protocol-v1 request parsing with duplicate-key/top-level-field validation and request-ID responses for valid requests.
- [x] Native model inspection reports runtime version, CPU execution provider, named input/output tensor types and shapes.
- [x] Native float32 inference validates shape and finite inputs/outputs, returns real model outputs, and separates session load from inference timing.
- [x] Native serial benchmark supports bounded warmups, rounds, run counts and intra-op threads; reports raw round samples, P50/P95/P99, throughput and CPU/runtime metadata.
- [x] Typed Rust subprocess boundary parses one NDJSON response, preserves structured worker errors and rejects request-ID mismatches.
- [x] Windows native worker suite: six CTest cases for malformed inputs, model inspection, inference output equality and benchmark report fields (tiny Identity fixture only); worker install bundle includes both runtime DLLs and license notices.
- [x] CLI model inspection launches the native worker and has a Windows end-to-end test against the generated ONNX fixture.
- [x] UCI Optdigits test split top-1 evaluator parses and validates fixed-width rows, applies hashed `uci-optdigits8-to-mnist28-v1` preprocessing, streams little-endian float32 tensors to one worker process, and calculates accuracy from actual ONNX predictions.
- [x] Native `evaluate_top1` validates classifier input/output shape, exact file size, normalized finite inputs, and finite scores; worker response returns argmax labels without returning logits.
- [x] `quantforge baseline` writes a JSON report with model/dataset/preprocessing SHA-256, empirical top-1 accuracy, runtime details, and benchmark environment/raw samples.
- [x] Native file-backed benchmark performs configurable bounded warmups and repeated serial runs over deterministic samples; input file reads and tensor construction are excluded from timed regions.
- [x] Dataset source/licensing, cross-domain caveat, preprocessing contract, CLI usage and benchmark methodology documented.
- [x] Windows checks for this slice: Rust formatting and warning-free Clippy passed; workspace tests passed (41 total); release build passed; native MSVC `/W4 /WX` build and eight CTest cases passed.
- [x] Real local baseline executed offline using ONNX Model Zoo MNIST 1.30-compatible model + UCI Optdigits held-out split: 1,095/1,797 correct (0.6093489 point estimate); 500 timed samples recorded. This is cross-domain adaptation, not the model's MNIST score; measurements are machine-specific and not performance claims.
- [x] M0 Windows acceptance verified: CLI launches, format/Clippy/tests/release build pass offline after dependency fetch; Linux support is deferred.

## Not yet implemented

- [ ] Tauri desktop app.
- [ ] General dataset manifests/adapters and validation/calibration overlap checking (the UCI adapter currently accepts only the official test CSV file).
- [ ] Quantization worker, calibration, dataset adapters.
- [ ] SQLite experiment store and content-addressed artifact index (streaming SHA-256 primitives now exist).
- [ ] Baseline evaluator support for generic tasks, external model data accounting, accuracy uncertainty reporting and candidate comparison/search.
- [ ] Desktop UI and reports, installers and clean-machine release smoke tests.

## Windows foundation verification status

Windows local verification passed with Cargo 1.99.0 (`x86_64-pc-windows-msvc`), CMake 4.4.4, Visual Studio 2022/MSVC 19.44.35229, and Windows SDK 10.0.26100. Latest Rust format and warning-free Clippy passed; all 41 workspace tests passed offline; release build passed. C++ was built with `/W4 /WX`; eight CTest cases passed against ONNX Runtime 1.30.0, including Identity-model load, output equality, benchmark report checks, and malformed file-backed evaluation/benchmark requests. A real ONNX Zoo MNIST model completed 1,797 UCI Optdigits examples and a 500-sample serial benchmark. The 124-byte generated Identity fixture verifies worker data flow, not production model support. The recorded benchmark is machine-specific and is not a performance claim. Elevated access was needed because Rust tools could not canonicalize the workspace path in the default sandbox. Linux support is deferred for this release target; an earlier WSL status check returned `E_ACCESSDENIED`.

## Immediate next task

**Next:** Account for ONNX external tensor files safely (or reject models that use them for size-constrained runs), then implement reusable dataset manifests with stable IDs and calibration/validation overlap detection. The current baseline's size field covers only the ONNX file and explicitly marks external data as not included.

## Blockers / decisions pending

- Linux support is deferred by the current Windows-only release target. WSL invocation returned `E_ACCESSDENIED`; Linux verification is outside the current milestone.
- CMake 4.4.4 and ONNX Runtime 1.30.0 SDK are installed/provisioned per-user/local build tree; CMake is not available on this shell's PATH, so invoke its per-user WinGet executable or reopen an environment with the updated PATH. The .NET SDK is absent, but this was bypassed by checksum-verifying the official NuGet package using curl.
- Select license and dependency distribution strategy.
- Verify ONNX Runtime redistribution notices, VC++ runtime dependencies and offline release bundling.
- Recheck ONNX model provenance and licensing before any application packaging or redistribution; repository-wide license remains undecided.
- Baseline adapter uses UCI Optdigits held-out test data resampled to the ONNX Zoo MNIST input format. The observed score is cross-domain and must not be represented as standard MNIST accuracy.
- Baseline report does not account for ONNX external tensor data. `external_tensor_data_included` is false; do not use its `onnx_file_bytes` as a full artifact size gate.
- Accuracy uncertainty intervals are not computed; report labels the result as an empirical point estimate only.
- Decide platform-specific bundling of Python quantizer dependencies.

## Evidence log

| Date | Claim | Evidence |
|---|---|---|
| 2026-10-09 | Documentation plan created | Markdown files in this repository; no builds/tests asserted |
| 2026-10-09 | M0.1 implementation scaffold added | Windows format, Clippy, 6 tests and locked release build passed; schema JSON/TOML parse and `git diff --check` passed; Linux CI pending |
| 2026-10-09 | Core path containment helper added | Windows format, Clippy, 8 workspace tests and locked release build passed; traversal, absolute path and existing child path cases covered |
| 2026-10-09 | Candidate lifecycle enforced | Windows format, Clippy, 13 workspace tests and locked release build passed; full accuracy required before benchmarking or feasibility |
| 2026-10-09 | Deterministic candidate queue and duplicate suppression added | Windows format, Clippy, 16 workspace tests and locked release build passed; duplicate key retains all caller-supplied digest components |
| 2026-10-09 | CLI optimize configuration parser integrated | Windows format, Clippy, 22 workspace tests, release build and `git diff --check` passed; valid options are explicitly not executed yet |
| 2026-10-09 | Worker subprocess lifecycle implemented | Windows format, Clippy, 28 workspace tests and release build passed; process-tree fallback remains as documented |
| 2026-10-09 | Typed worker protocol v1 integrated | Windows format/Clippy and 32 workspace tests passed offline; release build and CLI smoke passed offline; request/response JSON Schema conformance verified |
| 2026-10-09 | Candidate fingerprints now compute SHA-256 component digests | 18 Autopilot tests and 13 core tests passed; streaming digest checked against byte hashing; full lint/format/release gates pending |
| 2026-10-09 | Windows C++ ONNX Runtime worker supports inspection, float32 inference and benchmark sampling | CMake 4.4.4 / MSVC 19.44 / Windows SDK 10.0.26100; ONNX Runtime 1.30.0 package SHA-512 verified; C++ /W4 /WX build and six CTest cases passed; no representative classification dataset or performance claim |
| 2026-10-09 | Rust worker protocol supervisor added | Rust format and Clippy passed; 36 workspace tests passed offline, including response parsing, stderr preservation and request-ID mismatch rejection; release build pending |
| 2026-10-09 | Windows CLI model inspection is integrated with the native worker | Full Rust suite: 37 tests passed, including real C++ ONNX Runtime load; six CTest cases passed; CMake install bundle includes worker, runtime DLLs, and license notices |
| 2026-10-09 | M0 Windows acceptance completed | Windows x64 MSVC Rust toolchain confirmed; all M0 source and tests pass locally; Linux is deferred |
| 2026-10-09 | UCI Optdigits baseline and real CPU benchmark path implemented | Commit `7079362`; Rust format/Clippy and 41 workspace tests passed offline; MSVC `/W4 /WX` build and eight CTest tests passed; release build passed; real 1,797-sample cross-domain top-1 run returned 1,095 correct; repeated 500-sample raw latency distribution persisted in ignored build output (local p50 0.0654 ms, p95 0.0834 ms, p99 0.1227 ms on the recorded CPU); no accuracy uncertainty or external tensor accounting |

## Updating this file

Only mark items complete after checking the acceptance criteria in `ROADMAP.md`. Add test commands, commit/PR links and platform results to the evidence log as implementation progresses.
