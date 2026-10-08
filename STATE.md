# STATE.md — QuantForge current project state

**Last reviewed:** 2026-10-09
**Phase:** 1 — native inference
**Overall status:** M0 Windows foundation acceptance is locally verified. M1 native inference is next; ONNX Runtime and CMake are not yet installed.
**Latest verified implementation commit:** `967b2bb` — `feat(core): validate paths within authorized roots`.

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
- [x] M0 Windows acceptance verified: CLI launches, format/Clippy/tests/release build pass offline after dependency fetch; Linux support is deferred.

## Not yet implemented

- [ ] Tauri desktop app.
- [ ] C++ ONNX Runtime worker and runtime protocol implementation (v1 JSON Schema exists).
- [ ] Quantization worker, calibration, dataset adapters.
- [ ] SQLite experiment store and artifact hashing.
- [ ] Baseline evaluator, candidate search, accuracy gates and final benchmark.
- [ ] UI, reports, installers, automated CI, real test results.

## Windows foundation verification status

Windows local verification passed with Cargo 1.99.0 (`x86_64-pc-windows-msvc`). All 32 workspace tests, Clippy, formatting, release build, protocol schema tests and CLI smoke passed with Cargo offline after the approved dependency fetch. Elevated access was needed because Rust tools could not canonicalize the workspace path in the default sandbox. Linux support is deferred for this release target; an earlier WSL status check returned `E_ACCESSDENIED`.

## Immediate next task

**Next:** Install CMake and a pinned ONNX Runtime CPU C++ SDK through the approved Windows dependency workflow. Then implement and test the C++ model-inspection/load operation. Do not begin quantization before baseline correctness is demonstrated.

## Blockers / decisions pending

- Linux support is deferred by the current Windows-only release target. WSL invocation returned `E_ACCESSDENIED`; Linux verification is outside the current milestone.
- CMake is not installed or available on PATH; MSVC 14.44 is installed. ONNX Runtime headers/libraries are not present in the repository. Native C++ worker compilation is pending these dependencies.
- Select license and dependency distribution strategy.
- Pin exact ONNX Runtime version and verify redistributable runtime packaging.
- Select first supported public classification ONNX model and properly licensed validation dataset.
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
| 2026-10-09 | M0 Windows acceptance completed | Windows x64 MSVC Rust toolchain confirmed; all M0 source and tests pass locally; Linux is deferred |

## Updating this file

Only mark items complete after checking the acceptance criteria in `ROADMAP.md`. Add test commands, commit/PR links and platform results to the evidence log as implementation progresses.
