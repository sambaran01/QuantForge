# STATE.md — QuantForge current project state

**Last reviewed:** 2026-10-09
**Phase:** 0 — foundation implementation
**Overall status:** Windows foundation work is locally verified through candidate queue and lifecycle; later milestones remain unimplemented.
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
- [x] Windows local checks passed: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo test --workspace --locked` (28 tests), and `cargo build --workspace --release --locked`.
- [x] Worker protocol schema JSON and workspace TOML parsed successfully; `git diff --check` passed.
- [x] Core existing-path resolver rejects traversal and absolute paths and checks canonical containment; focused tests added.
- [x] Candidate lifecycle state machine enforces ordered evaluation, stage-specific rejection/inconclusive outcomes, and terminal states.
- [x] Deterministic candidate-family queue deduplicates full caller-supplied candidate fingerprint components across queued and already-popped items.
- [x] CLI optimize arguments parse explicit size units, absolute percentage-point accuracy loss, required data paths and bounded run settings; execution remains unavailable.
- [x] Core worker runner provides argument-array launch, bounded request/output, stderr/exit capture, timeout, cancellation, and Windows process-tree termination request.

## Not yet implemented

- [ ] Tauri desktop app.
- [ ] C++ ONNX Runtime worker and runtime protocol implementation (v1 JSON Schema exists).
- [ ] Quantization worker, calibration, dataset adapters.
- [ ] SQLite experiment store and artifact hashing.
- [ ] Baseline evaluator, candidate search, accuracy gates and final benchmark.
- [ ] UI, reports, installers, automated CI, real test results.

## Windows foundation verification status

Windows local verification passed with Cargo 1.99.0 found at `C:\Users\Lenovo\.cargo\bin\cargo.exe`. Elevated access was needed because Rust tools could not canonicalize the workspace path in the default sandbox. The hand-authored lockfile was accepted by all locked Cargo checks. Linux support is deferred for this release target; WSL is unavailable (`E_ACCESSDENIED`) and no Linux CI was triggered.

## Immediate next task

**Next:** Check an approved Cargo registry workflow for typed JSON protocol dependencies. If unavailable, continue with independent experiment metadata/state structures; then resume protocol conformance when dependency access is possible. Do not begin quantization before baseline correctness is demonstrated.

## Blockers / decisions pending

- Linux support is deferred by the current Windows-only release target. WSL invocation returned `E_ACCESSDENIED`; Linux verification is outside the current milestone.
- Worker protocol conformance tests need a JSON implementation/schema validator dependency, but no crates are cached locally and network access is restricted. Do not claim schema conformance until that dependency can be resolved and tests run.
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
| 2026-10-09 | Worker subprocess lifecycle implemented | Windows format, Clippy, 28 workspace tests and release build passed; process-tree fallback and protocol parsing remain limited as documented |

## Updating this file

Only mark items complete after checking the acceptance criteria in `ROADMAP.md`. Add test commands, commit/PR links and platform results to the evidence log as implementation progresses.
