# AGENTS.md — QuantForge agent and contributor contract

Applies to the entire repository. Read `README.md`, `STATE.md`, `ROADMAP.md`, and `docs/architecture/SYSTEM.md` before changing code. Nested AGENTS.md files may add narrower instructions later.

## Mission and boundaries

Build an **offline-first native** ONNX CPU optimization workbench. The user-visible product and repo are **QuantForge**; Rust crates, binary names and commands use `quantforge` as required by tooling. Do not rename it NeuralShrink or imply it is already shipped.

## Architectural rules

1. Rust owns candidate scheduling, process supervision, validation, artifact indexing, persistence, CLI and Tauri commands.
2. C++ owns native ONNX Runtime CPU inference and timing; use a separate benchmark process for isolation.
3. A separate packaged quantization worker may use Python/ONNX tooling. Never require end users to install Python manually.
4. Communicate across worker boundaries using versioned, documented JSON messages initially. Reserve protobuf/binary IPC for measured need.
5. Benchmark **one candidate at a time** on the same machine. Candidate generation may be parallel.
6. Do not implement custom kernels, arbitrary model importers, or GPU backends in MVP without an approved ADR.
7. Keep core orchestration independent of Tauri so the CLI uses the same engine.
8. No network calls in optimization workflows; telemetry and automatic uploads are out of scope.

## Scientific correctness rules

- Baseline and candidate must use identical dataset split, preprocessing, inputs, metric, batch size and execution-provider configuration.
- Calibration and final validation datasets must be distinct. Avoid test-set leakage.
- Default size threshold is **256 MiB = 268435456 bytes**, including required external tensor data. Clearly distinguish MiB from MB.
- Default accuracy tolerance is **1 percentage point**, i.e. `baseline_accuracy - 0.01` when accuracy is in [0,1]. Never treat it as 1% relative loss.
- Only fully validated candidates can be feasible. A screening pass does not prove feasibility.
- If baseline size is over limit, continue search; if baseline accuracy is unavailable, refuse accuracy-constrained optimization with a helpful error.
- Report uncertainty and inconclusive cases; never claim statistical guarantees from point estimates.
- No fabricated benchmark numbers, model support claims, test outcomes, speedups, or implementation status.

## Workflow for every change

1. Read `STATE.md` and relevant design/test documents.
2. Make a small scoped change; update tests, schemas and docs alongside behavior.
3. Run available formatting, lint, unit and integration checks; disclose skipped checks.
4. Update `STATE.md` with **verified** progress, next action and blockers; add an ADR for significant design decisions.
5. Do not mark a roadmap milestone complete without acceptance criteria and reproducible evidence.

## Quality gates

- Rust: `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` when crates exist.
- C++: CMake build, unit tests, sanitizers where supported, warnings enabled.
- UI: typecheck, lint, tests, accessible keyboard navigation.
- Cross-platform: Windows and Linux CI builds; smoke test bundled ONNX Runtime and worker startup.
- Security: validate untrusted model/dataset paths, prevent path traversal, limit worker resources, sanitize report output, avoid shell-string execution.
- Reproducibility: hash all model artifacts and dataset manifests; pin runtime versions and record CPU/OS/thread settings.

## Agent task reporting

End each task with: **changed files**, **tests executed and results**, **known limitations**, **STATE.md update**, **next suggested step**. If blocked, describe exact missing dependency and do not fake completion.

## Reference documents

`docs/architecture/AUTOPILOT.md`, `docs/engineering/BENCHMARKING.md`, `docs/engineering/EVALUATION.md`, `docs/engineering/REPRODUCIBILITY.md`, `docs/engineering/SECURITY.md`, `docs/development/TESTING.md`, `docs/decisions/`.
