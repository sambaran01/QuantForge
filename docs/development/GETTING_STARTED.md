# Getting started

QuantForge's supported source-build and release target is Windows 10/11 x64. The repository can be cloned and its Rust, frontend, Python, and native dependencies restored from the tracked manifests; first-time dependency acquisition requires network access. Once provisioned, the documented Rust checks run in locked offline mode.

## Project map

- `crates/` — Rust core orchestration, Autopilot, persistence, and CLI.
- `xtask/` — repository build, test, packaging, and prerequisite commands.
- `native/benchmark-worker/` — C++20 CPU inference, timing, profiling, and CTest suite.
- `workers/quantization/` — Python dataset and quantization worker, requirements, and tests.
- `apps/desktop/` — React/TypeScript frontend and Tauri backend under `src-tauri/`.
- `schemas/` — versioned worker and dataset contracts.
- `scripts/` — pinned native dependency provisioning and Windows release scripts.
- `benchmarks/` — immutable reports, results, methodology, and screenshots. Large source datasets and model files are not generally included.

## First-time setup

Follow the dependency acquisition commands in the root [README](../../README.md#first-time-source-setup). In brief, fetch both Cargo lockfiles, provision the hash-verified ONNX Runtime SDK, create `build/quantization-build-env` from 64-bit Python 3.12 and install the hash-pinned `workers/quantization/requirements.txt`, then run `npm ci` in `apps/desktop/`.

Run `cargo xtask doctor` from the repository root to see which Windows build tools it can discover. It reports prerequisites; it does not install them. The native worker requires the Visual Studio 2022 x64 C++ toolchain and the Visual Studio 17 2022 CMake generator.

## Test and build

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo xtask test
```

`cargo xtask test` builds the native and packaged Python workers before CLI integration tests, builds the React assets and release CLI needed by Tauri tests, then runs root Rust, desktop Rust, frontend, CTest, and Python suites. Use `cargo xtask build cli` when you need the CLI and workers without running the test suites. Individual commands and acceptance scope are described in [TESTING.md](TESTING.md).

## Run the CLI and inspect a fixture

```powershell
$cli = (Resolve-Path .\target\release\quantforge.exe).Path
$worker = (Resolve-Path .\build\native\benchmark-worker\Release\quantforge-benchmark-worker.exe).Path
& $cli --help
& $cli inspect --model .\native\benchmark-worker\tests\fixtures\tiny-classifier-1x3.onnx --worker $worker --json
```

The tracked fixture is small and suitable for import/inspection smoke tests. It is not paired with a released sample dataset, so it does not make a reproducible optimization example by itself. For evaluation or Autopilot, supply a compatible ONNX model and dataset with explicit input/output contracts, preprocessing, and disjoint calibration and validation data. See [CLI workflows](../product/CLI.md) and the dataset guides.

## Run the desktop app

Build the CLI and workers first if you have not already run `cargo xtask test`, then start the native Tauri development app (not only the Vite server):

```powershell
cargo xtask build cli
Push-Location apps\desktop
npm run tauri -- dev
Pop-Location
```

For frontend-only work, `npm run dev` starts Vite without the native application shell. Frontend checks are `npm run lint`, `npm run typecheck`, `npm test`, and `npm run build` from `apps/desktop/`.

## Debug worker and release issues

- Run `cargo xtask doctor` to check Cargo, CMake, MSVC, Python, npm, ONNX Runtime provisioning, and Node discovery.
- For CLI worker discovery, pass `--worker <path-to-quantforge-benchmark-worker.exe>` to supported commands or use the documented `QUANTFORGE_BENCHMARK_WORKER` override. Native worker diagnostics are emitted to stderr; the structured protocol is documented in [WORKER_PROTOCOL.md](../architecture/WORKER_PROTOCOL.md).
- Run `ctest --test-dir build/native/benchmark-worker -C Release --output-on-failure` to isolate native tests after provisioning and building the C++ worker.
- Run `python -m unittest discover -s workers/quantization/tests -v` with `build/quantization-build-env/Scripts` active on `PATH` to isolate Python worker tests.
- Build and verify the portable Windows package with `cargo xtask package` and `cargo xtask verify`. Packaging requires a clean source tree; details are in [PACKAGING.md](../release/PACKAGING.md).

## Contributing

Read [CONTRIBUTING.md](../../CONTRIBUTING.md), `AGENTS.md`, and `STATE.md` before making changes. Keep behavior changes small, preserve worker protocol contracts, add regression coverage, and record only verification that actually ran. Benchmark changes need reproducible input hashes and environment metadata; do not alter existing measurements to make a run appear better.
