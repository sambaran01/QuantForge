# Getting started (development plan)

**Current status:** The Rust workspace, CLI foundations, typed worker protocol, and Windows x64 ONNX Runtime C++ worker are implemented. Native operations inspect models, run bounded float32 inference and collect serial benchmark samples. Dataset evaluation, quantization, optimization execution and desktop packaging remain in progress.

## Prerequisites

- Rust stable + Cargo, CMake 3.21+, MSVC 2022 x64, Node.js LTS and package manager.
- Windows: WebView2/Tauri build prerequisites are only needed once the desktop app is added.
- Linux: Tauri system WebKit/GTK development dependencies appropriate to distribution.
- Python build environment for bundling quantization worker (not required for end users).
- Run `scripts/Provision-WindowsNative.ps1` to retrieve and checksum the pinned ONNX Runtime 1.30.0 CPU SDK. The worker vendors nlohmann/json 3.12.0 under its MIT license.

## Planned commands

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
pwsh -File scripts/Provision-WindowsNative.ps1
cmake -S native/benchmark-worker -B build/native/benchmark-worker -G "Visual Studio 17 2022" -A x64
cmake --build build/native/benchmark-worker --config Release
ctest --test-dir build/native/benchmark-worker -C Release --output-on-failure
# UI after scaffolding:
# cd apps/desktop && npm ci && npm run typecheck && npm run build
```

## Setup principle

The root Cargo workspace must build without downloading models or datasets. Integration tests use small, explicitly licensed fixtures or deterministic generated fixtures. End-user packages bundle the necessary runtime dependencies. Docker may assist CI but is never part of installation instructions.

## First contribution

The workspace pins its Rust dependencies in `Cargo.lock`. After dependencies are available, Rust checks run offline with `--offline`. Run `cargo run -p quantforge-cli -- --version` to smoke-test the CLI. `quantforge optimize` validates arguments but reports that optimization execution is not implemented. Linux support is deferred for the current Windows x64 release target.
