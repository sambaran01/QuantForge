# Getting started (development plan)

**Current status:** The Windows x64 Rust CLI runs baseline evaluation and serial CPU benchmarking, static QDQ and dynamic INT8 candidate generation, candidate constraints/comparison, persisted experiments, and deterministic Autopilot searches. Dataset support includes the pinned UCI Optdigits adapter and a narrow manifest-backed single-input float32 adapter with shared `Scale` preprocessing. An initial Tauri + React desktop scaffold is present and its frontend, Rust backend, and Windows release build have passed local checks. An NSIS installer was generated, but its silent installation could not be tested because Windows failed to start the installer with an “Illegal System DLL Relocation” error. Installed worker discovery, interactive workflows, and clean-machine behavior remain unverified.

## Prerequisites

- Windows 10/11 x64, Rust stable + Cargo (MSVC target), CMake 3.21+, Visual Studio 2022 C++ x64 tools, Node.js and npm for the planned desktop app.
- WebView2 runtime and Tauri build prerequisites are required for the desktop application.
- Python build environment for bundling quantization worker (not required for end users).
- Run `scripts/Provision-WindowsNative.ps1` to retrieve and checksum the pinned ONNX Runtime 1.30.0 CPU SDK. The worker vendors nlohmann/json 3.12.0 under its MIT license.

## Planned commands

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked --offline
cargo build --workspace --release --locked --offline
.\scripts\Provision-WindowsNative.ps1
cmake -S native/benchmark-worker -B build/native/benchmark-worker -G "Visual Studio 17 2022" -A x64
cmake --build build/native/benchmark-worker --config Release
ctest --test-dir build/native/benchmark-worker -C Release --output-on-failure
```

## Setup principle

The root Cargo workspace must build without downloading models or datasets. Integration tests use small, explicitly licensed fixtures or deterministic generated fixtures. End-user packages bundle the necessary runtime dependencies. Windows is the active development and release target; Linux verification and packaging are deferred. Docker and WSL are not part of the workflow.

## First contribution

The workspace pins its Rust dependencies in `Cargo.lock`; Rust verification runs offline. `cargo run -p quantforge-cli -- --version` smoke-tests the CLI. See [CLI usage](../product/CLI.md) for real `optimize`, `autopilot`, `evaluate tensors`, and `compare` workflows. Linux support is deferred for the current Windows x64 release target.
