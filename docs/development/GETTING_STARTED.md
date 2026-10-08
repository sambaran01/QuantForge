# Getting started (development plan)

**Current status:** The Rust workspace, CLI version command, candidate foundations, and optimize-configuration validation are implemented. Commands below require a local Rust stable toolchain; ONNX workers and the desktop app are not implemented.

## Prerequisites

- Rust stable + Cargo, CMake, C++17/20 compiler, Node.js LTS and package manager.
- Windows: MSVC toolchain and WebView2/Tauri build prerequisites.
- Linux: Tauri system WebKit/GTK development dependencies appropriate to distribution.
- Python build environment for bundling quantization worker (not required for end users).
- Locally available ONNX Runtime headers and native libraries, version pinned by the project.

## Planned commands

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cmake -S native/benchmark-worker -B build/benchmark-worker
cmake --build build/benchmark-worker --config Release
# UI after scaffolding:
# cd apps/desktop && npm ci && npm run typecheck && npm run build
```

## Setup principle

The root Cargo workspace must build without downloading models or datasets. Integration tests use small, explicitly licensed fixtures or deterministic generated fixtures. End-user packages bundle the necessary runtime dependencies. Docker may assist CI but is never part of installation instructions.

## First contribution

The workspace pins Serde, serde_json, and a test-only JSON Schema validator in `Cargo.lock`. After an approved first dependency fetch, Rust checks run offline with `--offline`. Run `cargo run -p quantforge-cli -- --version` to smoke-test the CLI. `quantforge optimize` validates arguments but reports that execution is not implemented. Linux support is deferred for the current Windows x64 release target.
