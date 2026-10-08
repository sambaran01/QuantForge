# Getting started (development plan)

**Current status:** The M0.1 Rust workspace and CLI version command are scaffolded. Commands below require a local Rust stable toolchain; the ONNX workers and desktop app are not implemented.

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

M0.1 has no third-party Rust dependencies yet. The workspace lockfile records the three local crates. Run `cargo run -p quantforge-cli -- --version` to smoke-test the CLI after installing Rust. CI runs formatting, Clippy, tests, and release builds on Windows and Linux.
