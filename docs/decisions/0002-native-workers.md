# ADR 0002 — Native desktop and isolated workers

**Status:** Proposed  
**Date:** 2026-10-09

## Context

QuantForge needs cross-platform desktop UX, reliable native ONNX Runtime inference, safe cancellation and repeatable CPU benchmarks without requiring Docker.

## Proposed decision

Use Tauri + React UI, Rust orchestration and CLI, C++ ONNX Runtime benchmark subprocess, and packaged quantization subprocess using ONNX tooling. Versioned NDJSON protocol initially.

## Alternatives

C++/Qt monolith (simpler single-language native integration but more UI coupling); Rust-only FFI (fewer worker binaries but weaker crash isolation); container-only distribution (poor fit for ordinary desktop users).

## Consequences

Multiple toolchains and packaging complexity; stronger isolation and ability to test benchmark and quantization components separately. Validate through an M0/M1 spike before accepting.
