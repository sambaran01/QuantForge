# Testing strategy and acceptance gates

## Unit tests

Constraint arithmetic (MiB vs MB, percentage points), candidate lifecycle transition ordering, candidate fingerprinting, priority queue, duplicate suppression, cancellation, manifest serialization, CLI validation, path security and state transitions.

## Integration tests

- Worker subprocess request I/O, stderr capture, exit status, bounded output, timeout and cancellation.
- Typed request/response roundtrip, schema conformance, unknown-field rejection, protocol-version validation and request-ID correlation.
- Native worker operation-specific error mapping after the C++ worker is integrated.
- Known ONNX classification fixture baseline inference and top-1 evaluation.
- Dynamic/static quantization candidate generation for supported model/operator types.
- Accuracy gate: equality passes; below-threshold fails.
- Oversize candidate rejection, no-feasible-candidate report, timeout/cancellation and worker crash recovery.
- Offline operation and missing runtime dependency diagnostics.
- Windows native worker: CMake/MSVC build with warnings as errors, protocol error mapping, ONNX model metadata, float32 inference output, tensor-shape rejection, and serial benchmark report fields. Run with ctest --test-dir build/native/benchmark-worker -C Release --output-on-failure after native dependency provisioning.
- Protocol v2 typed inference: real ONNX Runtime fixtures for float32, float16, float64, int32, int64, uint8, int8, bool, symbolic batch dimensions, and multi-input/output data flow. Rust CLI integration must include a real typed multi-input classifier and verify classification metrics. CMake generates auxiliary typed fixtures in the build directory using the dependency-free fixture generator.

The current native test model is a 124-byte generated ONNX Identity graph. It verifies runtime loading and data flow, not support for a production classification model or dataset.

## Benchmark regression

Run repeated measurements on designated hardware and preserve raw samples. CI can test protocol and basic inference but should not enforce tight speedup thresholds on shared runners. Performance regressions require controlled hardware, repeated runs and explicit statistical interpretation.

## Release validation

- Windows x64 clean-machine installer smoke test.
- Linux x86-64 AppImage / `.deb` smoke test on supported distributions.
- All bundled worker executables and shared libraries load offline.
- Exported ONNX model reloads and passes validation with its external data.
- Manifest contains hashes and hardware/runtime metadata.
- UI supports keyboard interaction and reports errors accessibly.

## Evidence policy

Tests are not considered passing until executed; include exact commands, environment and outcomes in PRs and `STATE.md`.
