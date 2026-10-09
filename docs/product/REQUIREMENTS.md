# Product requirements (v1)

## Audience
ML students, inference engineers, and edge-AI developers running ONNX classification models on CPU-only Windows/Linux machines.

## Functional requirements

- Import and validate ONNX model and required external tensor data.
- Require explicit task, input mapping, preprocessing, label mapping and metric.
- Evaluate a reproducible FP32 baseline against held-out labeled data.
- Generate supported graph-optimization and dynamic/static INT8 candidates.
- Explore selective quantization where supported and worth the cost.
- Enforce hard size and accuracy constraints before ranking latency.
- Record every candidate's status, errors, settings, and artifact hashes.
- Provide GUI and CLI over the same Rust core; export reports and artifacts.
- Operate without an internet connection after installation.

## Nonfunctional requirements

- No hidden uploads or telemetry.
- Worker process isolation, bounded resources and cancellation.
- Identical validation pipeline across baseline and variants.
- Explicitly versioned schema, reproducible experiment manifests and clear failure states.
- Windows x64 and Linux x86-64 are first targets.

## Supported scope / exclusions

v1: ONNX classification, CPUExecutionProvider, supported static shapes or explicitly supported dynamic shapes, top-1 accuracy. Future: detection, NLP-specific metrics, LLMs, GPUs and custom kernels.

## Default objective

Minimize median steady-state latency subject to artifact bytes <= 268435456 and candidate top-1 accuracy >= baseline top-1 accuracy - 0.01. A user may override the constraints. If no feasible candidate exists, return a detailed infeasibility report.

## User experience

Always distinguish **unsupported**, **invalid**, **failed**, **screened out**, **inconclusive**, **feasible**, and **selected**. Never suggest that a model is deployable merely because quantization succeeded.
