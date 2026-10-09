# Worker protocol v1

Use newline-delimited JSON (NDJSON) over stdin/stdout for control and results; stderr is diagnostic only. Workers never print unstructured progress to stdout. Requests contain `protocol_version`, `request_id`, `operation`, `inputs`, `settings`, `limits` and `output_dir`. Responses contain `protocol_version`, `request_id`, `status`, `result` or structured `error`, plus duration. Treat paths as untrusted and constrain them to authorized run directories.

The Rust protocol types in `quantforge-core::protocol` serialize and parse NDJSON request and response messages. `run_protocol_worker` supervises one worker process, requires exactly one response line and a successful process exit, parses structured errors and checks request-ID correlation. The C++ worker rejects unknown top-level request fields, duplicate JSON keys, invalid versions, invalid operations and malformed input tensors. The v1 JSON Schema is maintained at [`schemas/worker-protocol-v1.schema.json`](../../schemas/worker-protocol-v1.schema.json); Rust tests validate messages against it.

The Windows x64 C++ worker supports `inspect`, `infer`, `benchmark`, `evaluate_top1`, and `benchmark_file`. `inspect` loads the model with CPUExecutionProvider and reports input/output names, tensor types, shapes and runtime version. `infer` accepts named float32 input tensors and returns finite float32 outputs; `benchmark` accepts the same tensors and reports serial sample distributions, P50/P95/P99, throughput and model-load duration. File-backed evaluation and benchmarking consume little-endian float32 single-sample tensors, using the supplied `sample_shape` (including leading batch dimension 1), and require exactly one float32 input and classifier output shaped `[1,classes]` with at least two classes. Evaluation returns argmax labels and runtime metadata; Rust owns labels, dataset parsing, preprocessing, hashing, and accuracy calculation. Session initialization and tensor preparation are outside timed inference calls. The native file adapter caps samples at 100,000 and tensor files at 512 MiB, and verifies exact file length and finite values. The Rust manifest-backed tensor preparation helper currently accepts only already-preprocessed single-input float32 samples; generic preprocessing execution, operator profiling, and process memory measurements are not implemented.

The Python quantization worker implements `quantize_dynamic` for dynamic signed INT8 weights using the pinned ONNX Runtime quantization API. Inputs contain a model path and expected SHA-256; settings select operator types, excluded node names, per-channel mode, and reduced range. It rejects source files over 16 GiB, models with external tensor data, and results with no emitted integer operator. It validates the saved ONNX graph, initializes it on CPUExecutionProvider, atomically writes `quantized.onnx` into an existing per-run output directory, and returns the artifact SHA-256 and size for independent Rust verification. The Rust `quantization::run_dynamic_quantization` supervisor checks request/response correlation, source identity, output containment, returned metadata and output bytes. A Windows packaging script embeds the CPython runtime and hash-locked ONNX dependencies; static calibration and Autopilot invocation are not implemented yet.

## Example request

```json
{"protocol_version":1,"request_id":"req-001","operation":"benchmark","inputs":{"model_path":"artifacts/model.onnx","tensors":{"input":{"shape":[1,3],"data":[0.1,0.2,0.3]}}},"settings":{"intra_op_threads":1,"warmup_runs":50,"rounds":5,"runs_per_round":100},"limits":{"timeout_seconds":300},"output_dir":"runs/exp1/bench"}
```

## Example response (illustrative shape only)

```json
{"protocol_version":1,"request_id":"req-001","status":"ok","result":{"execution_provider":"CPUExecutionProvider","runtime_version":"<pinned-runtime-version>","sample_count":500,"load_duration_ms":"<measured-value>","p50_latency_ms":"<measured-value>","p95_latency_ms":"<measured-value>","p99_latency_ms":"<measured-value>","throughput_items_per_second":"<measured-value>","round_latencies_ms":"<raw-measurements>"}}
```

The response above documents field shape with symbolic values, not measured results. Worker output contains numeric values for all duration and throughput fields and an array for raw round samples.

## Error model

Stable categories: `INVALID_INPUT`, `UNSUPPORTED_MODEL`, `UNSUPPORTED_OPERATOR`, `RUNTIME_UNAVAILABLE`, `TIMEOUT`, `CANCELLED`, `RESOURCE_LIMIT`, `INTERNAL_ERROR`. Include safe human-readable messages and machine-readable details. Never expose secrets or raw dataset rows in logs.

## Cancellation and durability

Rust owns cancellation tokens and terminates worker processes on timeout/cancel. On Windows it requests process-tree termination through the absolute System32 `taskkill.exe` path, then falls back to terminating the direct child if that request fails. Request and captured output sizes are bounded. Writes go to temporary files followed by atomic rename where supported. Protocol mismatches fail clearly; never silently reinterpret fields. Typed JSON serialization and schema conformance are implemented; worker-specific path and operation validation remain worker responsibilities.
