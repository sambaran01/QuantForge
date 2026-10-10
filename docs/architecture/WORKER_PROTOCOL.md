# Worker protocols v1 and v2

Use newline-delimited JSON (NDJSON) over stdin/stdout for control and results; stderr is diagnostic only. Workers never print unstructured progress to stdout. Requests contain `protocol_version`, `request_id`, `operation`, `inputs`, `settings`, `limits` and `output_dir`. Responses contain `protocol_version`, `request_id`, `status`, `result` or structured `error`, plus duration. Treat paths as untrusted and constrain them to authorized run directories.

The Rust protocol types in `quantforge-core::protocol` serialize and parse NDJSON request and response messages. `run_protocol_worker` supervises one worker process, requires exactly one response line and a successful process exit, parses structured errors and checks request-ID and protocol-version correlation. Existing workers and operations remain on v1. The C++ worker additionally accepts v2 for the isolated `typed_infer` operation. The schemas are maintained at [`schemas/worker-protocol-v1.schema.json`](../../schemas/worker-protocol-v1.schema.json) and [`schemas/worker-protocol-v2.schema.json`](../../schemas/worker-protocol-v2.schema.json); Rust tests validate messages against both.

The Windows x64 C++ worker supports `inspect`, `infer`, `benchmark`, `evaluate_top1`, `benchmark_file`, and v2 `typed_infer`. `typed_infer` accepts multiple named tensors in model metadata order, with float32/float16/float64/int32/int64/uint8/int8/bool data, validates dtype/rank/static dimensions, allows runtime-resolved dimensions, and returns each tensor output with its name/dtype/shape/data. Requests and returned outputs are bounded; unsupported ONNX tensor types fail explicitly. The Rust `TensorContractV2` records tensor layouts and sources plus selectable raw, score, binary, or class-index interpretation. `quantforge infer --model PATH --payload JSON` and the Models screen invoke this path. Optional labels enable Rust top-1, top-k, binary-threshold, or class-index evaluation on the supplied inference batch.

The legacy v1 `infer`, `benchmark`, `evaluate_top1`, and `benchmark_file` paths remain unchanged. In particular, the manifest-backed persisted dataset/Autopilot path still accepts one already-preprocessed float32 tensor per sample and one float32 score output; v2 typed inference is not yet connected to custom CSV/Parquet/NPY/NPZ dataset preparation or Autopilot persistence. Python quantization remains on v1 because typed inference does not require quantization-worker calls. Session initialization and tensor preparation are outside timed inference calls. The legacy native file adapter caps samples at 100,000 and tensor files at 512 MiB.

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

## Typed inference v2 example

```json
{"protocol_version":2,"request_id":"typed-001","operation":"typed_infer","inputs":{"model_path":"model.onnx","tensors":[{"name":"features","element_type":"float32","shape":[1,3],"layout":"nc","data":[0.1,0.2,0.3]},{"name":"token_ids","element_type":"int64","shape":[1,1],"layout":"explicit","data":[7]}]},"settings":{},"limits":{"timeout_seconds":30},"output_dir":"runs/typed"}
```

The tensor list must match ONNX input metadata order and provide every named input exactly once. Each entry carries its name, concrete positive runtime shape, dtype, layout label, and row-major values. Rust validates the payload against `TensorContractV2`; the native worker independently validates it against the loaded ONNX session. Layout is descriptive metadata for this version; values must already be arranged in that layout. Protocol v2 supports `typed_infer` and `typed_benchmark`; all existing operations continue to use v1. Typed benchmark settings require warmup count, independent rounds, runs per round, intra-op threads, and graph optimization level. One native session is reused for all typed warmup/timed runs, and raw latencies are returned per round. The worker caps each tensor at 1 Mi elements, returned output tensors at 50 Ki elements, and the NDJSON request at 4 MiB.

## Error model

Stable categories: `INVALID_INPUT`, `UNSUPPORTED_MODEL`, `UNSUPPORTED_OPERATOR`, `RUNTIME_UNAVAILABLE`, `TIMEOUT`, `CANCELLED`, `RESOURCE_LIMIT`, `INTERNAL_ERROR`. Include safe human-readable messages and machine-readable details. Never expose secrets or raw dataset rows in logs.

## Cancellation and durability

Rust owns cancellation tokens and terminates worker processes on timeout/cancel. On Windows it requests process-tree termination through the absolute System32 `taskkill.exe` path, then falls back to terminating the direct child if that request fails. Request and captured output sizes are bounded. Writes go to temporary files followed by atomic rename where supported. Protocol mismatches fail clearly; never silently reinterpret fields. Typed JSON serialization and schema conformance are implemented; worker-specific path and operation validation remain worker responsibilities.
