# Worker protocol v1

Use newline-delimited JSON (NDJSON) over stdin/stdout for control and results; stderr is diagnostic only. Workers never print unstructured progress to stdout. Requests contain `protocol_version`, `request_id`, `operation`, `inputs`, `settings`, `limits` and `output_dir`. Responses contain `protocol_version`, `request_id`, `status`, `result` or structured `error`, plus duration. Treat paths as untrusted and constrain them to authorized run directories.

The Rust protocol types in `quantforge-core::protocol` serialize and parse NDJSON request and response messages. They require `protocol_version: 1`, reject unknown fields, check required string values and timeout/duration ranges, and verify response request IDs against the originating request. The v1 JSON Schema is maintained at [`schemas/worker-protocol-v1.schema.json`](../../schemas/worker-protocol-v1.schema.json); tests validate serialized requests and each response status against it. Workers must still validate paths and operation-specific settings.

## Example request

```json
{"protocol_version":1,"request_id":"req-001","operation":"benchmark","inputs":{"model_path":"artifacts/model.onnx","input_manifest":"inputs.json"},"settings":{"execution_provider":"CPUExecutionProvider","intra_op_threads":4,"warmup_runs":50,"rounds":5},"limits":{"timeout_seconds":300},"output_dir":"runs/exp1/bench"}
```

## Example response (illustrative shape only)

```json
{"protocol_version":1,"request_id":"req-001","status":"ok","result":{"measurements_path":"runs/exp1/bench/measurements.json","runtime_metadata_path":"runs/exp1/bench/environment.json"}}
```

## Error model

Stable categories: `INVALID_INPUT`, `UNSUPPORTED_MODEL`, `UNSUPPORTED_OPERATOR`, `RUNTIME_UNAVAILABLE`, `TIMEOUT`, `CANCELLED`, `RESOURCE_LIMIT`, `INTERNAL_ERROR`. Include safe human-readable messages and machine-readable details. Never expose secrets or raw dataset rows in logs.

## Cancellation and durability

Rust owns cancellation tokens and terminates worker processes on timeout/cancel. On Windows it requests process-tree termination through the absolute System32 `taskkill.exe` path, then falls back to terminating the direct child if that request fails. Request and captured output sizes are bounded. Writes go to temporary files followed by atomic rename where supported. Protocol mismatches fail clearly; never silently reinterpret fields. Typed JSON serialization and schema conformance are implemented; worker-specific path and operation validation remain worker responsibilities.
