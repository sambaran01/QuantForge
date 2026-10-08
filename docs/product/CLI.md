# CLI configuration (partial implementation)

Executable: `quantforge` (Windows `quantforge.exe`). All commands are offline by default.

The `--version` and help commands work. The Windows `inspect` command launches the native C++ worker, loads an ONNX model with the CPU provider and reports its input/output metadata. It accepts `--worker PATH` for development and emits JSON with `--json`. The `optimize` command currently parses and validates its required configuration, then exits with an explicit message because the optimization engine is not connected.

```text
quantforge --version
quantforge inspect --model model.onnx [--worker path] [--json]
quantforge baseline --model model.onnx --dataset validation.json --preprocess preprocess.json --metric top1-accuracy --output runs/base
quantforge optimize --model model.onnx --calibration calibration.json --validation validation.json --preprocess preprocess.json --metric top1-accuracy --max-size 256MiB --max-accuracy-loss 1pp --objective p50-latency --max-candidates 40 --time-budget 30m --seed 42 --output runs/exp1
quantforge report --run runs/exp1 --format html
```

On Windows, `inspect` runs the adjacent `quantforge-benchmark-worker.exe` or a path supplied with `--worker` (also configurable through `QUANTFORGE_BENCHMARK_WORKER`). It loads the ONNX model with ONNX Runtime CPU and reports names, tensor types, shapes and runtime version. `--json` prints the complete versioned worker response; otherwise the CLI prints a short readable summary. The current CLI does not yet expose inference or benchmark options.

## Semantics

- `256MiB` = 268435456 bytes; supported explicit size units are B, KiB, and MiB. Decimal MB is rejected.
- `1pp` = absolute accuracy fraction 0.01, not relative 1%. Accuracy loss accepts percentage-point values such as `1pp` and `0.5pp`.
- `--objective p50-latency` measures CPU steady-state inference under a recorded workload.
- Calibration and validation manifests must refer to non-overlapping samples.
- `--json` output must use a versioned machine-readable schema.

## Exit codes (current subset)

`0` help/version/inspect success; `1` a valid optimize configuration where execution is not yet implemented; `2` invalid arguments/configuration; `3` native worker or model inspection failure. Other planned result codes remain undefined until the corresponding behavior exists and is tested.

## Output contract

`manifest.json`, `results.json`, `report.html`, `artifacts/optimized.onnx` when feasible, and optional raw benchmark CSV/JSON. External tensor files must be exported alongside the model when required.
