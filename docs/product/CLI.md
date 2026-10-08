# CLI configuration (partial implementation)

Executable: `quantforge` (Windows `quantforge.exe`). All commands are offline by default.

The `--version` and help commands work. The `optimize` command currently parses and validates its required configuration, then exits with an explicit message because the optimization engine is not connected. It does not open the supplied files or claim to run an experiment.

```text
quantforge --version
quantforge inspect --model model.onnx --json
quantforge baseline --model model.onnx --dataset validation.json --preprocess preprocess.json --metric top1-accuracy --output runs/base
quantforge optimize --model model.onnx --calibration calibration.json --validation validation.json --preprocess preprocess.json --metric top1-accuracy --max-size 256MiB --max-accuracy-loss 1pp --objective p50-latency --max-candidates 40 --time-budget 30m --seed 42 --output runs/exp1
quantforge report --run runs/exp1 --format html
```

## Semantics

- `256MiB` = 268435456 bytes; supported explicit size units are B, KiB, and MiB. Decimal MB is rejected.
- `1pp` = absolute accuracy fraction 0.01, not relative 1%. Accuracy loss accepts percentage-point values such as `1pp` and `0.5pp`.
- `--objective p50-latency` measures CPU steady-state inference under a recorded workload.
- Calibration and validation manifests must refer to non-overlapping samples.
- `--json` output must use a versioned machine-readable schema.

## Exit codes (current subset)

`0` help/version; `1` a valid optimize configuration where execution is not yet implemented; `2` invalid arguments/configuration. Other planned result codes remain undefined until the corresponding behavior exists and is tested.

## Output contract

`manifest.json`, `results.json`, `report.html`, `artifacts/optimized.onnx` when feasible, and optional raw benchmark CSV/JSON. External tensor files must be exported alongside the model when required.
