# DEMO.md — QuantForge demonstration script

**Status:** Planned demo; commands below describe intended CLI, not implemented commands.

## Demo objective

Show a local ONNX classifier being optimized under: **256 MiB max artifact size**, **1 percentage point max top-1 accuracy loss**, **minimum median CPU inference latency**.

## Prerequisites

- Supported ONNX classification model with known input/output shapes.
- Labeled held-out validation data and a distinct calibration split.
- Explicit preprocessing configuration and matching labels.
- QuantForge build with bundled workers and ONNX Runtime.
- CPU-only computer; disconnect network during demo to demonstrate offline behavior.

## Planned CLI demo (not runnable yet)

```bash
quantforge baseline   --model fixtures/classifier.onnx   --dataset fixtures/validation/manifest.json   --preprocess fixtures/preprocess.json   --metric top1-accuracy   --output runs/demo-baseline

quantforge optimize   --model fixtures/classifier.onnx   --calibration fixtures/calibration/manifest.json   --validation fixtures/validation/manifest.json   --preprocess fixtures/preprocess.json   --metric top1-accuracy   --max-size 256MiB   --max-accuracy-loss 1pp   --objective p50-latency   --max-candidates 40   --time-budget 30m   --seed 42   --output runs/demo-optimization
```

## Demo flow (5–7 minutes)

1. Open desktop UI and import model; show model metadata and compatibility checks.
2. Select dataset/preprocessing and display baseline accuracy, artifact size and CPU latency.
3. Set constraints and start Autopilot; show candidate status and rejection reasons.
4. Inspect accuracy-vs-latency scatter and feasible frontier.
5. Select fastest feasible result; inspect latency distribution and model-size reduction.
6. Export `optimized.onnx`, `manifest.json`, `results.json`, and `report.html`.
7. Rerun on same hardware and discuss measurement variability and limitations.

## Honest fallback scenarios

- If no candidate passes: show infeasibility report; do not force a winner.
- If baseline cannot be evaluated: stop with a missing-input/metric error.
- If performance improvement is not statistically convincing: report a tie or inconclusive comparison.

## Demo evidence checklist

- [ ] Publicly redistributable model/dataset or documented download instructions.
- [ ] Real recorded CPU, OS, ONNX Runtime version, input batch size, and thread settings.
- [ ] Model and dataset hashes, calibration seed and quantization settings.
- [ ] Repeat benchmark rounds and raw measurements.
- [ ] No synthetic results presented as actual measured outcomes.
