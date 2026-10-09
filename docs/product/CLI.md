# CLI configuration (partial implementation)

Executable: `quantforge` (Windows `quantforge.exe`). Commands are offline by default.

The version and help commands work. `inspect` reports ONNX metadata through the native C++ worker. `baseline` runs a supported UCI Optdigits top-1 evaluation. `optimize` runs a production pipeline for the pinned UCI adapter with baseline evaluation/benchmark, selected static QDQ and/or dynamic INT8 candidates, candidate evaluation/benchmark on the same held-out rows, constraints, SQLite lifecycle/snapshots, finalist remeasurement for ties, and report export. Unsupported dynamic models remain explicit candidate outcomes and do not abort other candidates. `compare` reloads persisted snapshots and applies the experiment constraints. General dataset adapters are not implemented.

`evaluate candidate` runs a candidate through the same UCI held-out test rows and preprocessing pinned by `--baseline-model`. It writes `candidate-evaluation.json` with accuracy, candidate/model and dataset hashes, complete ONNX plus external tensor-data byte accounting, and CPU benchmark details. It does not compare against baseline accuracy, check a size constraint, or declare the candidate feasible.

`recover --output DIR` explicitly transitions every queued/running experiment in `DIR/experiments.sqlite` to failed and appends an event with reason `process_interrupted`. It does not resume experiments or infer whether a worker completed an artifact write. The command is idempotent once no incomplete rows remain; it requires an existing journal and does not create one.

`gc --output DIR` removes indexed artifacts with no experiment references and digest-named filesystem objects absent from SQLite. Unindexed objects must be at least 24 hours old by default (`--minimum-age-hours 0..8760`) to avoid racing recent ingestion; an immediate SQLite write transaction protects the live index while the filesystem sweep runs. Malformed names, symlinks, directories, and temporary incoming files are preserved.

```text
quantforge --version
quantforge inspect --model model.onnx [--worker path] [--json]
quantforge baseline --model mnist-12.onnx --dataset optdigits.tes --preprocess docs/datasets/uci-optdigits8-to-mnist28-v1.json --output runs/base [--worker path] [--json]
quantforge evaluate candidate --model candidate.onnx --baseline-model mnist-12.onnx --dataset optdigits.tes --preprocess docs/datasets/uci-optdigits8-to-mnist28-v1.json --output runs/candidate [--worker path] [--json]
quantforge compare --output runs/experiment --experiment experiment-id [--json]
quantforge recover --output runs/base [--json]
quantforge gc --output runs/base [--minimum-age-hours 24] [--json]
quantforge quantize dynamic --model model.onnx --output runs/dynamic-int8 [--worker path] [--per-channel] [--reduce-range] [--op-type MatMul] [--exclude-node node-name] [--json]
quantforge optimize --model model.onnx --dataset heldout.csv --calibration calibration.json --validation validation.json --preprocess preprocess.json --metric top1-accuracy --candidates baseline,static-int8,dynamic-int8 --max-size 256MiB --max-accuracy-loss 1pp --objective p50-latency --max-candidates 40 --time-budget 30m --candidate-timeout 10m --thread-counts 1,2,4 --seed 42 --output runs/exp1
quantforge autopilot --model model.onnx --dataset heldout.csv --calibration calibration.json --validation validation.json --preprocess preprocess.json --metric top1-accuracy --max-size 256MiB --max-accuracy-loss 1pp --max-candidates 40 --time-budget 30m --candidate-timeout 10m --thread-counts 1,2,4 --graph-optimization-level extended --seed 42 --output runs/auto1
quantforge report --run runs/exp1 --format html
```

On Windows, `inspect` and `baseline` run adjacent `quantforge-benchmark-worker.exe`, `--worker PATH`, or `QUANTFORGE_BENCHMARK_WORKER`. The baseline adapter accepts UCI `optdigits.tes`: exactly 64 comma-separated pixel integers in [0,16], followed by a label in [0,9] per row. It divides pixels by 16 and resizes row-major 8x8 data to 28x28 with half-pixel bilinear interpolation and edge clamping. The worker requires one float32 `[1,1,28,28]` input and one float32 `[1,10]` output. The adapter accepts only the model SHA-256 pinned in its preprocessing specification; other model files are rejected. Reports contain dataset, preprocessing, and model SHA-256 values, correctness counts, runtime version, ONNX file bytes, complete external-data accounting for the pinned single-file model, CPU metadata, and a repeated latency benchmark (50 warm-ups, five rounds of 100 inferences, one intra-op thread). This is cross-domain evaluation data and is not the ONNX Zoo model's MNIST score. `--json` prints the report; otherwise a short summary is shown.

## Semantics

- `256MiB` = 268435456 bytes; supported explicit size units are B, KiB, and MiB. Decimal MB is rejected.
- `1pp` = absolute accuracy fraction 0.01, not relative 1%. Accuracy loss accepts percentage-point values such as `1pp` and `0.5pp`.
- `--objective p50-latency` measures CPU steady-state inference under a recorded workload.
- `--thread-counts LIST` serially measures each requested positive thread count for baseline and every valid candidate, sorted into deterministic order. Each model/runtime configuration is persisted as a separate candidate record and ranked using its own measured accuracy and latency. Counts above detected logical processors are rejected before model access; `--max-candidates` bounds the resulting configurations. Autopilot defaults to thread counts 1, `min(physical cores, 4)`, and `min(logical processors, 8)`, with duplicates removed; use this option to choose a different list. `optimize` defaults to one thread.
- `--intra-op-threads COUNT` is a compatibility option for a single thread count. Do not combine it with `--thread-counts`.
- `--graph-optimization-level LEVEL` accepts one ONNX Runtime 1.30.0 session level as a compatibility option. `--graph-optimization-levels LIST` accepts a comma-separated subset of `disable,basic,extended,all`, canonicalizes it into that order, rejects duplicates, and creates a separate candidate for every requested graph level and thread count. Autopilot defaults to searching all four levels; `optimize` defaults to `disable`. Baseline and quantized candidates use identical runtime settings in evaluation and timed sessions. Every configuration is persisted and compared independently. The candidate budget includes the full configuration grid. `GetAvailableProviders()` is recorded; the evaluator continues to use CPUExecutionProvider.
- Calibration and validation manifests must refer to non-overlapping samples.
- `optimize` currently supports only `top1-accuracy` on the pinned UCI Optdigits adapter and the baseline, static QDQ, and dynamic INT8 families. `autopilot` runs the same production pipeline with deterministic family/thread/graph-level ordering, persisted as `autopilot-v1`; it does not create a separate inference path. A feasible candidate is not automatically an improvement; the measured baseline may win. `--candidate-timeout` bounds each candidate worker stage (default 10 minutes); `--time-budget` bounds the whole experiment (default 30 minutes). The experiment deadline is enforced while worker calls are blocked. On Windows, Ctrl+C requests cancellation and the active worker process tree is terminated. Completed candidate evidence is retained. The journal uses its existing `cancelled` terminal state for user cancellation and experiment-budget expiry; `optimization.json` distinguishes `cancelled` from `timed_out`. Candidate snapshots use `timed_out` for candidate deadlines. Provider selection is not implemented; only CPUExecutionProvider is used.
- `workers/quantization/tests/fixtures/dynamic-classifier.onnx` is a small supported MatMul fixture with a matching preprocessing specification. It can be used with `--candidates baseline,dynamic-int8` and the existing held-out Optdigits CSV/manifest to exercise successful dynamic candidate inference and comparison. Fixture results are not performance claims.

## Exit codes (current subset)

`0` help/version/inspect/baseline/quantize/optimize/compare success; `2` invalid arguments/configuration; `3` worker, evaluation or persistence failure/infeasible run; `4` optimize cancellation or experiment time-budget expiry. Other planned result codes remain undefined until corresponding behavior exists and is tested.

## Output contract

Baseline output: `baseline.json`, `experiments.sqlite`, and `artifacts/<first-two-digest-hex>/<sha256>` for the source model and report. Dataset content is fingerprinted but not copied into the artifact store. Dynamic quantization output: `quantized.onnx` and `quantization.json` in a fresh per-run output directory. The Windows worker can be built with `workers/quantization/build_worker.ps1`; to use automatic discovery, the app package places the generated `quantforge-quantization-worker` directory at `<app-dir>/quantization-worker/` alongside the CLI, or configures `QUANTFORGE_QUANTIZATION_WORKER`. Planned optimization output: `manifest.json`, `results.json`, `report.html`, `artifacts/optimized.onnx` when feasible, and optional raw benchmark JSON. External tensor files must be exported alongside the model when required.
