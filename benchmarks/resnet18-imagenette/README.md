# ResNet18 on Imagenette: real Windows CPU validation

This benchmark uses the unmodified `resnet18-v1-7.onnx` from the [ONNX Model Zoo ResNet18 release](https://huggingface.co/onnxmodelzoo/resnet18-v1-7) and the unmodified [Imagenette2-320 dataset](https://github.com/fastai/imagenette). The supplied local archive has a nested `imagenette2-320/imagenette2-320` root. It contains 9,469 `train` and 3,925 `val` images across ten synset folders. The origin of the model's training examples relative to this supplied dataset is unknown. Every accuracy value below is **provided-dataset evaluation**, specifically **Imagenette subset top-1 accuracy**, not full ImageNet validation accuracy or a generalization estimate.

## Contracts and preparation

- ONNX 1.20.1 checker passes the original 46,820,737-byte model, SHA-256 `4e8f8653e7a2222b3904cc3fe8e304cd8b339ce1d05fd24688162f86fb6df52c`. ONNX Runtime 1.30.0 CPU loads it. Input `data` is float32 `[N,3,224,224]`; output `resnetv15_dense0_fwd` is float32 `[N,1000]`. Batch is dynamic; the benchmark uses batch 1.
- RGB decode, bilinear resize of the shortest side to 256 with aspect ratio preserved, 224×224 center crop, float32 scaling to `[0,1]`, ImageNet mean/std normalization, then NCHW. The model graph does not contain these operations. The first ten staged images were checked against an independently expressed Pillow preprocessing path with absolute tolerance `1e-6`.
- Folder synsets map to sparse ImageNet-1K output indices using the [ONNX Model Zoo synset order](https://s3.amazonaws.com/onnx-model-zoo/synset.txt). See [class-mapping.json](class-mapping.json). Accuracy compares the argmax over **all 1,000 scores** with the mapped index.
- `random.Random(42)` selects 500 distinct training images for MinMax static calibration. All 3,925 `val` images form the evaluation set. The [calibration paths](calibration-manifest.csv), [hash-bound calibration tensor manifest](calibration-manifest.json), and [validation paths](validation-images.csv) establish disjoint splits. Source images and model are never rewritten.
- The [input contract](input-contract.json), [preprocessing specification](preprocessing.json), [model metadata](model-metadata.json), [dataset counts](dataset-counts.json), and [benchmark configuration](benchmark-config.json) are committed. The tensor stream and model artifacts remain outside Git because they are large.

Independent Python ONNX Runtime inference returned **2,953 / 3,925 correct = 75.2357%**. The packaged QuantForge native typed evaluator returned the same count. One representative CLI output was compared with Python ONNX Runtime logits: maximum absolute difference `4.7684e-6`, with identical top-1 prediction.

## Measurement method

Host: 12th Gen Intel Core i5-1235U, 12 logical processors, Windows 11 Home 10.0.26300 x64. Native and Python ONNX Runtime version 1.30.0, CPUExecutionProvider. The native benchmark fixes intra-op threads to 1, graph optimizations to `disable`, batch size to 1, and uses the same first prepared validation tensor for each candidate. Inter-op threads were not explicitly set or recorded by the native benchmark. Each model gets 50 warmups and five sequential rounds of 100 timed inference calls (500 samples total). The five rounds are repeated trials within one worker process, rather than independent launches. Percentiles use linear interpolation across samples. Throughput in the inference column is the inverse mean time across 500 single-image calls; it excludes image decoding and model loading.

The separate full-validation evaluator reads staged tensors and labels and reports native worker wall time and rows/second. That duration includes tensor loading and evaluation but excludes initial JPEG preprocessing and Python reference inference. This is a different workload from the 500-call steady-state latency benchmark. The JSON reports contain individual trial statistics. Process-tree working-set peaks are **not measured** by these standalone typed evaluations; the reported working sets are peak sampled **native-worker-only** values and may miss short spikes.

## Measured baseline and static INT8 candidates

| Candidate | Correct / 3,925 | Top-1 | p50 | p95 | p99 | Inference throughput | Model bytes | Peak native worker WS | Evaluation worker time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original FP32 | 2,953 | 75.2357% | 71.212 ms | 87.395 ms | 102.093 ms | 13.659 images/s | 46,820,737 | 93,814,784 B | 318.668 s |
| Static INT8 QDQ (Conv + Gemm) | 2,908 | 74.0892% | 82.605 ms | 105.166 ms | 122.617 ms | 11.856 images/s | 11,816,432 | 70,017,024 B | 339.486 s |

The QDQ model passed ONNX checker and reference ONNX Runtime loading. Its size fell by **74.76%**, while p50 latency increased by **16.00%**. Its top-1 loss is **1.1465 percentage points**, exceeding the configured 1-point limit. It is ineligible on both accuracy and latency grounds. These are measured outcomes; no hardware bottleneck is inferred from them.

| Trial | FP32 p50 / p95 / p99 (ms) | QDQ p50 / p95 / p99 (ms) |
|---:|---|---|
| 1 | 74.322 / 102.158 / 148.530 | 83.124 / 104.050 / 108.885 |
| 2 | 70.667 / 84.072 / 88.515 | 82.605 / 99.491 / 107.404 |
| 3 | 68.409 / 85.779 / 90.404 | 81.667 / 97.805 / 106.614 |
| 4 | 72.421 / 83.651 / 89.644 | 81.126 / 97.622 / 104.515 |
| 5 | 70.898 / 81.954 / 87.664 | 84.530 / 122.640 / 142.794 |

[results.json](results.json) stores all five trial summaries, aggregate metrics, correctness, size, runtime configuration, and native-worker evaluation telemetry. The full 500 raw latency samples per model are in the external staging evaluations and can be regenerated with the commands below.

The QOperator Conv+Gemm artifact also passed ONNX checker and independent ONNX Runtime loading. The [deterministic 1,000-image validation subset](validation-1000-images.csv) gave **744/1,000 = 74.4%** in both reference ONNX Runtime and packaged QuantForge, versus FP32's **756/1,000 = 75.6%** on those same images. Its 1.2-point loss exceeds the one-point limit. The packaged CLI completed 50 warmups and five 100-call timed trials using the same first prepared validation tensor as the full-set candidates. The [raw native report](qoperator-evaluation-1000.json) records the 1,000-image evaluation and individual latency samples.

| QOperator subset metric | Measured value |
|---|---:|
| p50 / p95 / p99 per-inference latency | 685.299 / 707.149 / 814.506 ms |
| Mean latency; inference throughput | 690.413 ms; 1.448 images/s |
| Artifact size | 11,805,421 B |
| Peak sampled native-worker working set | 59,854,848 B |
| 1,000-image native evaluation worker time; throughput | 688.992 s; 1.451 images/s |

| Trial | QOperator p50 / p95 / p99 (ms) |
|---:|---|
| 1 | 684.925 / 707.262 / 851.379 |
| 2 | 685.974 / 702.718 / 777.144 |
| 3 | 684.253 / 721.459 / 753.335 |
| 4 | 686.223 / 700.259 / 748.413 |
| 5 | 685.676 / 715.629 / 770.598 |

The first packaged attempt hit the prior 550-second typed-evaluation deadline ([exact error](qoperator-timeout.log)). The bounded deadline was corrected and regression-tested; the packaged retry completed without error. QOperator's 1,000-image dataset duration is a different workload from the 3,925-image full-set evaluations and is not used as a cross-candidate throughput comparison. Its steady-state 500-call inference timing uses the same first input and CPU settings, and its p50 is 9.62× the FP32 p50. The smaller artifact did not improve latency.

## Reproduction

Use configurable paths and a QuantForge Windows x64 package built from the repository. The model and Imagenette files are intentionally excluded from Git. The developer quantization Python environment is created by the release build; end users use the packaged worker.

```powershell
$dataRoot = '<path-to-unmodified-imagenette2-320>'
$model = '<path-to-resnet18-v1-7.onnx>'
$stage = '<writable-benchmark-output>'
$python = 'build/quantization-build-env/Scripts/python.exe'
$cli = 'releases/windows-x64/resources/quantforge-cli.exe'
& $python benchmarks/resnet18-imagenette/prepare.py --data-root $dataRoot --model $model --output $stage
& $cli evaluate typed --model $model --manifest "$stage/validation-manifest.json" --contract "$stage/input-contract.json" --input-root $stage --json > "$stage/quantforge-baseline-evaluation.json"
& $cli quantize static --model $model --calibration-contract "$stage/calibration-contract.json" --validation-manifest "$stage/validation-manifest.json" --output "$stage/qdq-conv-gemm" --format QDQ --method MinMax --op-type Conv --op-type Gemm --json
& $cli evaluate typed --model "$stage/qdq-conv-gemm/quantized.onnx" --manifest "$stage/validation-manifest.json" --contract "$stage/input-contract.json" --input-root $stage --json > "$stage/qdq-conv-gemm-evaluation.json"
& $python benchmarks/resnet18-imagenette/subset.py --staging $stage --output "$stage/validation-1000" --per-class 100 --seed 42
& $cli quantize static --model $model --calibration-contract "$stage/calibration-contract.json" --validation-manifest "$stage/validation-manifest.json" --output "$stage/qoperator-conv-gemm" --format QOperator --method MinMax --op-type Conv --op-type Gemm --json
& $python benchmarks/resnet18-imagenette/evaluate_reference.py --model "$stage/qoperator-conv-gemm/quantized.onnx" --staging "$stage/validation-1000" --output "$stage/qoperator-reference-1000.json"
& $cli evaluate typed --model "$stage/qoperator-conv-gemm/quantized.onnx" --manifest "$stage/validation-1000/validation-manifest.json" --contract "$stage/input-contract.json" --input-root "$stage/validation-1000" --json > "$stage/qoperator-conv-gemm-evaluation-1000.json"
& $python benchmarks/resnet18-imagenette/summarize.py --model $model --staging $stage --output benchmarks/resnet18-imagenette/results.json
& $cli autopilot --model $model --dataset $stage --calibration "$stage/calibration-contract.json" --validation "$stage/validation-manifest.json" --preprocess "$stage/input-contract.json" --metric top1-accuracy --candidates baseline,static-int8 --max-candidates 2 --thread-counts 1 --graph-optimization-levels disable --max-size 256MiB --max-accuracy-loss 1pp --time-budget 30m --candidate-timeout 10m --output "$stage/autopilot-reproduction" --json
```

`prepare.py` verifies the model and dataset structure, creates byte-hashed calibration and validation streams, checks ten images against the independent preprocessing expression, and runs reference inference over the full validation set. `summarize.py` reduces the native evaluation JSON files to [results.json](results.json). `subset.py` can stage a deterministic 1,000-image stratified validation subset when a full candidate run is impractical; its first tensor matches the full-validation benchmark input.

## Desktop Autopilot decision

The packaged Windows desktop application imported and inspected this exact model, prepared a 20-image GUI dataset smoke split with the image-manifest loader, then ran Autopilot against the separate 500-image `train` calibration contract and all 3,925 `val` images. The GUI smoke split is not used for the benchmark accuracy. Autopilot searched `baseline,static-int8` with one CPU thread, graph optimization `disable`, 30-minute experiment budget, 10-minute candidate timeout, 256 MiB maximum artifact size, and **1 percentage point** maximum accuracy loss. The resulting [persisted decision](autopilot-optimization.json), [baseline evaluation](autopilot-baseline.json), and [QDQ evaluation](autopilot-qdq-evaluation.json) retain raw timed samples.

| GUI candidate | Correct / 3,925 | p50 | p95 | p99 | Inference throughput | Size | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| FP32 baseline | 2,953 | 73.149 ms | 84.287 ms | 94.340 ms | 13.459 images/s | 46,820,737 B | Selected, feasible |
| Static INT8 QDQ MinMax | 2,908 | 82.836 ms | 96.856 ms | 119.800 ms | 11.836 images/s | 11,816,432 B | Rejected: accuracy below 74.2357% minimum |

The QDQ accuracy was 74.0892%, a 1.1465-point loss. Autopilot recorded `accuracy 0.74089172 is below required minimum 0.74235669`, and its p50 was also slower than the baseline in the same GUI experiment. The selected artifact was exported through the desktop UI, reimported, and run with the typed CPU inference control. Its 46,820,737 bytes and SHA-256 match the original model; independent ONNX checker and ONNX Runtime reload passed. The experiment-level **sampled simultaneous process-tree working-set peak** was 716,169,216 bytes across at most three processes, sampled every 25 ms (24,116 samples, zero incomplete samples). It is an experiment-level peak, not a per-candidate RAM measurement.

The QOperator subset's [hash-bound tensor manifest](validation-1000-manifest.json) records the selected stream; its tensor bytes stay outside Git. The desktop Autopilot search generated its supported static QDQ candidate. QOperator was evaluated separately through the packaged CLI and was not part of the two-candidate desktop ranking. Its measured accuracy and latency make it ineligible under the same policy.

## Desktop evidence

The real packaged GUI was used to import and inspect the original model, configure the image manifest and preprocessing, run the baseline and Autopilot, inspect candidate accuracy/latency and persisted experiment history, view the operator profiler and graph explorer, export the selected model, reimport it, and run typed inference. Ten [real application screenshots](screenshots/) are committed and also stored in `quantforge-resnet18-screenshots/` next to the downloaded fixtures. The profile collected 69 operator groups; instrumented operator times are not steady-state candidate latency.

## Known limits

- Model and dataset source history cannot establish that Imagenette `val` was unseen in pretrained model development.
- Instrumented graph hotspot times are distinct from uninstrumented inference latency.
- QOperator accuracy and dataset processing were measured on the deterministic 1,000-image validation subset, so they are not interchangeable with the 3,925-image full-validation results. Per-candidate process-tree working-set peaks were not captured; worker-only and experiment-level peaks are labeled separately.
