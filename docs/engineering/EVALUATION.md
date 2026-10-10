# Accuracy and correctness evaluation

## v1 metric

Top-1 classification accuracy = correct predictions / evaluated labeled samples, expressed in [0,1]. A one-percentage-point tolerance is absolute `0.01`. Baseline and candidates must share exact samples, ordering-independent metric, preprocessing, label mapping, batch semantics and output decoding.

## Data protocol

Require a user-supplied validation manifest with sample IDs, labels and input sources; separate calibration manifest. Verify non-overlap by stable IDs/hashes. Record preprocessing version and hash. `InputContractV1` describes named tensors, dtypes, fixed/dynamic shapes, feature order, supported preprocessing metadata, missing values, categorical encodings and target extraction. Rust validates it against the supported UCI adapter; static calibration validates an embedded contract against the calibration tensor contract. The `tensor_dataset` core adapter can safely validate a manifest/contract pair and concatenate already-preprocessed single-input float32 samples with a fixed non-batch shape. It rejects non-empty preprocessing pipelines and does not yet execute model inference or benchmarking; callers must not treat this preparation helper as a general evaluator. Other dtypes, multiple inputs, and dynamic non-batch dimensions are unsupported. Fail when inputs, labels, or output interpretation are ambiguous.


## Model checks

Load with pinned CPUExecutionProvider; validate shapes/dtypes, outputs, NaN/Inf behavior and representative inputs. Do not assume quantized models preserve output dtype or node names. A candidate may be valid ONNX yet semantically incompatible; verify predictions through the same adapter.

## Typed inference v2

The separate `typed_infer` worker operation accepts multiple named tensor inputs, validates their names/order, runtime dtype, rank, fixed dimensions, symbolic dimension alignment, layout declaration, value range and allocation size, then returns every tensor output with metadata. Supported runtime dtypes are float32, float16, float64, int32, int64, uint8, int8, and bool. Rust `TensorContractV2` supports raw output selection, score matrices with top-1/top-k, binary logits/probabilities with a threshold, and class-index outputs with label names. Optional labels evaluate the submitted batch on-device.

The v2 dataset path accepts the same tensor contract in `dataset prepare` configuration under `typed_contract`. For CSV and Parquet, each input's `source` is a comma-separated ordered field list; for NPY/NPZ, use the existing `feature_0`, `feature_1`, … names for the selected feature array. Preparation writes a schema-v2 manifest whose per-sample `inputs` map binds each name, dtype, shape, relative file and SHA-256. The v1 `input_path`/hash fields remain as a primary-input compatibility alias. Integer and bool conversion is explicit and rejects fractional or out-of-range values.

Run `quantforge evaluate typed --model MODEL --manifest DATA/validation-manifest.json --contract DATA/input-contract.json --input-root DATA --json` for a standalone typed evaluation. The existing shared Autopilot evaluator also recognizes a v2 contract and v2 manifest: it verifies aligned named files/hashes, evaluates each bounded batch with protocol v2, then requests a separate native typed benchmark over an already prepared representative batch. The benchmark excludes dataset decoding and uses one ORT session for all warmups/timed runs; accuracy and latency reference the same candidate file and are guarded by a model hash before/after evaluation. Raw round samples, p50/p95/p99, throughput, and runtime configuration populate the same evidence consumed by existing Autopilot comparison/finalist logic. Protocol-v1 Optdigits and tensor adapters are unchanged.

Typed CSV/Parquet inputs use each tensor's ordered `source` fields. NPY/NPZ use the existing flattened feature fields. Image folder and CSV-manifest inputs use a single typed tensor mapped from `source: "image"`. Image preprocessing is explicit: JPEG/PNG decoding, EXIF orientation, RGB or grayscale conversion, resize, optional center crop, NCHW/NHWC layout, float32 or uint8 output, optional [0,1] scaling, and per-channel mean/std. `mnist` and `imagenet` presets supply editable color/normalization defaults; the preset does not infer a model's required preprocessing. Paths are resolved under the configured image root, images are deterministically ordered, and corrupt files fail preparation. Image preparation remains materialized up to its existing 100,000-sample/512-MiB limit. A real compatible float32 CNN fixture completed folder-image FP32 baseline, static QDQ calibration/quantization using representative preprocessed image tensors, actual quantized ONNX inference, evaluation and Autopilot comparison. This verifies that fixture and tested operators only; unsupported image models/strategies are reported as ineligible.

Image-manifest `image_root` is configurable and persisted with saved desktop dataset configuration; absolute paths are accepted only under that root. Image preprocessing checks malformed presets/normalization, output allocation bounds and a 40-megapixel decode ceiling before materializing prepared tensors. Preparation cancellation is cooperative between samples. Regression coverage includes exact preprocessing values and a separate grayscale CNN fixture with real static QDQ and ONNX Runtime held-out execution. See [`../datasets/IMAGES.md`](../datasets/IMAGES.md) for the supported contract and tested fixtures.

The desktop Autopilot dataset workflow accepts and locally saves/restores schema-v2 contract JSON alongside tabular and image dataset setup. CSV, Parquet, NPY, NPZ, image folders, and CSV image manifests can opt into schema-v3 streaming. All stream sources dispatch the same ordered typed input files through the shared Autopilot evaluator and native ONNX Runtime worker. Stream outputs support score matrices with top-1/top-k, binary probabilities/logits, and class-index predictions; raw outputs are not classification metrics. Float32-only streams expose a deterministic bounded reservoir calibration contract to static QDQ INT8. Mixed/non-float32 inputs remain inference-capable with explicit static-quantization ineligibility reasons. Exact limits, scale runs, and caveats are documented in `../datasets/STREAMING.md`. Reports expose protocol version, mappings, model/dataset hashes, accuracy, benchmark evidence, worker working-set evidence, and quantization eligibility. SQLite migrations remain additive and historical experiments remain readable.

## Screening vs final evaluation

Use a fixed deterministic screening subset for inexpensive triage. Do not reject borderline candidates solely on a small noisy sample. Full validation is required before marking feasible. For strict guarantees, optionally use paired uncertainty intervals on accuracy difference and mark borderline candidates inconclusive; clearly distinguish that policy from the default empirical point-estimate gate.

## Threshold example

If baseline top-1 accuracy is 0.960, minimum accepted candidate accuracy is 0.950. A 0.949 candidate fails; a 0.950 candidate meets the point-estimate threshold. The exact baseline is measured, never hardcoded.

## Required test cases

Missing labels, overlapping splits, wrong preprocessing, shape mismatch, unsupported operators, zero-length dataset, NaN outputs, accuracy exactly on threshold, failed worker, and a candidate that improves latency but fails accuracy.
