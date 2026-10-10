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

Run `quantforge evaluate typed --model MODEL --manifest DATA/validation-manifest.json --contract DATA/input-contract.json --input-root DATA --json` to evaluate the prepared held-out split. It verifies named files and hashes, assembles bounded aligned batches, then invokes protocol-v2 ONNX Runtime inference and the configured output adapter. Legacy v1 manifests still load without an `inputs` map. Typed preparation explicitly sets `quantization_eligible=false`: static calibration and current quantization strategies still require the v1 single-input float32 contract. Typed dataset evaluation is not yet wired through Autopilot candidate ranking, and typed metrics are not yet attached to experiments or exposed in the desktop dataset workflow. Do not treat CLI typed evaluation as Autopilot evidence.

## Screening vs final evaluation

Use a fixed deterministic screening subset for inexpensive triage. Do not reject borderline candidates solely on a small noisy sample. Full validation is required before marking feasible. For strict guarantees, optionally use paired uncertainty intervals on accuracy difference and mark borderline candidates inconclusive; clearly distinguish that policy from the default empirical point-estimate gate.

## Threshold example

If baseline top-1 accuracy is 0.960, minimum accepted candidate accuracy is 0.950. A 0.949 candidate fails; a 0.950 candidate meets the point-estimate threshold. The exact baseline is measured, never hardcoded.

## Required test cases

Missing labels, overlapping splits, wrong preprocessing, shape mismatch, unsupported operators, zero-length dataset, NaN outputs, accuracy exactly on threshold, failed worker, and a candidate that improves latency but fails accuracy.
