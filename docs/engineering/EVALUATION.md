# Accuracy and correctness evaluation

## v1 metric

Top-1 classification accuracy = correct predictions / evaluated labeled samples, expressed in [0,1]. A one-percentage-point tolerance is absolute `0.01`. Baseline and candidates must share exact samples, ordering-independent metric, preprocessing, label mapping, batch semantics and output decoding.

## Data protocol

Require a user-supplied validation manifest with sample IDs, labels and input sources; separate calibration manifest. Verify non-overlap by stable IDs/hashes. Record preprocessing version and hash. `InputContractV1` describes named tensors, dtypes, fixed/dynamic shapes, feature order, supported preprocessing metadata, missing values, categorical encodings and target extraction. Rust validates it against the supported UCI adapter; static calibration validates an embedded contract against the calibration tensor contract. The `tensor_dataset` core adapter can safely validate a manifest/contract pair and concatenate already-preprocessed single-input float32 samples with a fixed non-batch shape. It rejects non-empty preprocessing pipelines and does not yet execute model inference or benchmarking; callers must not treat this preparation helper as a general evaluator. Other dtypes, multiple inputs, and dynamic non-batch dimensions are unsupported. Fail when inputs, labels, or output interpretation are ambiguous.


## Model checks

Load with pinned CPUExecutionProvider; validate shapes/dtypes, outputs, NaN/Inf behavior and representative inputs. Do not assume quantized models preserve output dtype or node names. A candidate may be valid ONNX yet semantically incompatible; verify predictions through the same adapter.

## Typed inference v2

The separate `typed_infer` worker operation accepts multiple named tensor inputs, validates their names/order, runtime dtype, rank, fixed dimensions, symbolic dimension alignment, layout declaration, value range and allocation size, then returns every tensor output with metadata. Supported runtime dtypes are float32, float16, float64, int32, int64, uint8, int8, and bool. Rust `TensorContractV2` supports raw output selection, score matrices with top-1/top-k, binary logits/probabilities with a threshold, and class-index outputs with label names. Optional labels evaluate the submitted batch on-device.

This is not yet the persisted dataset evaluator: `evaluate tensors`, calibration, optimization and Autopilot continue to use the compatible v1 single-input float32 adapter. Do not compare a typed batch report against persisted v1 experiments until both paths share dataset, preprocessing and split provenance.

## Screening vs final evaluation

Use a fixed deterministic screening subset for inexpensive triage. Do not reject borderline candidates solely on a small noisy sample. Full validation is required before marking feasible. For strict guarantees, optionally use paired uncertainty intervals on accuracy difference and mark borderline candidates inconclusive; clearly distinguish that policy from the default empirical point-estimate gate.

## Threshold example

If baseline top-1 accuracy is 0.960, minimum accepted candidate accuracy is 0.950. A 0.949 candidate fails; a 0.950 candidate meets the point-estimate threshold. The exact baseline is measured, never hardcoded.

## Required test cases

Missing labels, overlapping splits, wrong preprocessing, shape mismatch, unsupported operators, zero-length dataset, NaN outputs, accuracy exactly on threshold, failed worker, and a candidate that improves latency but fails accuracy.
