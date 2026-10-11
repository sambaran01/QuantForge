# Real-model compatibility validation (2026-10-11)

The five supplied CSV files were inspected successfully, but **none of the five supplied ONNX files is a parseable protobuf**. Independent ONNX 1.20.1 loading, ONNX Runtime 1.30.0 CPU session creation, and the packaged QuantForge CLI all fail before graph metadata or inference is available. The files contain many UTF-8 replacement byte sequences (`EF BF BD`) inside protobuf data. This is evidence of byte corruption, not evidence of an unsupported operator or a QuantForge implementation defect. The original fixtures were not changed.

| Pair | CSV rows | ONNX bytes | ONNX checker | Reference ORT | Packaged CLI model inspect | Evaluation |
|---|---:|---:|---|---|---|---|
| Digits Random Forest | 1,797 | 4,223,636 | Could not parse | Invalid protobuf | Failed | Not measured |
| Iris Random Forest | 150 | 87,041 | Could not parse | Invalid protobuf | Failed | Not measured |
| Letter MLP | 20,000 | 160,615 | Could not parse | Invalid protobuf | Failed | Not measured |
| Pendigits MLP | 10,992 | 145,296 | Could not parse | Invalid protobuf | Failed | Not measured |
| Tiny Shakespeare BiLSTM | 52,514 | 4,718,921 | Could not parse | Invalid protobuf | Failed | Not measured |

See [compatibility.json](compatibility.json) for file hashes, every CSV column, inferred CSV types, missing-value counts, label and split counts, raw model parse outcomes, and packaged CLI outcomes. See [results.json](results.json) for explicit null measurements. `target`, `species`, `letter`, and `split` are **CSV fields only**; no model input or output mapping, label encoding, normalization, dynamic dimension, output adapter, or task metric can be established from an unreadable graph. The CSV suggests 48 token-position fields for Tiny Shakespeare, but neither character prediction nor any other sequence contract can be verified. No tabular classification adapter was applied to it.

## Method and limits

- Host: Windows 11 build 26300, 12th Gen Intel Core i5-1235U (10 physical cores, 12 logical processors).
- Reference tools: ONNX 1.20.1 and ONNX Runtime 1.30.0 with `CPUExecutionProvider`; packaged QuantForge Windows x64 CLI and native worker from `releases/windows-x64/resources`.
- The read-only script scans the actual external files, hashes them with SHA-256, parses every CSV row, attempts ONNX loading/checking, attempts a reference CPU session, and invokes the packaged CLI's model and dataset inspectors. QuantForge dataset inspection succeeded for all five CSVs.
- ONNX checking could not execute because protobuf decoding failed first. No session, input tensor, warmup, timed sample, inference comparison, accuracy, candidate, calibration partition, artifact export, throughput, processing time, or process-tree working-set sample exists for these models. A numeric zero would misrepresent these missing measurements, so the JSON uses `null` and `timed_samples: 0`.
- The original train/evaluation provenance is unknown. Pendigits contains `train` and `test` fields; Tiny Shakespeare contains `train` and `val`. No held-out or generalization result is claimed. When intact models are supplied, calibration and final evaluation must use disjoint partitions.

## Reproduction

From the repository root on Windows, with the existing pinned worker environment and release package:

```powershell
& 'build/quantization-build-env/Scripts/python.exe' benchmarks/real-models/validate.py 'C:\Users\Lenovo\Desktop\data&onnx' 'releases/windows-x64/resources/quantforge-cli.exe'
```

The script writes `compatibility.json` and `results.json` in this directory; it never writes to the fixture directory. Compare the hashes in `compatibility.json` before interpreting this report. If intact binary ONNX files replace these fixtures, rerun contract inspection first, then prepare the correct typed dataset, establish reference parity, and execute serial candidate benchmarks with at least 500 timed invocations and repeated trials where practical. Record batch size, input shapes, threads, warmups, per-inference p50/p95/p99, per-sample latency, dataset throughput, end-to-end wall time, and sampled process-tree memory before making performance claims.

## Newly trained replacement models

At the user's request, five **new** ONNX classifiers were trained from the readable CSVs and tested separately. These do not validate the original corrupted model files. Digits and Iris use newly trained Random Forests; Letter and Pendigits use `StandardScaler` plus MLP; Tiny Shakespeare uses a newly trained Random Forest on 48 numeric window positions to predict the CSV target. It is **not a BiLSTM**. `skl2onnx` export disabled ZipMap, so this run tests tensor probabilities rather than a ZipMap output adapter. The Tiny Shakespeare CSV has 63 observed target classes; its class mapping is recorded in the training metadata.

| New fixture | Final evaluation rows | Top-1 | Baseline p50/p95/p99 ms | Selected configuration | Selected p50/p95 ms | ONNX bytes |
|---|---:|---:|---|---|---|---:|
| Digits RF | 232 | 0.9741 | 0.31085 / 0.45497 / 0.73693 | 2 threads, graph passes disabled | 0.26290 / 0.32280 | 924,517 |
| Iris RF | 20 | 0.8500 | 0.01390 / 0.01490 / 0.01860 | 2 threads, graph passes disabled | 0.01390 / 0.01490 | 21,857 |
| Letter MLP | 2,536 | 0.9231 | 0.06130 / 0.06670 / 0.07382 | 2 threads, basic graph passes | 0.05055 / 0.05521 | 12,441 |
| Pendigits MLP | 1,797 | 0.9544 | 0.05170 / 0.06011 / 0.07092 | 1 thread, basic graph passes | 0.04230 / 0.06431 | 8,265 |
| Tiny Shakespeare window RF | 1,200 | 0.1533 | 0.34295 / 0.41604 / 0.60057 | Baseline | 0.34295 / 0.41604 | 16,943,080 |

These are **provided-dataset held-out partition** scores for newly trained models, not generalization claims for the originals. With seed 42, the three CSVs without a split used stratified 75% training and 25% holdout. Pendigits used its `train`/`test` field, and Tiny Shakespeare used `train`/`val`. QuantForge split each holdout source into disjoint calibration and final evaluation partitions at its supported 0.5 held-out fraction; actual counts are in [replacement-results.json](replacement-results.json). Features are the explicitly ordered numeric CSV columns, with auxiliary text/split columns excluded. The MLP's scaling is embedded in its ONNX graph. No original model preprocessing was inferred.

ONNX checker passed on all five new files. On every final evaluation row, QuantForge's correct count matched reference ONNX Runtime. Raw QuantForge CLI probability tensors matched reference output across all final evaluation batches (maximum absolute difference 0.0 in this run). Each native benchmark used 50 warmups and 5 rounds of 100 timed invocations at batch 128, except the final partial batch; one candidate ran at a time. Baseline and selected p50/p95 values above come from the same Autopilot run. Autopilot candidate summaries do not retain p99 for tuned candidates, so their selected p99 is **not measured**. Latency is per prepared batch inference; it excludes CSV preparation and is not dataset throughput. Dataset preparation and evaluation wall times, native worker peak working set, raw baseline timing samples, candidate states, artifact hashes, and reload status are in the JSON. A process-tree memory peak was unavailable from the earlier packaged CLI used for these runs. Timing varies with scheduler and power state; small p50 differences are not statistical guarantees.

Static QDQ INT8 candidates were feasible but slower for the two MLPs. The tree models' static attempts failed with an unsupported model error; no INT8 tree result was accepted. The existing search did not emit a dynamic INT8 candidate for these graphs. Every selected artifact was copied to a separate output file and reloaded with ONNX checker and ONNX Runtime. No original fixture was modified.

Recreate the new models and rerun the package workflows using a Python 3.12 environment with NumPy 2.5.3, scikit-learn 1.9.1, skl2onnx 1.20.0, ONNX 1.20.1, and ONNX Runtime 1.30.0:

```powershell
python benchmarks/real-models/train_replacements.py 'C:\Users\Lenovo\Desktop\data&onnx' build/real-models-run
python benchmarks/real-models/prepare_replacements.py build/real-models-run
python benchmarks/real-models/run_replacements.py build/real-models-run releases/windows-x64/resources/quantforge-cli.exe
python benchmarks/real-models/optimize_replacements.py build/real-models-run releases/windows-x64/resources/quantforge-cli.exe
python benchmarks/real-models/publish_replacements.py build/real-models-run releases/windows-x64/resources/quantforge-cli.exe
```

The reproduction scripts expect fresh output directories. They write only to `build/real-models-run` and the report file in this benchmark directory. The exported selected models are `build/real-models-run/*_selected.onnx`.
