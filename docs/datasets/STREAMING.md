# Bounded typed streaming

QuantForge's opt-in schema-v3 stream manifest uses one hash-bound named-tensor storage contract for CSV, Parquet, NPY, NPZ, image folders, and CSV image manifests. Dataset preparation writes ordered compact tensor and label payloads to disk; the shared Rust evaluator verifies their hashes and sends file-backed batches to one native ONNX Runtime session. Dataset parsing, preprocessing, and payload creation are excluded from the native inference latency measurement.

## Reader behavior and limits

- **CSV:** rows are parsed in source order. The stream path permits up to 10 million records and hashes the complete source before/after preparation.
- **Parquet:** selected columns are read by `ParquetFile.iter_batches`, with a bounded row batch; source row order is retained. The source is read-only.
- **NPY:** C-order arrays are memory-mapped and consumed by row. Unsupported object, Fortran-order, or misaligned arrays are rejected.
- **NPZ:** only explicitly named feature and label members are staged to a temporary directory and memory-mapped. The archive is validated before extraction, entries must be simple safe `.npy` names, expanded archive payload is capped at 512 MiB, and the staging directory is removed on completion or failure. Allow disk space for the selected expanded arrays.
- **Images:** folder and CSV-manifest paths are traversed deterministically and decoded one image at a time. JPEG/PNG, explicit preprocessing, and class mapping use the image pipeline. A very wide single directory is sorted in memory, so memory can scale with the number of entries in that directory.

The emitted per-sample dimensions must be static. Dynamic batch dimensions are supported; fixed batch dimensions must equal the configured batch size. A final partial batch is zero-padded by the native worker and padding is excluded from all metric denominators. Multi-input tensors are aligned by source row, and each declared dtype is encoded independently. Supported input dtypes are float32, float16, float64, int32, int64, uint8, int8, and bool. Dtype/range conversion, shape, element count, payload length, source hashes, and payload hashes are validated. Dataset files are never rewritten.

The native stream evaluator supports selected output tensors interpreted as floating score matrices, binary probabilities/logits, or integer class-index outputs. Score matrices support top-1/top-k and a static class dimension; binary accuracy validates binary labels and threshold configuration; class-index outputs validate the mapped label range. Raw/non-classification outputs are not stream-evaluable. Benchmark samples use the already prepared first batch in the same session and are not profiling samples.

## Memory, cancellation, and calibration

Preparation holds at most the configured source batch plus per-row conversion buffers; native tensor batches have an explicit 64 MiB cap, batch size is limited to 1..=1024, and the user memory budget must fit a full configured batch. There is no unbounded producer queue: preparation streams to disk, then the native worker reads bounded batches with backpressure from synchronous inference. This trades temporary disk space for bounded tensor RAM and means total disk use grows with the dataset. The peak-working-set value currently reported is the native worker's peak, not the full Rust/Python/native process tree; whole-application peak RAM is not measured. Progress is currently stage-level through the existing worker/Autopilot status channel, not a per-row streaming counter.

Calibration sampling uses deterministic uniform reservoir sampling over the calibration partition, configured by `calibration_sample_limit` (1..=10,000) and `calibration_seed`. Only float32-only contracts are marked eligible for the current static QDQ quantizer. Samples are selected from the calibration partition, hash-verified, bounded by the stream memory budget, and written as at most the configured sample count. Other dtypes are reported as inference-capable but ineligible for this static quantizer. Evaluation and calibration membership remain disjoint. The current quantizer still decides model/operator support; no candidate is reported as quantized unless ONNX Runtime produces a changed, validated graph and candidate inference succeeds.

Cancellation is checked during preparation, source traversal, sampling, and through supervised worker execution. Preparation removes partial split payloads after cancellation/failure. NPZ staging is cleaned in a `finally` path. A hard process termination may leave experiment-local artifacts for normal recovery/cleanup.

## Verified real ONNX execution

Automated Python integration tests prepare CSV, typed CSV, Parquet, mixed float32/int64 Parquet, NPY, NPZ, image-folder, and CSV image-manifest streams, then execute the actual native C++ worker linked to ONNX Runtime. Tests compare the worker's incremental correct/sample counts with the same prepared labels and verify the output-adapter cases. Separate Rust integration tests cover binary and class-index output adapters, mixed typed inputs through Autopilot, dynamic batches, fixed-batch padding, and one-million-row CSV Autopilot. Stream calibration tests run real static QDQ quantization and ONNX Runtime candidate inference. Passing small fixtures proves functional compatibility, not general accuracy or scale for every source format.

## Scale evidence

The following observations use generated classifier fixtures, not application-wide performance claims. The environment is Windows x64 with `PROCESSOR_IDENTIFIER` reported as Intel64 Family 6 Model 154 Stepping 4 and 12 logical processors; ONNX Runtime 1.30.0 CPUExecutionProvider; one intra-op thread; batch size 1024; three float32 features; dynamic-batch two-class model. Available physical RAM could not be queried in the restricted run. Peak memory is native worker peak working set only.

| Format/source rows | Held-out rows inferred | Preparation | Native inference | Throughput | Worker peak working set |
|---|---:|---:|---:|---:|---:|
| CSV 10,000 | 5,021 | 0.745 s | 0.7465 ms | 6,726,055 rows/s | 31,023,104 bytes |
| Parquet 10,000 | 5,021 | 1.219 s | 0.6297 ms | 7,973,638 rows/s | 31,019,008 bytes |
| CSV 100,000 | 50,115 | 1.956 s | 4.2121 ms | 11,897,866 rows/s | 31,031,296 bytes |
| Parquet 100,000 | 50,115 | 2.090 s | 4.2185 ms | 11,879,815 rows/s | 31,043,584 bytes |
| CSV 2,010,000; million-record held-out run | 1,003,966 | 18.467 s including preparation and Autopilot | 36.8493 ms | 27,245,000 rows/s | 30,916,608 bytes |
| Parquet 1,000,000; both deterministic partitions run as held-out once | 500,620 + 499,380 = 1,000,000 | 15.031 s preparation | 40.1962 ms + 42.2069 ms | 12,423,562 + 11,861,094 rows/s | 31,059,968 + 31,051,776 bytes |

For the 10k and 100k matrix, CSV and Parquet were generated from the same feature/label values; each source format used the actual `dataset prepare` and Autopilot baseline path. The 1M Parquet preparation took 15.031 seconds; its two evaluation runs took 0.856 and 0.801 seconds end-to-end. The Parquet source was 51,483 bytes and streamed tensor payloads were 16,000,000 bytes. The six smaller and larger test records are measurements from this host, not a CSV-vs-Parquet benchmark claim: the 1M CSV and Parquet runs use different split/run protocols. Available physical RAM and process-tree memory were not measured. A 10-million-row capability is not claimed.

See `STATE.md` for run provenance and current acceptance status. Small format tests verify inference, while scale claims are limited to the exact CSV and Parquet runs listed above.
