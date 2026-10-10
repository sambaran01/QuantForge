# Bounded typed streaming

QuantForge's opt-in schema-v3 stream manifest uses one hash-bound named-tensor storage contract for CSV, Parquet, NPY, NPZ, image folders, and CSV image manifests. Dataset preparation writes ordered compact tensor and label payloads to disk; the shared Rust evaluator verifies their hashes and sends file-backed batches to one native ONNX Runtime session. Dataset parsing, preprocessing, and payload creation are excluded from the native inference latency measurement.

## Reader behavior and limits

- **CSV:** rows are parsed in source order. The stream path permits up to 10 million records and hashes the complete source before/after preparation.
- **Parquet:** selected columns are read by `ParquetFile.iter_batches`, with a bounded row batch; source row order is retained. The source is read-only.
- **NPY:** C-order arrays are memory-mapped and consumed by row. Unsupported object, Fortran-order, or misaligned arrays are rejected.
- **NPZ:** only explicitly named feature and label members are staged to a temporary directory and memory-mapped. ZIP metadata and NPY headers are inspected without materializing array payloads. The default expanded archive limit is 16 GiB, per-entry limit 8 GiB, 128 entries, and the configurable selected-member staging budget defaults to 16 GiB; values are user-configurable only downward/up to those hard maxima. Available disk space is checked before staging, decompression is chunked, path traversal is rejected, cancellation is checked during staging, and temporary members are removed on completion or failure. NPZ staging consumes disk proportional to selected expanded members, not RAM.
- **Images:** folder and CSV-manifest records are traversed deterministically and decoded one image at a time. Folder enumeration writes sorted 8,192-path runs to a temporary directory and performs a bounded 32-way merge, so global lexical ordering does not retain all paths in RAM. `image_sort_disk_budget_bytes` limits external-sort storage (default 4 GiB, maximum 16 GiB). Cancellation is checked during enumeration and merges. This bounds path memory but requires temporary disk proportional to path-list size.

The emitted per-sample dimensions must be static. Dynamic batch dimensions are supported; fixed batch dimensions must equal the configured batch size. A final partial batch is zero-padded by the native worker and padding is excluded from all metric denominators. Multi-input tensors are aligned by source row, and each declared dtype is encoded independently. Supported input dtypes are float32, float16, float64, int32, int64, uint8, int8, and bool. Dtype/range conversion, shape, element count, payload length, source hashes, and payload hashes are validated. Dataset files are never rewritten.

The native stream evaluator supports selected output tensors interpreted as floating score matrices, binary probabilities/logits, or integer class-index outputs. Score matrices support top-1/top-k and a static class dimension; binary accuracy validates binary labels and threshold configuration; class-index outputs validate the mapped label range. Raw/non-classification outputs are not stream-evaluable. Benchmark samples use the already prepared first batch in the same session and are not profiling samples.

## Memory, cancellation, and calibration

Preparation holds at most the configured source batch plus per-row conversion buffers; native tensor batches have an explicit 64 MiB cap, batch size is limited to 1..=1024, and the user memory budget must fit a full configured batch. There is no unbounded producer queue: preparation streams to disk, then the native worker reads bounded batches with backpressure from synchronous inference. This trades temporary disk space for bounded tensor RAM and means tensor disk use grows with the dataset. The desktop polls a coalesced sidecar written at preparation-batch and inference-batch boundaries. It displays stage, processed/total rows when known, percentage, throughput, elapsed time, batch size, and native-worker current working set. The progress sidecar does not yet measure the Rust/Python/native process tree, and does not persist every transient update. `peak_working_set_bytes` remains native-worker peak only; do not interpret it as application RAM.

Calibration sampling uses deterministic uniform reservoir sampling over the calibration partition, configured by `calibration_sample_limit` (1..=10,000) and `calibration_seed`. Only float32-only contracts are marked eligible for the current static QDQ quantizer. Samples are selected from the calibration partition, hash-verified, bounded by the stream memory budget, and written as at most the configured sample count. Other dtypes are reported as inference-capable but ineligible for this static quantizer. Evaluation and calibration membership remain disjoint. The current quantizer still decides model/operator support; no candidate is reported as quantized unless ONNX Runtime produces a changed, validated graph and candidate inference succeeds.

Cancellation is checked during preparation, source traversal, NPZ staging, sampling, and through supervised worker execution. The desktop indicates a cancellation request while the process cooperates. Preparation removes partial split payloads after cancellation/failure. NPZ staging and image-sort runs are scoped temporary directories and are removed on cancellation/failure. A hard process termination may leave experiment-local artifacts for normal recovery/cleanup.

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

After the image-sort, NPZ, and progress changes, an additional source-reader test generated matching 1,000,000-row CSV and Parquet sources with three float32 features and int64 labels, prepared both through the schema-v3 reader, and ran both deterministic partitions through the actual native worker (1,000,000 ONNX-evaluated records per format). Hardware reported Intel64 Family 6 Model 154 Stepping 4, 12 logical processors; ONNX Runtime 1.30.0 CPUExecutionProvider; model SHA-256 `bd39c5e68268a07083711b9f83cc69695d11dd684e64da9c04363ecd6fd60b08`; batch 1024; configured tensor memory budget 1 MiB. These generated patterns are functional fixtures; 1.0 accuracy is not a quality benchmark.

| Source | Source bytes | Rows correct / evaluated | Native inference | Native throughput | Native worker peak WS | Prepared payload + metadata disk | Source write + prepare + inference wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| CSV | 15,000,016 | 1,000,000 / 1,000,000 | 88.83 ms | 11,257,990 rows/s | 31,170,560 bytes | 16,027,727 bytes | 14.54 s |
| Parquet | 56,611 | 1,000,000 / 1,000,000 | 90.30 ms | 11,074,124 rows/s | 31,129,600 bytes | 16,027,736 bytes | 15.08 s |

The 1 MiB setting bounds configured input batches; it is not a cap on process working set. The rows/sec figures are tiny-model fixture measurements and exclude reading/preparation by definition; the wall column includes source serialization, preparation, and both inference splits. Process-tree peak RAM and total machine available RAM were unavailable because Windows CIM access was denied. The native-worker peak above must not be presented as whole-application RAM.

The NPZ integration test creates a temporary ZIP with 536,871,897 expanded bytes (archive size 536,872,231 bytes), inspects its array headers, configures only the small `features` and `labels` members, stages those members with disk-backed extraction, and runs them through actual ONNX Runtime inference. Four held-out rows were evaluated correctly; selected stream files and metadata used 14,151 bytes and native worker peak working set was 31,043,584 bytes in the final full test run. Its 536,870,913-byte NPY member is intentionally unused; this proves that archive total expansion and inspection no longer require loading the archive into RAM, but does not benchmark a selected 512 MiB tensor array. Per-entry/total expanded-size and selected-member disk limits remain enforced. The temporary archive is not committed.

See `STATE.md` for run provenance and current acceptance status. Small format tests verify inference, while scale claims are limited to the exact CSV and Parquet runs listed above.
