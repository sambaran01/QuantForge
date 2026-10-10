# Native CPU benchmarking protocol

## Primary metric

Median (P50) **steady-state inference latency**, measured per invocation at fixed batch size, input shape and thread configuration. Also record P95/P99, throughput, session startup time and peak RSS separately. Throughput is not interchangeable with latency.

## Protocol

1. Record CPU vendor/model, logical/physical cores, instruction-set flags, OS/kernel, power mode where available, ONNX Runtime build/provider, process affinity (if used), thread settings and input tensor specifications.
2. Load model outside timed region. Use representative, fixed inputs with documented generation/selection method.
3. Warm up (default 50 runs, configurable) before timing.
4. Measure multiple rounds (default 5) with enough invocations per round to exceed timer noise; retain raw samples.
5. Use `std::chrono::steady_clock` in C++; avoid console I/O, file I/O, model loading or tensor construction inside timed inference if not part of the stated workload.
6. Run only one benchmark worker at a time; record background-load and thermal caveats.
7. Rebenchmark finalists with alternating run order to reduce temporal bias.
8. Summarize distributions and uncertainty; if close, report inconclusive rather than false precision.

The pinned Windows worker supports ONNX Runtime graph levels `disable`, `basic`, `extended`, and `all`. `quantforge optimize` and `quantforge autopilot` accept `--graph-optimization-level`; the selected value is applied to both held-out inference and timed sessions and is persisted in the experiment and benchmark configuration. This controls ONNX Runtime session graph passes; it does not rewrite or export a transformed ONNX artifact. Provider inventory comes from ONNX Runtime's `GetAvailableProviders()` API, while inference continues to use CPUExecutionProvider.

## Reporting

Include sample count, per-round distributions, P50/P95/P99, units, CPU environment, warmup count, threads, batch size and ONNX Runtime version. Report speedup as baseline median / candidate median **only when measurements are comparable**. Do not present illustrative numbers as measured outcomes.

Schema-v3 typed streaming evaluation reuses one native ONNX Runtime session for evaluation batches and separately benchmarks an already prepared representative batch. Dataset parsing/preparation is excluded from inference latency. Stream inputs support eight tensor dtypes and multiple named inputs; classification output adapters are score matrices, binary probabilities/logits, and class-index tensors. The 64 MiB native batch payload cap and native-worker peak working set are distinct quantities. The reported worker peak is not whole-application/process-tree RAM. See `../datasets/STREAMING.md` for measured CSV/Parquet scale runs and their different split protocols.

Operator profiling is a separate instrumented mode described in `PROFILING.md`; do not use its timings as benchmark samples or add operator totals to claim exact wall-clock latency.


## Anti-patterns

No parallel competing CPU benchmarks, no comparing different hardware without labeling, no GPU-vs-CPU apples-to-oranges comparisons, no benchmarking only one run, no hidden preprocessing differences, no claiming FP16 universally speeds up CPUs.
