# Autopilot algorithm specification

## Objective

Given baseline accuracy `A0` in [0,1], find candidate `c` minimizing measured steady-state median CPU latency `L50(c)` subject to `serialized_artifact_bytes(c) <= 268435456` and `A(c) >= A0 - 0.01`. All comparisons use the same validation samples, metric, preprocessing, runtime, input shapes, batch size, and benchmark environment.

## Preconditions

Model loads with CPUExecutionProvider; task and output interpretation are defined; validation labels and preprocessing are available; calibration data is disjoint from validation; baseline evaluation succeeds. If not, fail with actionable diagnostics.

## Search phases

0. **Baseline:** inspect model and runtime compatibility, hash inputs, measure baseline accuracy and latency. Even if baseline exceeds size limit, continue optimizing.
1. **Graph transforms:** evaluate supported ONNX Runtime graph-optimization settings; avoid claiming all passes preserve semantics without verification.
2. **Dynamic INT8:** test supported quantization settings and operator sets.
3. **Static INT8:** deterministic calibration sampling, supported calibration methods and quantization formats, CPU capability filtering.
4. **Selective INT8:** when full INT8 loses too much accuracy, restore operator groups/blocks; rank changes by measured accuracy recovery versus latency penalty, re-evaluating full model after each change.
5. **Refinement:** explore nearby variants of promising feasible candidates; avoid repeated fingerprints.

## Candidate evaluation state machine

`generated -> built -> validated -> size_checked -> screened -> full_accuracy -> benchmarked -> feasible/rejected/inconclusive`.

The Rust `quantforge-autopilot::lifecycle` module enforces these stage transitions. It permits rejection only at the matching validation, size, screening, or full-accuracy gate; inconclusive outcomes have stage-specific reasons. Unsupported and failed candidates are terminal. A screening pass cannot transition directly to a benchmark or feasible result.

`Constraints::evaluate` returns a reasoned result: feasible, size-rejected, accuracy-rejected, accuracy-inconclusive when measurements are absent/invalid, or inconclusive for invalid configured tolerances. Missing or malformed measurements can never be interpreted as a feasible candidate. The older boolean helper delegates to this result and is true only for the feasible outcome.

The `scheduler` module orders candidate families deterministically and suppresses duplicate `CandidateFingerprint` values for the whole run, including after a queued candidate has been popped. `CandidateFingerprint::from_components` computes SHA-256 for the source model, transform recipe, optional calibration identifiers, toolchain, and settings as independent components. Callers must serialize structured recipe, calibration, toolchain, and setting inputs canonically and version those encodings. `Sha256Digest::hash_reader` hashes large artifacts incrementally with bounded memory. This identifies exact component bytes; it does not establish semantic equivalence between different serializations.

The `comparison` module records candidate state and required evidence, rejects incomplete size, full-accuracy, hardware, runtime, benchmark-configuration or hash data, and uses the common hard-constraint evaluator before ranking. Feasible results sort by median latency, then artifact bytes, then candidate ID. Within the configured near-tie fraction (default policy: 2%), the report withholds winner selection and returns the finalists for additional serial benchmark rounds. SQLite snapshot persistence and `quantforge compare` are connected. The production `quantforge optimize` path for the pinned UCI Optdigits adapter supports selected baseline, static QDQ and dynamic INT8 families; dynamic unsupported-model outcomes persist as `unsupported` and do not abort the run. The static QDQ and positive dynamic INT8 artifacts are evaluated on the same manifest-bound held-out rows, benchmarked serially and compared against the baseline. The `quantforge autopilot` command uses this same engine with deterministic family ordering and a persisted search manifest. Its bounded initial search evaluates one configuration per selected model family and requested thread count. Candidate and experiment deadlines plus Windows Ctrl+C cancellation are enforced. Graph-optimization variants, broader datasets and hardware-aware provider selection remain open.

The Windows x64 Rust hardware detector records CPU vendor/model from CPUID, logical processors, physical-core count from Windows processor-topology records, OS-usable AVX2/AVX-512/VNNI features, installed/available physical memory, and the Windows version. The benchmark records the runtime's available execution providers and the provider actually used (CPUExecutionProvider). `--thread-counts` runs a deterministic serial sweep; each requested model/thread pair receives its own accuracy and benchmark evidence and participates independently in comparison. Values above the detected logical processor count are rejected. `--intra-op-threads` remains a single-value compatibility option. `--graph-optimization-levels` creates a deterministic cross product of supported ONNX Runtime session levels (`disable`, `basic`, `extended`, `all`) and thread counts, using each setting consistently for evaluation and timed inference. Provider selection is not implemented. Additive hardware fields default when older SQLite snapshots are loaded.

- Validate artifact parseability, inputs/outputs, numeric finiteness and shape consistency first.
- Reject oversize artifacts before expensive evaluation.
- Use a **conservative** screening subset: only reject clearly bad candidates using a defensible statistical or deterministic bound; uncertain candidates advance.
- Run full validation on held-out data. Accuracy equality at the threshold is permitted by the point-estimate rule; optional confidence-bound policy must be separately configured and labeled.
- Benchmark only fully accurate, size-feasible candidates. Serial benchmark execution prevents resource contention.
- Record all failures and skip unsupported candidate types based on detected capability.

## Search scheduling

Use a deterministic priority queue seeded by candidate family, expected feasibility and measured promise. Deduplicate by hash of source model, transformation recipe, calibration identifiers, toolchain and settings. Reserve time for finalist validation. Budget defaults: 30 minutes, 40 evaluated candidates, patience 8 after initial families, 2% minimum meaningful median improvement. Early stop when budget is exhausted, queue empty, or no improvement within patience; do not claim global optimality.

## Final selection

Rebenchmark top three feasible candidates in multiple alternating rounds, with controlled CPU threads and fixed input workload. If latency differences are within measurement uncertainty, report tie/inconclusive and use smaller/simpler artifact as tie-breaker. Export selected model only after final integrity/accuracy checks. If none feasible, return an infeasibility report.

## Pseudocode

```text
baseline = evaluate_reference(model, held_out_validation)
assert baseline.valid
queue = supported_initial_candidates(model, cpu_capabilities)
while budget_allows and queue not empty:
    candidate = queue.pop()
    if fingerprint_seen(candidate): continue
    artifact = build(candidate)
    if not valid_onnx(artifact): record_failure(); continue
    if total_artifact_bytes(artifact) > size_limit: reject_size(); continue
    screen = conservative_screen(artifact, fixed_screening_subset)
    if screen.clearly_fails: reject_accuracy(); continue
    full = full_validation_accuracy(artifact)
    if full.inconclusive: record_inconclusive(); continue
    if full.accuracy < baseline.accuracy - 0.01: reject_accuracy(); continue
    latency = serial_benchmark(artifact)
    if latency.invalid: record_inconclusive(); continue
    mark_feasible(candidate, latency)
    enqueue(refinements(candidate))
finalists = top_feasible_candidates(limit=3)
return rebenchmark_and_rank(finalists) or infeasibility_report()
```

## Caveats

Operator sensitivity is non-additive; restoring one group can affect others. Accuracy comparisons depend on dataset quality. Quantization may increase latency. No guarantee of global optimum, universally improved speed, or perfect repeatability.
