# STATE.md — QuantForge current project state

**Last reviewed:** 2026-10-09
**Phase:** 2 — quantization
**Overall status:** M0 Windows foundation acceptance is locally verified. M1 baseline inference, benchmarking, persistence, artifact indexing/recovery, and pinned-adapter baseline/candidate evaluation work for the explicitly supported model/dataset contract. Candidate reports use bounded Rust ONNX protobuf scanning for complete external-tensor footprint accounting. Dynamic INT8 and static INT8 calibration paths are implemented with Rust supervision and CLI entry points; static currently consumes a tensor contract and a separate validation manifest, while the only complete accuracy adapter consumes the pinned MNIST model and UCI CSV preprocessing. A deterministic Rust comparison engine validates full candidate evidence, enforces hard constraints, ranks feasible records and requests finalist remeasurement for near ties. Candidate snapshots persist in SQLite and can be retrieved, compared and re-saved through `quantforge compare`. `quantforge optimize` still does not execute candidate generation/evaluation orchestration. A direct dynamic quantization probe on the pinned MNIST ONNX model was safely rejected because no supported integer operator was emitted. The standalone Windows worker package embeds Python and ONNX dependencies and passes offline smoke conversion for both paths. Hardware-adaptive optimization, desktop, and distributable application packages remain incomplete.
**Latest verified implementation commit:** `34f7e2c` — `feat(cli): expose persisted candidate comparison`.

## Verified implementation and checks

- [x] Product goals, v1 boundaries, and default optimization constraints documented.
- [x] Initial system architecture, Autopilot search plan, benchmarking and evaluation protocols drafted.
- [x] Roadmap, acceptance criteria, contribution and agent guidance drafted.
- [x] Rust workspace with `quantforge-core`, `quantforge-autopilot`, and `quantforge-cli` crates added.
- [x] CLI `--version` command and process-level smoke test added.
- [x] Default 256 MiB and 1 percentage-point constraints implemented with boundary unit tests.
- [x] Worker protocol v1 JSON Schema added and referenced from protocol documentation.
- [x] Windows/Linux CI workflow added for format, Clippy, tests, and release builds.
- [x] Windows local checks passed: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked --offline -- -D warnings`, `cargo test --workspace --locked --offline` (32 tests), `cargo build --workspace --release --locked --offline`, and the CLI `--version` smoke test.
- [x] Worker protocol schema JSON and workspace TOML parsed successfully; `git diff --check` passed.
- [x] Core existing-path resolver rejects traversal and absolute paths and checks canonical containment; focused tests added.
- [x] Candidate lifecycle state machine enforces ordered evaluation, stage-specific rejection/inconclusive outcomes, and terminal states.
- [x] Deterministic candidate-family queue deduplicates full caller-supplied candidate fingerprint components across queued and already-popped items.
- [x] CLI optimize arguments parse explicit size units, absolute percentage-point accuracy loss, required data paths and bounded run settings; execution remains unavailable.
- [x] Core worker runner provides argument-array launch, bounded request/output, stderr/exit capture, timeout, cancellation, and Windows process-tree termination request.
- [x] Typed worker protocol v1 request/response serialization, validation, request-ID correlation, and JSON Schema conformance tests.
- [x] Candidate fingerprint generation using independently hashed SHA-256 components and bounded-memory streaming artifact hashing.
- [x] Windows x64 C++20 worker built against pinned ONNX Runtime 1.30.0 CPU package; the NuGet package SHA-512 is verified during provisioning.
- [x] Native protocol-v1 request parsing with duplicate-key/top-level-field validation and request-ID responses for valid requests.
- [x] Native model inspection reports runtime version, CPU execution provider, named input/output tensor types and shapes.
- [x] Native float32 inference validates shape and finite inputs/outputs, returns real model outputs, and separates session load from inference timing.
- [x] Native serial benchmark supports bounded warmups, rounds, run counts and intra-op threads; reports raw round samples, P50/P95/P99, throughput and CPU/runtime metadata.
- [x] Typed Rust subprocess boundary parses one NDJSON response, preserves structured worker errors and rejects request-ID mismatches.
- [x] Windows native worker suite: six CTest cases for malformed inputs, model inspection, inference output equality and benchmark report fields (tiny Identity fixture only); worker install bundle includes both runtime DLLs and license notices.
- [x] CLI model inspection launches the native worker and has a Windows end-to-end test against the generated ONNX fixture.
- [x] UCI Optdigits test split top-1 evaluator parses and validates fixed-width rows, applies hashed `uci-optdigits8-to-mnist28-v1` preprocessing, streams little-endian float32 tensors to one worker process, and calculates accuracy from actual ONNX predictions.
- [x] Native `evaluate_top1` validates classifier input/output shape, exact file size, normalized finite inputs, and finite scores; worker response returns argmax labels without returning logits.
- [x] `quantforge baseline` writes a JSON report with model/dataset/preprocessing SHA-256, empirical top-1 accuracy, runtime details, and benchmark environment/raw samples.
- [x] Native file-backed benchmark performs configurable bounded warmups and repeated serial runs over deterministic samples; input file reads and tensor construction are excluded from timed regions.
- [x] Dataset source/licensing, cross-domain caveat, preprocessing contract, CLI usage and benchmark methodology documented.
- [x] Windows checks for baseline and dataset utilities: Rust formatting and warning-free Clippy passed; workspace tests passed (48 total); release build passed; native MSVC `/W4 /WX` build and eight CTest cases passed.
- [x] Real local baseline executed offline using the exact SHA-256-pinned single-file ONNX Model Zoo MNIST model + UCI Optdigits held-out split: 1,095/1,797 correct (0.6093489 point estimate); 500 timed samples recorded; artifact size complete for the pinned file (26,143 bytes, zero external files). This is cross-domain adaptation, not the model's MNIST score; measurements are machine-specific and not performance claims.
- [x] Versioned dataset manifest utilities validate stable sample IDs, labels, relative input paths, per-input SHA-256 hashes, file bounds, split compatibility, and calibration/validation overlap by ID or identical input hash.
- [x] Deterministic calibration subset selector ranks inputs by versioned SHA-256 domain key plus seed, sample ID, and input digest; same manifest and seed replay exactly.
- [x] Pinned `rusqlite` 0.32.1 with bundled SQLite; schema-v1 migration creates WAL-mode experiment/event tables with JSON validity and status constraints.
- [x] Experiment creation and valid status transitions persist metadata and append-only events transactionally; queued/running entries are queryable after reopening for crash recovery.
- [x] Store tests cover roundtrip persistence, status/event atomicity, invalid transitions, split-fingerprint rejection, and queued/running recovery after reopen.
- [x] Full workspace format/Clippy passed, 52 tests passed offline, and optimized release build passed after SQLite integration.
- [x] Content-addressed artifact storage streams bounded files while hashing, verifies digest-derived paths and contents, deduplicates identical artifacts, and rejects forged paths.
- [x] SQLite schema v2 indexes artifacts and stable experiment roles; migration from v1 and idempotent attachment are tested.
- [x] Full workspace format, warning-free Clippy, all 55 tests, and optimized release build passed offline after artifact indexing.
- [x] CLI baseline creates a recoverable queued/running journal entry before evaluation; records failed worker evaluations; on success attaches verified source-model/report artifacts and completes the run.
- [x] Validation dataset content is fingerprinted for the journal without copying the dataset into the artifact store.
- [x] Full workspace format, warning-free Clippy, 56 tests, and optimized release build passed offline after baseline persistence integration.
- [x] Actual offline CLI baseline rerun succeeded with the pinned ONNX model/UCI split (1,095/1,797); SQLite inspection confirmed queued/running/succeeded events and model/report artifact links. A deliberate stale-worker failure produced queued/running/failed with no success artifacts.
- [x] SQLite artifact pruning removes indexed objects with no experiment references; immediate write transaction serializes pruning against attachment, and file removal happens only after metadata commit.
- [x] Full workspace format, warning-free Clippy, 57 tests, and optimized release build passed offline after artifact-pruning changes.
- [x] Dynamic INT8 worker validates request bounds and source hash, rejects external tensor data and no-op quantization, validates output ONNX, atomically writes the artifact, and returns its digest/size and real integer node types.
- [x] Rust quantization supervisor enforces settings, request correlation, source identity, output location, reported fields, and independently recalculated candidate digest and size.
- [x] Windows worker package build script uses isolated 64-bit Python 3.12 and SHA-256-locked ONNX Runtime/ONNX/PyInstaller dependencies. Its packaged smoke test performs a real dynamic INT8 conversion with Python environment variables cleared.
- [x] Windows worker build uses SHA-256-locked wheel requirements with a forced hash-checked install; its packaged smoke test completes a real dynamic INT8 conversion with Python environment variables cleared.
- [x] Python quantization tests passed (6 tests); Rust format/Clippy/workspace tests (60 total) and optimized release build passed offline.
- [x] Public CLI invoked Rust supervision, verified candidate bytes, wrote `quantization.json`, and produced a model loadable by the native C++ ONNX Runtime worker.
- [x] M0 Windows acceptance verified: CLI launches, format/Clippy/tests/release build pass offline after dependency fetch; Linux support is deferred.
- [x] Explicit `quantforge recover --output DIR` action marks queued/running runs failed with a structured `process_interrupted` event; completed runs are not changed and recovery never claims to resume work.
- [x] `quantforge gc` prunes unreferenced indexed artifacts and sweeps aged unindexed digest objects while holding an SQLite immediate write transaction; malformed names and non-regular objects are preserved.
- [x] `quantforge evaluate candidate` evaluates a candidate with the exact held-out UCI samples and preprocessing contract pinned by the baseline model, returning accuracy/hash/runtime/benchmark evidence without claiming feasibility.
- [x] Candidate evaluation marks artifact size incomplete for non-baseline models until external ONNX tensor data is accounted for; such reports cannot be used as verified size-gate evidence.
- [x] Reasoned hard-constraint decisions distinguish feasible, oversize, accuracy-loss, unavailable/invalid measurements, and invalid configured tolerances; the compatibility boolean accepts only the feasible result.
- [x] Static calibration contract v1 binds model hash, dataset/split, preprocessing ID/metadata, named fixed-shape float32 tensors, per-sample IDs and SHA-256 provenance; the worker verifies model input metadata, exact tensor byte lengths, finite data, traversal-safe paths and hashes.
- [x] Static INT8 worker supports ONNX Runtime 1.30.0 QDQ/QOperator formats and MinMax/Entropy/Percentile calibration methods, validates ONNX and CPU session creation, and atomically writes hash-reported candidates. Rust supervises the worker, independently verifies output integrity and requires a disjoint held-out validation manifest.
- [x] CLI exposes `quantforge quantize static` with explicit calibration contract, validation manifest, format, method, operator, channel and range settings.
- [x] Windows static conversion proof: three deterministic float32 calibration rows quantized a real MatMul graph into QDQ nodes; candidate loaded and ran on CPU; the release CLI/Rust supervisor completed and verified the candidate. This proves conversion and runtime compatibility, not accuracy feasibility or a speedup.
- [x] Deterministic comparison engine requires complete artifact, full accuracy, CPU hardware/runtime, benchmark configuration and latency evidence; hard constraints gate feasibility, ordering is median latency/size/ID, and near-tied candidates are returned for rebenchmark without selecting a winner. Four focused tests cover missing evidence, infeasible accuracy, stable tie ordering, near-tie finalist handling and terminal states.
- [x] Rust ONNX footprint scanner accounts for unique external tensor files, hashes their bytes, safely resolves references under the canonical model directory, validates offset/length ranges, and rejects malformed, missing, traversal, and oversized data. Candidate reports include relative locations, byte counts, hashes and size method without exporting absolute paths; candidate evaluation uses the complete total.
- [x] External-data proof on Windows: workspace format and warning-free Clippy passed; all 72 Rust tests passed and locked offline release build passed. Baseline CLI reported the pinned model at 26,143 ONNX bytes plus zero external bytes. A real externalized version of that classifier loaded in the native worker and evaluated the same 1,797 held-out rows; report counted the 2,467-byte ONNX protobuf plus one 23,840-byte `weights.bin`, recorded its SHA-256, and reproduced the same 0.6093489 empirical score.
- [x] SQLite schema v3 persists validated candidate evidence snapshots by experiment and candidate ID; Rust comparison records serialize/deserialize and can be listed in stable order after reopening the journal. Repeated saves upsert the snapshot, unknown experiments and mismatched IDs/states are rejected.
- [x] `quantforge compare --output DIR --experiment ID [--json]` loads persisted candidate snapshots, runs deterministic feasibility/ranking, persists updated outcomes and emits a machine-readable report; a CLI integration test verifies selection and state reload from SQLite.

## Not yet implemented

- [ ] Tauri desktop app.
- [ ] Connect general dataset manifests/adapters to evaluation and quantization (UCI baseline adapter still reads only the official test CSV file).
- [ ] Generalized static calibration dataset adapters and held-out accuracy integration; the current static input contract accepts fixed-shape float32 tensor files, and conversion alone does not establish candidate feasibility.
- [x] Explicit CLI recovery action marks interrupted journal entries; age-gated digest-object sweep removes unindexed objects under a SQLite write transaction. Stale incoming files are intentionally preserved.
- [ ] Baseline evaluator support for generic tasks and model formats, accuracy uncertainty reporting, candidate generation/evaluation/benchmark orchestration and Autopilot search (pinned-adapter candidate evaluation and comparison snapshot persistence exist).
- [ ] Desktop UI and reports, installers and clean-machine release smoke tests.

## Windows foundation verification status

Windows local verification passed with Cargo 1.99.0 (`x86_64-pc-windows-msvc`), CMake 4.4.4, Visual Studio 2022/MSVC 19.44.35229, and Windows SDK 10.0.26100. Latest Rust format and warning-free Clippy passed; all 41 workspace tests passed offline; release build passed. C++ was built with `/W4 /WX`; eight CTest cases passed against ONNX Runtime 1.30.0, including Identity-model load, output equality, benchmark report checks, and malformed file-backed evaluation/benchmark requests. A real ONNX Zoo MNIST model completed 1,797 UCI Optdigits examples and a 500-sample serial benchmark. The 124-byte generated Identity fixture verifies worker data flow, not production model support. The recorded benchmark is machine-specific and is not a performance claim. Elevated access was needed because Rust tools could not canonicalize the workspace path in the default sandbox. Linux support is deferred for this release target; an earlier WSL status check returned `E_ACCESSDENIED`.

## Immediate next task

**Next:** Implement `quantforge optimize` orchestration for the supported UCI adapter, using a static calibration contract with training-split inputs and the held-out test split. The pinned model's dynamic INT8 path rejects safely as no-op, so add a known quantizable classifier integration fixture or use the verified static path; persist baseline and candidate lifecycle/evidence and exercise comparison. Then add deterministic bounded candidate scheduling.

## Blockers / decisions pending

- Linux support is deferred by the current Windows-only release target. WSL invocation returned `E_ACCESSDENIED`; Linux verification is outside the current milestone.
- CMake 4.4.4 and ONNX Runtime 1.30.0 SDK are installed/provisioned per-user/local build tree; CMake is not available on this shell's PATH, so invoke its per-user WinGet executable or reopen an environment with the updated PATH. The .NET SDK is absent, but this was bypassed by checksum-verifying the official NuGet package using curl.
- Select license and dependency distribution strategy.
- Verify ONNX Runtime redistribution notices, VC++ runtime dependencies and offline release bundling.
- Recheck ONNX model provenance and licensing before any application packaging or redistribution; repository-wide license remains undecided.
- Baseline adapter uses UCI Optdigits held-out test data resampled to the ONNX Zoo MNIST input format. The observed score is cross-domain and must not be represented as standard MNIST accuracy.
- The baseline adapter rejects any model hash other than the exact pinned ONNX Zoo model. Complete size accounting applies only to that known single-file model, not arbitrary ONNX models.
- Accuracy uncertainty intervals are not computed; report labels the result as an empirical point estimate only.
- Decide platform-specific bundling of Python quantizer dependencies.

## Evidence log

| Date | Claim | Evidence |
|---|---|---|
| 2026-10-09 | Documentation plan created | Markdown files in this repository; no builds/tests asserted |
| 2026-10-09 | M0.1 implementation scaffold added | Windows format, Clippy, 6 tests and locked release build passed; schema JSON/TOML parse and `git diff --check` passed; Linux CI pending |
| 2026-10-09 | Core path containment helper added | Windows format, Clippy, 8 workspace tests and locked release build passed; traversal, absolute path and existing child path cases covered |
| 2026-10-09 | Candidate lifecycle enforced | Windows format, Clippy, 13 workspace tests and locked release build passed; full accuracy required before benchmarking or feasibility |
| 2026-10-09 | Deterministic candidate queue and duplicate suppression added | Windows format, Clippy, 16 workspace tests and locked release build passed; duplicate key retains all caller-supplied digest components |
| 2026-10-09 | CLI optimize configuration parser integrated | Windows format, Clippy, 22 workspace tests, release build and `git diff --check` passed; valid options are explicitly not executed yet |
| 2026-10-09 | Worker subprocess lifecycle implemented | Windows format, Clippy, 28 workspace tests and release build passed; process-tree fallback remains as documented |
| 2026-10-09 | Typed worker protocol v1 integrated | Windows format/Clippy and 32 workspace tests passed offline; release build and CLI smoke passed offline; request/response JSON Schema conformance verified |
| 2026-10-09 | Candidate fingerprints now compute SHA-256 component digests | 18 Autopilot tests and 13 core tests passed; streaming digest checked against byte hashing; full lint/format/release gates pending |
| 2026-10-09 | Windows C++ ONNX Runtime worker supports inspection, float32 inference and benchmark sampling | CMake 4.4.4 / MSVC 19.44 / Windows SDK 10.0.26100; ONNX Runtime 1.30.0 package SHA-512 verified; C++ /W4 /WX build and six CTest cases passed; no representative classification dataset or performance claim |
| 2026-10-09 | Rust worker protocol supervisor added | Rust format and Clippy passed; 36 workspace tests passed offline, including response parsing, stderr preservation and request-ID mismatch rejection; release build pending |
| 2026-10-09 | Windows CLI model inspection is integrated with the native worker | Full Rust suite: 37 tests passed, including real C++ ONNX Runtime load; six CTest cases passed; CMake install bundle includes worker, runtime DLLs, and license notices |
| 2026-10-09 | M0 Windows acceptance completed | Windows x64 MSVC Rust toolchain confirmed; all M0 source and tests pass locally; Linux is deferred |
| 2026-10-09 | UCI Optdigits baseline and real CPU benchmark path implemented | Commit `7079362`; Rust format/Clippy and 41 workspace tests passed offline; MSVC `/W4 /WX` build and eight CTest tests passed; release build passed; real 1,797-sample cross-domain top-1 run returned 1,095 correct; repeated 500-sample raw latency distribution persisted in ignored build output (machine-specific; no performance claim); accuracy uncertainty was not estimated |
| 2026-10-09 | Supported baseline model size boundary pinned | Commit `a47ae4b`; exact model hash mismatch rejected; Rust format/Clippy/tests and release build passed; full offline baseline rerun confirmed 26,143 ONNX bytes, zero external tensor bytes and `artifact_size_complete: true` for this model only |
| 2026-10-09 | Dataset manifest and deterministic calibration utilities added | Commit `b4b325a`; Rust format/Clippy passed, 48 workspace tests passed offline, release build passed; tests cover path traversal, duplicate IDs, content/ID overlap, seed replay, bounded selection, canonical hash replay, and changed input bytes |
| 2026-10-09 | SQLite experiment lifecycle journal added | Commit `1169b0e`; exact `rusqlite` 0.32.1 dependency resolved and locked; Rust format/Clippy passed; all 52 workspace tests and offline release build passed; persistent queued/running recovery verified after database reopen; CLI and artifact-index integration remain |
| 2026-10-09 | Content-addressed artifact store and SQLite v2 artifact roles added | Commit `d4b844c`; Windows format and warning-free Clippy passed; all 55 workspace tests and optimized release build passed offline; v1 migration, integrity verification, deduplication, forged-path rejection, and role-binding behavior tested |
| 2026-10-09 | CLI baseline lifecycle and artifact persistence integrated | Workspace format/Clippy/tests (56)/release build passed offline; fresh real run returned 1,095/1,797 and produced a succeeded journal plus verified source/report artifacts; stale worker failure was recorded as failed; dataset was fingerprinted without copying it |
| 2026-10-09 | Indexed unreferenced artifact pruning added | Core test proves only unreferenced indexed object is removed and referenced model remains verifiable; immediate SQLite write transaction serializes with attach; full format/Clippy, 57 workspace tests and release build passed offline |
| 2026-10-09 | Dynamic signed INT8 worker, Rust supervisor, CLI and standalone Windows package added | Rust format/Clippy, 60 workspace tests and release build passed; Python worker tests 6/6; hash-enforced Windows package smoke converted a real MatMul model offline with `PYTHONPATH` cleared; CLI independently verified candidate digest/size and native C++ worker loaded the result; static calibration and accuracy-constrained candidate validation remain incomplete |
| 2026-10-09 | Dynamic INT8 worker committed | Commit `44b6a04`; reran Rust format/Clippy/tests (60), optimized offline release build and six Python tests successfully; prebuilt standalone package smoke and CLI-to-native-worker integration verified earlier in this session |
| 2026-10-09 | Explicit interrupted-run recovery added | Commit `6a6ff73`; Windows format/Clippy, all 62 Rust workspace tests, optimized offline release build and diff check passed; recovery test covers queued/running failures, terminal event reasons, and preservation of succeeded runs; CLI rejects nonexistent journal |
| 2026-10-09 | Filesystem artifact orphan sweep implementation | Commit `a5ac364`; Windows format/Clippy, all 64 Rust workspace tests, optimized offline release build and diff check passed; focused core and CLI tests confirm an unindexed digest file is removed while a referenced artifact remains; malformed and temporary names remain |
| 2026-10-09 | Candidate evaluation path | Commit `9470d1e`; Rust format/Clippy, 64 workspace tests and release build passed; real CLI evaluation of the pinned model on the same held-out Optdigits split returned 1,095/1,797 and recorded 500 serial latency samples; this checks the adapter path, not candidate feasibility or quantization correctness; dynamic quantization safely rejected this model because it emitted no supported integer operators |
| 2026-10-09 | Reasoned candidate constraint evaluator | Windows format/Clippy, all 65 workspace tests, optimized offline release build and diff check passed; tests cover missing accuracy, invalid tolerance, the exact 1 pp boundary, accuracy rejection and oversize rejection |
| 2026-10-09 | Candidate artifact size safety | Windows format/Clippy, all 65 workspace tests, optimized offline release build and diff check passed; only the exact pinned single-file model reports complete size accounting; arbitrary candidates report size completeness false |
| 2026-10-09 | Static INT8 calibration contract and supervised CLI path | Windows `cargo fmt --check`, warning-free Clippy, all 66 workspace tests and locked offline release build passed; Python worker tests 8/8 passed; rebuilt standalone package passed dynamic and static QDQ smoke conversions; release CLI quantized a real MatMul fixture (3 calibration rows, 1,060-byte QDQ ONNX, SHA-256 checked), while a deliberate sample-ID overlap was refused before conversion. This proves conversion/runtime integration, not held-out accuracy feasibility or latency improvement. |
| 2026-10-09 | Deterministic candidate evidence comparison engine | Windows format check, warning-free workspace Clippy, all 70 Rust workspace tests and locked offline release build passed. Four focused tests cover feasible-only ranking, missing artifact size rejection, near-tie rebenchmark requirements, and exclusion of pending/failed/cancelled states. In-memory decision engine only; no candidate persistence or CLI search integration yet. |
| 2026-10-09 | ONNX external tensor data accounting | Commit `7798223`; Windows format, warning-free Clippy, all 72 Rust workspace tests and locked offline release build passed. Scanner regression tests cover external references, deduplication, malformed/missing data, traversal, and offsets. Baseline and actual externalized classifier evaluations through the native worker both covered the same 1,797 held-out rows; the external report counted 2,467 model bytes plus a hashed 23,840-byte `weights.bin`. |
| 2026-10-09 | Candidate comparison snapshot persistence | Commit `f55ec90`; Windows format, warning-free Clippy, all 74 Rust workspace tests and locked offline release build passed. SQLite schema-v3 snapshots roundtrip across reopen, upsert deterministically by candidate ID, and comparison records serialize back to the typed Rust evidence model; no candidate generation workflow invokes this persistence yet. |
| 2026-10-09 | Persisted comparison CLI | Commit `34f7e2c`; focused SQLite-to-CLI integration test passed; full Windows format, warning-free Clippy, all 75 Rust workspace tests, and locked offline release build passed. A real dynamic quantization probe against the pinned model returned the expected `UNSUPPORTED_MODEL` result because no supported INT8 nodes were generated; no-op rejection remains active. |

## Updating this file

Only mark items complete after checking the acceptance criteria in `ROADMAP.md`. Add test commands, commit/PR links and platform results to the evidence log as implementation progresses.
