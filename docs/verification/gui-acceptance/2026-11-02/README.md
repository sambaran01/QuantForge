# Packaged GUI acceptance — 2026-11-02

## Result

The packaged Windows application was exercised through real Windows UI Automation. All required user-facing workflows listed below passed on a small synthetic image-classifier fixture. The initial computer-use provider could interact with Notepad but did not enumerate or attach to the QuantForge top-level window. The alternate `@oai/sky` Windows UIA provider discovered HWND 657932, its Tauri WebView document (`http://tauri.localhost/`), accessible controls, and native file dialogs. This isolates the earlier blocker to the first provider’s window discovery/attachment path; it does not establish why that provider omitted the window internally.

The test application was the packaged build at base source commit `e887b1c4dcc4730153d2e0d42c258281ad68dce7` plus the local frontend fix recorded below. The executable SHA-256 was `8406AD5A356FAB6DA097E39555E4CE8665ED3E5C1376BF5BAF79CD05C868C56B` (11,993,088 bytes), product version `0.1.0`. The window was captured at 1442 × 864. Test-only WebView2 remote-debugging arguments were bound to loopback for diagnosis; UIA performed the interactions, and no production debugging endpoint or configuration was added.

Environment: Windows NT 10.0.26300.0 x64; Rust/Cargo 1.99.0; Node.js 26.10.0; npm 11.19.1; Python 3.12.11; Visual Studio 2022 Community tools 17.14.41; ONNX Runtime 1.30.0 with CPUExecutionProvider. CMake was unavailable, and C++/Python worker source was not changed or rebuilt for this frontend fix; the package reused the existing verified worker outputs.

## Isolation and data protection

The launcher used distinct `APPDATA`, `LOCALAPPDATA`, `TEMP`, `TMP`, and `WEBVIEW2_USER_DATA_FOLDER` directories below the ignored GUI test output. Tauri app directories were also overridden for the test package. The important finding is that the experiment database is not selected by Tauri app-data: Rust lists experiments from `<selected workspace>/experiments.sqlite`, while the selected workspace is stored by the frontend. A fresh profile and an explicitly selected, newly created workspace were therefore required; environment-variable redirection alone would not prove database isolation.

The UI showed the isolated `workspace-image` store before the experiment was run. Its database was `build/gui-acceptance-20261102-03/isolated/workspace-image/experiments.sqlite`; after testing, a read-only SQLite query found one succeeded experiment and a linked operator-profile record. A second separate workspace contains the cancellation record. The initial isolated History was empty. No production experiment database was used for writes.

Protection checks recorded before and after the run found all 68 existing repository `experiments.sqlite` files unchanged by size and SHA-256. The original WebView2 profile retained all 245 files: 232 readable files matched by SHA-256 and the remaining 13 matched by size and modification metadata. The isolated run used a separate profile and workspace for model inputs, dataset staging, exports, temporary files, and history. No existing benchmark measurements or evidence files were modified.

The process was reported in Windows session 1. The OS owner/elevation query was denied by the environment, so same-user/elevation status was not independently established. This did not prevent UIA from identifying and interacting with the actual packaged window.

## Workflow results

All PASS rows below represent interaction with the packaged desktop application. Screenshots are authentic captures from that application, not a Vite page or mockup.

| Workflow | Result | Actual interaction and verification | Screenshot evidence |
|---|---|---|---|
| Startup, Overview, navigation, empty history | PASS | Launched packaged executable, observed Overview and navigated the application; isolated History began empty. | [Overview](final/01-overview.jpg), [empty history](final/07-experiment-history.jpg) |
| Model import and inspection | PASS | Selected the generated 288-byte image classifier through the native picker; UI inspection showed graph, tensors, shapes/types and operators. Fixture SHA-256: `e4f8022ba59f8f09f4a317828f0ed01420f091f7b72da2c491320c6fdb58ddc2`. | [vector model inspection](final/02-model-inspection.jpg), [image model inspection](final/04-image-model-inspection.jpg) |
| Dataset configuration | PASS | Configured a 32-image dataset with 26 calibration and 6 held-out samples, mappings and preprocessing; validation accepted the disjoint split. | [CSV dataset setup](final/03-dataset-setup.jpg), [image dataset setup](final/05-image-dataset-setup.jpg) |
| Typed inference | PASS | Ran ONNX Runtime CPU inference using the desktop action and typed JSON input. Returned float32 output shape [1,2], values approximately [0.10000002, 0.89999998]. | [typed inference](final/10-typed-inference.jpg) |
| Autopilot and candidate generation | PASS | Ran baseline evaluation and eligible static QDQ INT8 candidate generation/evaluation through the UI. The selected candidate was `static-int8-qdq-minmax`; fixture accuracy was 1.0 with 0 percentage-point delta. These tiny-fixture values are functional evidence, not a general model-quality claim. | [selected artifact](final/06-autopilot-selected-artifact.jpg), [candidate comparison](final/08-candidate-comparison.jpg) |
| Progress and cancellation | PASS | Observed a real in-progress Autopilot state, then used Cancel in a separate bounded run and observed cancellation in its own isolated workspace. | [progress](final/19-autopilot-progress-before-cancel.jpg), [cancelled](final/20-autopilot-cancelled.jpg) |
| Candidate comparison | PASS | Reopened baseline/candidate details and checked latency, accuracy, size, selection state and unavailable fields. Baseline/candidate p50 was 0.014/0.011 ms and p95 0.030/0.012 ms on this fixture; model size was 288/1,368 bytes. p99, throughput and memory were unavailable rather than shown as measured zero. Exported selected model SHA-256: `1297f337ecdc9bab2f3be40051a10b8ff716df3dd6ddfe749aebad053e84170b`. | [comparison](final/08-candidate-comparison.jpg), [baseline detail](final/09-candidate-baseline-detail.jpg) |
| Operator profiler | PASS | Ran typed operator profiling in the packaged app. Flatten and Gemm operator timing groups appeared and were searchable/filterable; graph-node linkage was shown where supported. Profiling output was persisted in the selected isolated workspace. | [operator/node link](final/11-operator-profiler-node-link.jpg), [fixed profile](final/25-profiler-fixed.jpg), [filter and graph search](final/26-profiler-filter-search.jpg) |
| Graph Explorer | PASS | Loaded the actual ONNX graph (2 nodes, 3 tensor edges), searched/highlighted a node, selected it and inspected node details. Clicked the zoom control, dragged the canvas to pan, and used Fit graph to restore the view. | [selected graph node](final/12-graph-explorer-selected-node.jpg), [filter/search](final/26-profiler-filter-search.jpg), [zoom, pan and fit](final/29-graph-zoom-pan-fit.jpg) |
| Experiment persistence and reopen | PASS | Closed and relaunched the packaged app with the same isolated profile, then reopened the completed report. Read-only SQLite verification found one succeeded experiment plus its operator-profile record. | [after restart](final/15-persistence-after-restart.jpg), [reopened report](final/16-persisted-report-reopened.jpg) |
| Export and reimport | PASS | Exported the selected candidate to an isolated ONNX path, validated it with the packaged ONNX checker, reimported it in the app and ran CPU inference. Reimport output was float32 shape [1,2]. | [export complete](final/13-export-complete.jpg), [reimport inference](final/14-exported-reimport-inference.jpg) |
| Error and validation states | PASS | Exercised missing dataset (Start disabled), empty dataset validation, invalid tensor mapping, invalid export destination, and a malformed ONNX file. The app surfaced the model-load error “Protobuf parsing failed” instead of crashing. | [missing dataset](final/27-autopilot-missing-dataset-disabled.jpg), [empty dataset](final/21-empty-dataset-validation.jpg), [invalid mapping](final/22-invalid-tensor-mapping.jpg), [invalid destination](final/23-invalid-export-destination.jpg), [invalid model](final/28-invalid-model-error.jpg) |

Screenshot 24 records the real profiler persistence defect before the fix; it is retained as regression context, not as a final passing state. Duplicate progress captures 17 and 18 are intentionally not included in the evidence index.

## Defect found and fixed

Profiling after switching experiment stores could inherit the prior Autopilot experiment and candidate identifiers from stale progress state. The typed profile was then persisted to an experiment that did not exist in the newly selected store. Workspace switching now clears workspace-scoped experiment/report/comparison/export/profile/progress/error state. Typed profiling uses the selected workspace, and only associates a profile with a currently active report; otherwise it records a baseline profile. A frontend regression test covers running Autopilot, switching stores, and profiling into the new store.

The actual packaged application was rebuilt after this fix and the typed-profile workflow passed. The red-state screenshot is [here](final/24-profiler-persistence-error.jpg); the repaired workflow is [here](final/25-profiler-fixed.jpg).

## Verification

- Frontend: Vitest 21/21 passed, TypeScript no-emit check passed, Biome lint passed, Vite production build passed.
- Desktop: production Tauri build/package completed; the packaged executable was launched and exercised as described above. Existing native and Python worker package outputs were reused; C++ and Python source were unchanged. The full benchmark suite was not run.
- Artifact: exported ONNX passed the packaged ONNX checker and was loaded by the native ONNX Runtime path after reimport.
- Evidence and data: 29 captures are present in this audit directory; the workflow index links 27 unique, relevant screenshots. Original SQLite stores and WebView2 profile integrity checks passed.
- Hosted CI: GitHub Actions run [#25](https://github.com/sambaran01/QuantForge/actions/runs/41500215374) for commit `82c1e0fd2ecb093bcf744aeeec8e86add4135677` completed successfully. Ubuntu passed frontend, platform-independent Python, Rust formatting/Clippy/tests, and release build; native Windows-specific steps were skipped by that job. Windows passed frontend checks, native worker build/integration, standalone quantization worker build, Rust formatting/Clippy/tests, and release build.
- GitHub repository visibility was verified as private after push. The pre-existing `AD releases/windows-x64.zip` index state remains untouched by these GUI changes.

## Limitations

The automation used the connected Windows UIA provider and has no checked-in standalone harness or GUI CI job. A developer reproducing this acceptance needs an interactive Windows session and a UIA-capable automation provider; this run used the provider available in the Codex desktop environment. The application owner/elevation query was denied. This GUI run establishes functional behavior for the small generated fixture only, not broad ONNX operator compatibility, representative accuracy, or performance.
