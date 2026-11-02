# Packaged GUI acceptance attempt — 2026-11-02

## Build and environment

- Repository commit used for the application build: `231f34480aaa8baa27cd7ec7468b301e652c0df8` (`main`).
- OS: Windows NT `10.0.26300.0`, x64.
- Rust: `rustc 1.99.0`; Cargo `1.99.0`.
- Node.js `26.10.0`; npm `11.19.1`; Python `3.12.11`.
- Visual Studio 2022 Community developer tools `17.14.41`. CMake was unavailable on PATH and at the repository's expected portable location.
- Product version `0.1.0`. The Tauri desktop executable was built from this checkout. The CLI was built from locked source in offline mode. Existing native and quantization worker outputs were used; they were not rebuilt during this attempt.
- A separate ignored test package was staged under `build/gui-acceptance-20261102-01/packaged`: 228,222,773 bytes, 789 files in its manifest, and 136 x64 PE files. Desktop executable SHA-256: `D1291D68347C645FD9C202CE01777638E58A72D15E165FE89D2B30EE7FDE8C9A`. The canonical `releases/windows-x64` package was not touched.
- Frontend verification: lint passed, typecheck passed, Vitest 20/20 passed, and the production Vite build passed.
- No model fixture was imported. The small tracked fixture `native/benchmark-worker/tests/fixtures/tiny-classifier-1x3.onnx` was not used; no dataset or optimization was run.

## Isolation check

The test process was started with separate `APPDATA`, `LOCALAPPDATA`, `WEBVIEW2_USER_DATA_FOLDER`, `TEMP`, and `TMP` roots under the ignored test directory. Its experiment workspace was also separate and initially empty. The new WebView2 profile received files, while the experiment workspace remained empty and no SQLite experiment database was created.

The original WebView2 profile retained all 245 files. SHA-256 matched for all 232 readable files; size and modification metadata matched for the remaining 13 files that could not be read. All 68 repository `experiments.sqlite` files retained their original sizes and SHA-256 hashes. No original experiment database or benchmark evidence was intentionally opened for writing.

## Acceptance status

| Workflow | Result | Evidence / limitation |
|---|---|---|
| Application startup | PARTIAL | OS process was responsive and had window title `QuantForge`; no visual Overview or navigation inspection was possible. |
| Model import and inspection | NOT TESTED | No UI action was possible. |
| Dataset configuration | NOT TESTED | No UI action was possible. |
| Typed ONNX inference | NOT TESTED | No UI action was possible. |
| Autopilot, progress, cancellation, persistence | NOT TESTED | No experiment was run. |
| Candidate comparison | NOT TESTED | No experiment was run. |
| Operator profiler | NOT TESTED | No profile was run. |
| Graph Explorer | NOT TESTED | No graph interaction was possible. |
| Experiment history and reopen | NOT TESTED | No experiment was created. |
| Export, validation, reimport | NOT TESTED | No artifact was exported. |
| Error and empty states | NOT TESTED | No UI action was possible. |

The computer-use provider did not return the QuantForge window in its app/window inventory. A test-only isolation launcher required app-level approval through that provider; the approval timed out. The test did not fall back to the original WebView2 profile.

## Screenshots

No screenshots were captured. The window could not be selected by the available desktop automation provider, so no screenshot is presented as GUI evidence. This report records a partial attempt only; it does not establish interactive GUI acceptance.

## Follow-up

Repeat the acceptance workflows on a Windows desktop session where the isolated packaged application window can be targeted. Use a fresh app profile and experiment workspace, then save genuine screenshots for each completed screen.
