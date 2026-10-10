# Native packaging and distribution

## Current target

Windows x64: an initial Tauri NSIS x64 installer can be built with `QuantForge.exe`, CLI, benchmark worker/runtime DLLs and quantizer worker resources. The installer artifact was generated locally (33.98 MiB), but Windows returned “Illegal System DLL Relocation” before a silent-install process started; installed launch and worker discovery are unverified. `scripts/windows/package-portable.ps1` stages the Tauri release executable, release CLI, native worker/runtime directory, and packaged quantization worker directory. It verifies all bundled PE files are x64 and writes a SHA-256 manifest. The default output is `dist/QuantForge-<version>-windows-x64-portable`; existing outputs are never overwritten. The package launched from outside the source tree and its bundled CLI/native/quantization workers completed a real pinned Optdigits `optimize` run and persisted comparison. The new default-output package's manifest hashes were rechecked after staging (134 files; 96 x64 PE files). This is not an installer or clean-machine validation. CLI binary name `quantforge.exe`.

The bundled makensis tool was identified as PE32/i386; its launch fails with “Illegal System DLL Relocation.” The matching setup executable also fails before process startup with the same message. Application Event Log access was denied and no independent official NSIS install was available on this host, so the failing DLL and root cause are unknown. Do not claim the NSIS workflow is repaired. Commit `b7cc661` fixes the recursive CLI discovery defect where case-insensitive `quantforge.exe` resolved to the desktop GUI. On a copy outside the repository, UI Automation verified all five screens, native ONNX file selection, and successful model inspection through the packaged CLI. The Start Autopilot button was visible and enabled, but no UI-created experiment was observed. The current Computer Use API can capture the window but its click operation fails before input with `foreground window did not report a process id` after refreshing the selected window. The React handler and Tauri command signature agree on the command and argument names; this does not establish that a real click reaches that handler. UI optimization/cancellation/comparison/export remain unverified. Native CTest passed 9/9 in Release configuration using an officially sourced, hash-verified CMake 4.4.4 MSI extracted under the temporary directory. Quantization Python tests passed 11/11 in a Python 3.12 venv using the hash-pinned worker requirements. Clean-machine prerequisite testing and network-isolated offline execution remain unverified.

Post-commit staging at `%TEMP%\QuantForge-0.1.0-windows-x64-portable-b7cc661` uses manifest source commit `99148d40423a68751eb747d1f3963fb5fe4d7bca`. All 134 manifest files were rechecked with no missing files or size/hash mismatches; all 96 PE files were x64. `QuantForge.exe` SHA-256: `1b24e43f83e5a8df06fdd02df707378664c455190a2fb19a1a1f61882e30d05e`. The packaged GUI was launched from outside the repository and a real ONNX model was selected through the native picker and inspected by the bundled CLI. The packaged CLI also completed a real 9-candidate Autopilot run and the persisted `compare` command reloaded its winner. Evidence output is in `%TEMP%\QuantForge-Packaged-Autopilot-99148d4`. This does not verify UI-triggered optimization, cancellation, model export, clean-machine use, network isolation, or installation.

Commit `8d2b40d` adds desktop progress terminal states, persisted comparison details, and selected-model export. The selected-model backend command reloads the persisted CLI comparison, permits only the selected feasible candidate, verifies the artifact digest/size, validates ONNX structure and ONNX Runtime loading, preserves verified external tensor files, and refuses overwrite. Frontend tests cover export IPC arguments, persisted comparison details, unavailable metrics, progress terminal states, and cancellation command dispatch. Root Rust (103 tests), desktop Rust (7 tests), frontend (5 tests), lint/typecheck/build, and Tauri `build --no-bundle` passed. Tauri output SHA-256: `8fca0e0fdc16ba74c1902f513d0125691962dc1544186f79ede967f03ce963c3`; it was copied over the GUI executable in `%TEMP%\QuantForge-UI-ModelExport-49c1443` while reusing the prior package's resources/workers. That external application stayed alive for six seconds and rendered its Overview. The current session's computer-use click API failed before delivering input (`foreground window did not report a process id`), so UI-triggered optimization/cancellation/comparison/export were not exercised. The temporary copy is not a release package: its resources are from the prior bundle, and no fresh manifest/hash inventory was generated for the new GUI build.

Linux x86-64 packages are deferred and are not part of current acceptance criteria. Preserve portable source and existing CI where practical.

## No Docker dependency

End users install a native package. Containers are optional for build/test environments, not a runtime prerequisite. No mandatory login, cloud API, model download or telemetry.

## Packaging checklist

- [x] Build the desktop executable with the Tauri release command (`npm run tauri -- build --no-bundle`); this confirms the Tauri release build, not package staging or runtime workflow completion.
- [x] Stage a portable directory with `scripts/windows/package-portable.ps1`; manifest hashes and x64 PE architecture were checked, and a copy outside the repository completed a real CLI optimization workflow. UI workflows and clean-machine portability remain unverified.
- [ ] Pin Rust, C++ toolchain, Node, ONNX Runtime and quantizer versions.
- [ ] Bundle quantizer Python interpreter/dependencies where licensing permits; do not require system Python.
- [ ] Bundle redistributable native libraries; verify licenses, notices, ABI and runtime search paths.
- [ ] Test Windows VC++ runtime and WebView2 requirements.
- [ ] Run offline clean-machine install, import, optimize and export smoke tests.
- [ ] Sign installers where feasible; publish SHA-256 checksums and release notes.
- [ ] Document CPU architecture/ISA support and unsupported platforms.
- [ ] Generate SBOM and dependency vulnerability scan before public release.

## Artifact naming convention

`QuantForge-<version>-windows-x64-setup.exe`. The name is planned and may change with packaging tools.
