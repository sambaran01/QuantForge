# Native packaging and distribution

## Current target

Windows x64: an initial Tauri NSIS x64 installer can be built with `QuantForge.exe`, CLI, benchmark worker/runtime DLLs and quantizer worker resources. The installer artifact was generated locally (33.98 MiB), but Windows returned “Illegal System DLL Relocation” before a silent-install process started; installed launch and worker discovery are unverified. `scripts/windows/package-portable.ps1` stages the Tauri release executable, release CLI, native worker/runtime directory, and packaged quantization worker directory. It verifies all bundled PE files are x64 and writes a SHA-256 manifest. The default output is `dist/QuantForge-<version>-windows-x64-portable`; existing outputs are never overwritten. The package launched from outside the source tree and its bundled CLI/native/quantization workers completed a real pinned Optdigits `optimize` run and persisted comparison. The new default-output package's manifest hashes were rechecked after staging (134 files; 96 x64 PE files). This is not an installer or clean-machine validation. CLI binary name `quantforge.exe`.

The bundled makensis tool was identified as PE32/i386; its launch fails with “Illegal System DLL Relocation.” The matching setup executable also fails before process startup with the same message. Application Event Log access was denied and no independent official NSIS install was available on this host, so the failing DLL and root cause are unknown. Do not claim the NSIS workflow is repaired. The packaged UI's Overview and four destination screens rendered and navigation worked. Model selection in the native dialog, UI-driven experiment/progress/cancellation, and UI model/report export remain unverified. Clean-machine prerequisite testing and a network-isolated offline run are also unverified.

Linux x86-64 packages are deferred and are not part of current acceptance criteria. Preserve portable source and existing CI where practical.

## No Docker dependency

End users install a native package. Containers are optional for build/test environments, not a runtime prerequisite. No mandatory login, cloud API, model download or telemetry.

## Packaging checklist

- [ ] Build the desktop executable with the Tauri release command; a direct `cargo build` executable has not been accepted as a package input.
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
