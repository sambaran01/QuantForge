# Native packaging and distribution

## Current target

Windows x64: portable application directory or Tauri installer (`.exe` or `.msi`) with `QuantForge.exe`, benchmark worker, quantizer worker, ONNX Runtime DLLs and notices. CLI binary name `quantforge.exe`.

Linux x86-64 packages are deferred and are not part of current acceptance criteria. Preserve portable source and existing CI where practical.

## No Docker dependency

End users install a native package. Containers are optional for build/test environments, not a runtime prerequisite. No mandatory login, cloud API, model download or telemetry.

## Packaging checklist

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
