# Offline security and threat model

## Trust boundaries

User-provided ONNX files, external tensor data, calibration/validation manifests and worker output are untrusted. Native ONNX parsers and Python dependencies increase attack surface even when network access is disabled.

## Required controls

- Validate file types, sizes, paths, symlinks, model external-data references and tensor dimensions before execution where possible.
- ONNX artifact accounting scans protobuf metadata with bounded depth, field/reference counts, and 64 KiB metadata strings while seeking past tensor payloads. External-data locations must be relative and traversal-free, resolve below the canonical model directory to regular files, and contain every declared offset/length range. Unique canonical file paths are counted once; malformed, missing, oversized, or escaping references fail accounting.
- The core `resolve_existing_under` helper canonicalizes existing relative paths and rejects traversal, absolute paths and symlinks that resolve outside the authorized root. Call it before opening inputs or consuming worker-produced paths. It checks containment at resolution time; callers must keep the authorized directory private from concurrent untrusted modifications to avoid path replacement races.
- Restrict artifact writes to experiment-owned directories; reject path traversal and unsafe archive extraction.
- Launch workers with argument arrays (not interpolated shell commands), timeouts, process-tree termination, resource limits where available, and explicit working directories.
- The Rust worker runner accepts argument vectors, caps request/stdout/stderr bytes, captures exit status and diagnostics, and supports timeout/cancellation. Windows process-tree termination invokes `SystemRoot\System32\taskkill.exe` by absolute path; if it cannot run, cleanup falls back to the direct child process and descendants may remain.
- Keep worker dependencies pinned; scan dependency advisories and publish bundled license notices.
- Do not upload models, datasets or telemetry. Avoid implicit model downloads.
- Escape untrusted model/operator names in HTML reports and UI.
- Handle worker crashes and partial artifacts without corrupting experiment metadata.
- Document that native inference on untrusted models cannot be guaranteed safe merely by using a subprocess; stronger OS sandboxing is a future enhancement.

## Before public release

Establish private vulnerability reporting, threat-model review, dependency SBOM and cross-platform installer integrity checks.
