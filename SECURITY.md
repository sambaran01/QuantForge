# Security Policy

**Project status:** Pre-release; no supported production versions yet.

Do not open public issues containing exploitable vulnerabilities or sensitive model/data samples. Until a private security contact is configured, avoid submitting sensitive details publicly. Maintainers should add a security contact or private advisory workflow before the first release.

QuantForge processes untrusted ONNX files and dataset manifests locally. Threats include malformed protobuf, path traversal, malicious external-data paths, memory exhaustion, oversized tensors, and vulnerabilities in bundled native libraries. See `docs/engineering/SECURITY.md` for controls.
