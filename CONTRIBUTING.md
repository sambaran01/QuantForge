# Contributing to QuantForge

Read `AGENTS.md`, `STATE.md`, and `docs/development/GETTING_STARTED.md`. Open an issue describing expected behavior, supported platform, model fixture, and acceptance tests before broad architectural changes.

Use small focused PRs. Include tests, error paths, documentation updates and reproducibility notes. For benchmark changes, provide raw results and environment metadata; do not compare runs from different hardware as if controlled. Keep all workflows offline-capable and do not commit private models, proprietary datasets, generated binaries, secrets or large artifacts.

Suggested PR description: **Summary / Why / Files changed / Tests run / Platforms checked / Limitations / STATE.md changes**. Major architecture changes require an ADR in `docs/decisions/`.

See `CODE_OF_CONDUCT.md` and `SECURITY.md` for community and disclosure expectations.
