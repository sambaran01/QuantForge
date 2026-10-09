# QuantForge — UI Design System

## Design Philosophy

QuantForge uses a minimal, monochromatic desktop interface inspired by contemporary experimental design and professional engineering software.

The UI must feel precise, calm, technical, and premium without sacrificing usability.

## Visual Rules

- Default to a near-black background (`#050505`).
- Use white and neutral greys as the primary visual language.
- Avoid colorful gradients, excessive shadows, glassmorphism, and decorative dashboard cards.
- Use large rounded corners for primary surfaces and pill-shaped action buttons.
- Prefer generous spacing, thin borders, and clear typographic hierarchy.
- Keep navigation compact and consistent.
- Use color sparingly and only when it communicates meaningful states such as success, warning, or failure.
- Use a restrained motion system with reduced-motion support.

## Typography

- Interface: Geist or Inter.
- Technical values: JetBrains Mono.
- Headings: Medium weight, clean and minimal.
- Metrics: Large, tabular, easily comparable.
- Secondary labels: Muted grey with sufficient contrast.

## Interaction

- Every visible control must have a clear purpose.
- Hover states should be subtle.
- Long-running operations must expose progress, cancellation, and errors.
- Charts must support tooltips, keyboard navigation where practical, and precise values.
- The UI must remain usable without animation.

## Core Screens

1. Overview — model and experiment summary.
2. Models — import, inspect, and validate ONNX models.
3. Autopilot — configure constraints and monitor optimization.
4. Benchmarks — compare model variants and hardware performance.
5. Reports — inspect and export reproducible results.

## Non-Negotiable Principle

Minimalism must never hide essential ML engineering information. Accuracy, latency, model size, constraints, failure reasons, and experiment provenance must remain accessible and understandable.