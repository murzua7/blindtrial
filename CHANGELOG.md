# Changelog

All notable changes to BlindTrial are documented in this file.

## [1.0.0] - 2026-12-15

### Added
- Opt-in `prompt_version="v1.0"` contract-equivalence and unstated-convention rejection calibration across Stage 2 confirmation (`H08_confirm_H10`), white-box auditing (`H10`), and differential auditing (`H02`), reducing OpenAI Codex false positives without weakening genuine bug detection.
- Brand-new four-way disjoint, zero-tell (`0/12` allowlist exceptions under `m57`), 100% Open Source Initiative (OSI)-licensed 12-paper Round 6 blind holdout (`benchmarks_real12_r6/`, `4x3` domain-balanced across machine learning, econometrics, and multi-agent or operations-research optimization) evaluated across all three frontier vendors (OpenAI Codex, Google Gemini 4 Low, Anthropic Claude Sonnet 5.5).
- `overturned_witness_names` tracking on `SingleRepoAuditReport` so command-line and Hypertext Markup Language (HTML) audit reports clearly annotate Stage-2-overturned Stage-1 convictions as `CONVICT (overturned by Stage 2)`.
- `docker_image` logging on `BenchmarkComparisonReport` and single-threaded BLAS environment pinning (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) inside `_OpaqueTargetBroker` Docker target containers.
- Open-source release governance and packaging: Massachusetts Institute of Technology (MIT) `LICENSE`, `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, PyPI metadata/classifiers in `pyproject.toml`, and automated release gates in `tools/verify_blindtrial_deliverables.py` and GitHub Actions continuous integration (CI).

### Fixed
- Escalated `VerdictStatus.INCONCLUSIVE` deterministic probes (`H03`) to `H08` inside `_run_h03_then_h08` instead of returning early, passing only `PASS`-status probes as already cleared.
- Centralized active prompt-version detection in `differential.py` (`_is_active_prompt_version`) so `v0.9`, `v1.0`, and future `v1.x` versions never reset `min_probes_before_stop` to `0`.
- Sanitized personal workstation paths out of `protocol/rounds-config.yaml`.

## [0.9.0] - 2026-12-15

### Added
- Zero-friction researcher adoption layer (`blindtrial.toml`, `blindtrial init`, `blindtrial doctor`, `blindtrial audit --mode fast|standard|deep`, universal Python/R/Julia/shell container bridge, HTML certificate report with auditor turn traces, replayable witness export, reusable GitHub Action, and `docker/Dockerfile`).
- Universal contract-driven zero-token `H03` probes (`metric_bounds`, `prefix_invariant_metrics` with `prefix_cutoff_row`/`future_tail_fraction`, `is_row_order_invariant`), sandboxed parallel silent-fault precheck, tail-preserving traceback propagation, abstract syntax tree (AST) import-traced size-bounded Stage-2 source bundling, and `cli:agy --input-format stream-json` standard-input delivery.
- Unseen `4x3` domain-balanced 12-paper Round 5 blind holdout (`benchmarks_real12_r5/`) and stratified 64-paper pooled summary (audited at `9.36 / 10.0` across six independent review seats).

## [0.8.0] - 2026-12-14

### Added
- Two-stage `H08_confirm_H10` cascade (code-blind container discovery followed by container-verified source confirmation) and unseen 12-paper blind real-world holdout (`benchmarks_real12_blind/`).

## [0.7.0] - 2026-12-14

### Added
- 40 real open-licensed academic replication packages (`benchmarks_real40/`, 20 human-authored and 20 AI-authored), uncovering `5/40` genuine unmodified upstream bugs.

## [0.6.0] - 2026-12-14

### Added
- Single-shot locked Freeze evaluation on `holdout_sealed/` (`sealed_12`, permanently locked `SCORED_ONCE`) and initial 4-paper real-world replication benchmark (`benchmarks_real/`).

## [0.5.0] - 2026-12-14

### Added
- Opaque Unix-socket container target broker withholding source files during code-blind execution, parallel double-replay verification, cross-paradigm differential oracle (`H02`), and 3-vendor portability across OpenAI, Google, and Anthropic.
