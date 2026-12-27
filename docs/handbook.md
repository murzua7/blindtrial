<!-- mechanism-card:not-a-mechanism-proposal: index page for the standalone BlindTrial Handbook PDF and LaTeX source -->
# The BlindTrial Handbook

A standalone plain-language handbook explaining the architecture, contract schema, cross-platform container isolation across Linux, macOS, and Windows, zero-token deterministic, static, and automatic-differentiation checks, two-stage code-blind auditing, batch courtrooms, signed patch proofs, pre-commit hooks, empirical validation across 76 academic papers and 500 open-source repositories, and a complete worked example for `blindtrial` (version `1.0.0`).

- [Download the handbook PDF](handbook/blindtrial-handbook.pdf)
- [View the LaTeX source](handbook/blindtrial-handbook.tex)
- [View the derived number provenance list](handbook/derived.txt)

## Sections covered

1. **Architecture and the Five-Step Verification Loop**: pure Python 3.12 standard-library core across 107 source files (25 core modules at 20,719 lines plus 82 static detector modules at 34,656 lines, 55,375 lines total) with strictly zero runtime dependencies.
2. **Contracts Without Reading Code**: `blindtrial.toml`, single `[target]` and multi-target `[[targets]]` suites, Python `module:function`, R, Julia, and custom command adapters, plus declarative `forbidden_globs` custody guards.
3. **Cross-Platform Isolation (Linux, macOS, and Windows)**: Linux `bwrap --unshare-net`, native macOS Seatbelt (`sandbox-exec`), Docker and Podman containers, directory-based opaque target communication across virtual machines, and honest zero-container `--isolation local` mode on Windows.
4. **Zero-Token Dynamic, Static, and Automatic-Differentiation Checks**: universal tabular and time-series probes, stateful conserving simulator probes, the five-probe differentiable-programming suite for JAX (Google's array computing and automatic-differentiation library), PyTorch, and NumPy via `blindtrial audit-module`, plus 18 Gold-Tier (80 Clean-Tier) pure-stdlib static detectors via `blindtrial scan` and `.pre-commit-hooks.yaml`.
5. **Two-Stage Code-Blind Discovery and Cold Confirmation**: why executable witnesses with anti-bluff target execution receipts outperform static language-model code review in both false-alarm control and silent-bug recall.
6. **Batch Courtrooms, Signed Patch Proofs, Pre-Commit Hooks, and GitHub Actions**: parallel double replay (`replay-suite`), before-and-after cure certificates (`verify-cure`), `.pre-commit-hooks.yaml`, and drop-in pull-request auditing (`uses: murzua7/blindtrial@v1`).
7. **Empirical Validation, Scope, and Recorded Blind Spots**: controlled evaluation across 76 published academic papers (54 open-source repositories) alongside the anonymized 500-repository Wild-500 empirical study, paired with explicit mechanical limits.
8. **Worked Example: From Unaudited Repository to Certified Patch**: a complete runnable walkthrough from `blindtrial init` and `blindtrial scan` through catching a silent defect and certifying its fix with `verify-cure`.
