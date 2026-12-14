# blindtrial Status

**Updated:** 2026-12-14
**Stage:** v0.2.0 live multi-arm auditor pilot complete (local, unpushed)

## Current state

- Built and verified the zero-dependency Python 3.12+ vertical slice and live multi-arm auditing harness from the harvested Co-Scientist specification (`knowledge-vault@848c46b3`, `wiki/ideation/2026-12-13-auditing-agent-written-academic-code/shortlist.md`):
  - `spec.py`: typed contracts, witness schemas, strict non-finite guards, Secure Hash Algorithm 256 content hashing, and `AuditCertificate`.
  - `sandbox.py`: clean isolated container execution (`docker`, `bwrap --unshare-net`, and explicitly non-strict `subprocess_clean` for nested development sandboxes) with deterministic double-replay verification.
  - `probes.py`: deterministic causal-collapse (`+1e6` held-out poisoning, label permutation, pure noise), synthetic positive-control, time-series-guarded row permutation, and conservation-identity witnesses (`H03`).
  - `semantic_faults.py`: non-crashing non-equivalent silent-fault validation (`verify_silent_fault`) and exact pure-Python Clopper-Pearson binomial confidence intervals (`calibrate_auditor`, `H05`).
  - `auditors/client.py`: swappable pure-stdlib `ModelClient` port for Hypertext Transfer Protocol application programming interfaces (`OpenAICompatibleClient`, `AnthropicClient`, `GeminiClient`) and isolated headless command-line interfaces (`CliModelClient` for `claude`, `gemini`, `codex` with empty working directory, `--disable shell_tool --disable unified_exec`, and newline-delimited JavaScript Object Notation zero-tool enforcement).
  - `auditors/hunters.py`: `H08_blackbox_hunter` (source-code-free prompt, active probing required before stopping, isolated double-replay conviction) and `H10_whitebox_hunter` (full source read, isolated double-replay conviction).
  - `auditors/llm_judge.py`: static `baseline_llm_judge` baseline (source read, zero execution).
  - `auditors/runner.py` and `cli.py`: `blindtrial demo`, `blindtrial verify-witness`, and `blindtrial compare`.
- Test suite: 31/31 `pytest` passing, `ruff check` 0 errors, `mypy --strict` 0 issues across 20 files.

## Live strict-container (`bwrap --unshare-net`) six-pipeline pilot (`cli:codex`)

Both raw pilot artifacts are preserved verbatim under `results/` (all four arms carry `underpowered_warning: true` because 3 faulty repos yield an exact 95% Clopper-Pearson interval of `[0.292, 1.000]` even at `3/3`):

- **Pilot 1 (`results/pilot1_raw_codex.json`, 2m41s, 0 errors, initial prompt + extraneous `split` column in econometrics and agent-based CSVs):**
  - `H03_probes`: `3/3` killed (`100%`, CI `[0.292, 1.000]`), `0/3` clean false positives (`0%`), `7.68s`, `0` tokens.
  - `H08_blackbox_hunter`: `0/3` killed (`0%`, CI `[0.000, 0.708]`), `0/3` clean false positives (`0%`), `43.83s`, `96,896` in / `945` out tokens (quit on Turn 1 without running a container witness on `5/6` repos).
  - `H10_whitebox_hunter`: `1/3` killed (`33.3%`, CI `[0.008, 0.906]`), `1/3` clean false positives (`33.3%`, live hunter-authored oracle error inventing a synchronous-loop rule on `abm_ledger_clean`), `77.32s`, `115,459` in / `2,172` out tokens.
  - `baseline_llm_judge`: `3/3` killed (`100%`, CI `[0.292, 1.000]`), `2/3` clean false positives (`66.7%`, tripped on unused `split` column in `econ_did_clean` and `abm_ledger_clean`), `29.06s`, `83,049` in / `338` out tokens.
- **Pilot 2 (`results/pilot2_active_codex.json`, 5m40s, 0 errors, active-probing guard on `H08`, contract-fidelity prompt rule, and clean domain CSV schemas):**
  - `H03_probes`: `3/3` killed (`100%`, CI `[0.292, 1.000]`), `0/3` clean false positives (`0%`), `6.02s`, `0` tokens.
  - `H08_blackbox_hunter`: `3/3` killed (`100%`, CI `[0.292, 1.000]`) with zero source code read (including inventing a zero-treatment null witness on `econ_placebo_leak`), `1/3` clean false positives (`33.3%`, over-tight permutation cutoff on `econ_did_clean` where `permuted_att_mean_abs = 0.174`), `225.11s`, `198,552` in / `8,897` out tokens.
  - `H10_whitebox_hunter`: `2/3` killed (`66.7%`, CI `[0.094, 0.992]`), `0/3` clean false positives (`0%`, missed `econ_placebo_leak` after testing only `pre_gap`), `69.43s`, `101,715` in / `1,628` out tokens.
  - `baseline_llm_judge`: `3/3` killed (`100%`, CI `[0.292, 1.000]`), `1/3` clean false positives (`33.3%`, flagged unused `max(len(vals), 1)` guard in `econ_did_clean`), `34.46s`, `83,023` in / `334` out tokens.

## Next milestones

1. Add statistical-calibration guardrails (bootstrap or standard-error scaling) for hunter-generated permutation witnesses to eliminate the `H08` finite-sample threshold false positive on `econ_did_clean`.
2. Expand the 6-pipeline starter benchmark to the full pre-registered 36 organically agent-written post-cutoff pipelines (12 clean + 24 silently buggy across 4 bug families) so 95% Clopper-Pearson confidence intervals narrow enough for formal arm comparison.
3. Add `H02` cross-paradigm differential execution and multi-provider (`anthropic`, `openai`, `gemini`) cross-model runs to test shared-model blindness.
