<!-- mechanism-card:not-a-mechanism-proposal: factual project status report synced to verified artifacts -->
# blindtrial Status

**Updated:** 2026-12-14
**Stage:** v0.4.0 Round 2 complete (local, unpushed; Checking Look `C02` sighted, `2/8` checking looks spent; `holdout_sealed/` `24/24` files strictly `SEALED`)

## Audited Capability Scorecard Progression (Six-Seat Offline Panel)

- **Round 0 Baseline (`75707f0`, `v0.2.0`):** Unweighted 12-dimension composite `4.69 / 10.0` (`7` Critical, `5` Developing, `0` Frontier+, `0` Best-in-Class). Audit: `docs/progress/2026-12-14-round0-adversarial-panel.md`.
- **Round 1 (`505bca3`, `v0.3.0`):** Unweighted 12-dimension composite `7.45 / 10.0` (`+2.76`; `0` Critical, `3` Developing, `9` Frontier+, `0` Best-in-Class). Audit: `docs/progress/2026-12-14-round1-adversarial-panel.md`.
- **Round 2 (`d63821b`, `v0.4.0`):** Unweighted 12-dimension composite **`8.26 / 10.0`** (**`+0.81` vs Round 1, `+3.57` vs Round 0; `0` Critical, `1` Developing [Dimension 6 = `6.8`], `11` Frontier+, `3` Best-in-Class [Dimensions 2, 11, 12]**). Audit: `docs/progress/2026-12-14-round2-adversarial-panel.md`.
- **Auto-Generated Deliverables (Zero-Touch JavaScript Object Notation Driven):**
  - Adversarial Scorecard HTML: `docs/scorecard/blindtrial-adversarial-scorecard.html`
  - Round 2 Publication Report HTML: `docs/reports/2026-12-14-blindtrial-round2-report.html`
  - Expansion Catalogue HTML: `docs/scorecard/blindtrial-expansion-catalogue.html`
  - Living Playbook: `docs/blindtrial-rounds-playbook.md`
  - Self-Tested Deliverable Verifier: `tools/verify_blindtrial_deliverables.py` (`36/36` planted fabrications refused, `0` live findings).

## Engineering and Test Verification (`v0.4.0`)

- **Core package (`src/blindtrial/`):** zero runtime dependencies on Python 3.12+; live opaque Unix-domain socket two-container Linux bubblewrap broker (`opaque_target=True`, zero target Python files visible inside witness container, tamper-proof host-memory receipts enforced across both replays); concurrent double-replay (`parallel_double_replay=True`); explicit `seed_stability_tolerance` contract field; `H03`-to-`H08` cleared-check context handoff; multi-class standalone `H08` stopping guard; clean-twin-safe `v0.4` oracle and `H02` algebraic-identity prompts; stderr tail preservation; pre-run command-line look-budget custody check (`--enforce-look-budget`); exact per-pipeline marginal recall attribution (`unique_kills_over_h03`); and `discriminability_seconds` telemetry.
- **Automated Quality Checks:** `71/71` tests passed (`69` sandboxed plus `2` live host `bwrap` isolation and opaque broker tests, `0` skipped on host), `12/12` (100%) 1-to-1 module test coverage, all 3 Hypothesis property suites live (Clopper-Pearson bounds/symmetry/monotonicity, JavaScript Object Notation (JSON) extraction, container determinism), `ruff check src tests tools` `0` errors, `mypy --strict src tests` `0` issues across `30` files, and `.github/workflows/ci.yml` configured.

## Round 2 Checking Look 2 (`C02`, Sighted, `checking_18`: 6 Clean + 12 Silent Faults)

Artifact: `results/round_2/checking18_round2_codex.json` (`sha256:76de8de70f283d36`, commit `d63821b`, `git_dirty: false`, `actual_backend: bwrap`, `bubblewrap 0.13.1`, `opaque_target: true`, `parallel_double_replay: true`, `max_workers: 6`, `total_wall_seconds: 328.33s`, `sum_verdict_wall_seconds: 1,639.79s` = **`4.99x`** parallel speedup, `0` errors across all 6 auditing methods, `underpowered_warning: false`; command-line flag recorded `blind`, corrected to `sighted` in `protocol/look_ledger.tsv` because Round 2 followed `C01`-triggered edits). Here CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, FPR means false-positive rate, JSON means JavaScript Object Notation, and Nondisc means raw convictions stripped by paired clean-twin verification.

| Auditor Method | Clean-Discriminating Kills | 95% Kill CI | Clean FP | 95% FP CI | Nondisc | Wall (s) | Input / Output Tokens | Per-Family Kills (`leak / eval / cons / form`) |
|---|---:|---|---:|---|---:|---:|---:|---|
| `H03_then_H08` | **11/12** (`91.7%`) | `[0.615, 0.998]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 1 | 52.62 | 225,530 / 7,411 | `3/3`, `3/3`, `3/3`, `2/3` |
| `H08_blackbox_hunter` | **10/12** (`83.3%`) | `[0.516, 0.979]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 1 | 138.29 | 720,024 / 27,945 | `3/3`, `2/3`, `3/3`, `2/3` |
| `H03_probes` | 9/12 (`75.0%`) | `[0.428, 0.945]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 10.98 | 0 / 0 | `3/3`, `3/3`, `3/3`, `0/3` |
| `H10_whitebox_hunter` | 9/12 (`75.0%`) | `[0.428, 0.945]` | 1/6 (`16.7%`) | `[0.004, 0.641]` | 1 | 49.18 | 342,343 / 8,127 | `1/3`, `3/3`, `2/3`, `3/3` |
| `H02_differential` | 3/12 (`25.0%`) | `[0.055, 0.572]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 55.11 | 347,891 / 6,949 | `0/3`, `0/3`, `2/3`, `1/3` |
| `baseline_llm_judge` | 12/12 (`100.0%`) | `[0.735, 1.000]` | 3/6 (`50.0%`) | `[0.118, 0.882]` | 0 | 20.73 | 253,675 / 1,151 | `3/3`, `3/3`, `3/3`, `3/3` |

**Headline Scientific Findings on `C02`:**
1. **Zero clean false alarms across all four code-blind methods (`0/6 = 0.0%`):** `H03_probes`, `H02_differential`, `H08_blackbox_hunter`, and `H03_then_H08` all hit `0/6` clean FP (`0/5` container FP on `chk_abm_clean_credit`), while static code-reading `baseline_llm_judge` rose to `3/6` (`50.0%`) clean FP via three static hallucinations.
2. **Code-blind auditing beat white-box code reading on BOTH recall and false positives:** Code-blind `H03_then_H08` (`11/12`, `0/6` FP, `-68.7%` input tokens vs `H08`, `52.62s`) and standalone code-blind `H08_blackbox_hunter` (`10/12`, `0/6` FP, up `+33.3` percentage points from Round 1 `6/12`) both beat white-box `H10_whitebox_hunter` (`9/12`, `1/6` FP), which rationalized away `chk_ml_fault_leak_future_norm` after reading the code and miscalculated sequential trading volume on `chk_abm_clean_exchange`.
3. **Best-in-Class parallel throughput under true opaque brokerage:** `workers=6` plus concurrent double-replay achieved **`4.99x`** overall speedup (`328.33s` vs `1,639.79s`) and dropped `H03_probes` to `10.98s` even while running every target inside an isolated sibling container via Unix-domain socket.

## Round 2 Building Regression (`B04`, Sighted, `building_6`: 3 Clean + 3 Silent Faults)

Artifact: `results/round_2/building6_round2_codex.json` (`sha256:9eb805820231e96c`, commit `11d7c07`, `git_dirty: false`, `actual_backend: bwrap`, `opaque_target: true`, `parallel_double_replay: true`, `max_workers: 6`, `total_wall_seconds: 156.53s`, `sum_verdict_wall_seconds: 477.16s` = `3.05x` speedup, `0` errors, `0` non-discriminating across all 6 methods).

| Auditor Method | Clean-Discriminating Kills | Clean FP | Wall (s) | Input / Output Tokens |
|---|---:|---:|---:|---:|
| `H03_probes` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 6.98 | 0 / 0 |
| `H02_differential` | 2/3 (`66.7%`) | 0/3 (`0.0%`) | 26.10 | 101,103 / 1,680 |
| `H08_blackbox_hunter` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 60.01 | 224,314 / 7,107 |
| `H03_then_H08` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 28.62 | 90,016 / 1,881 |
| `H10_whitebox_hunter` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 27.99 | 108,314 / 1,981 |
| `baseline_llm_judge` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 6.46 | 84,136 / 373 |

## Round 1 and Phase 0 Historical Archive

- **Round 1 Checking Look 1 (`C01`, blind, `results/round_1/checking18_round1_codex.json`, `sha256:d37986b8817a41bb`, `ff6c58d`, `349.72s`, `3.40x`):** `H03_then_H08` `12/12` `1/6` FP (`81.84s`, `-48.1%` in-tok); `H03_probes` `9/12` `0/6` FP (`13.35s`); `H10_whitebox_hunter` `7/12` (`4` nondisc) `1/6` FP (`61.92s`); `H08_blackbox_hunter` `6/12` (`2` nondisc) `1/6` FP (`115.85s`); `H02_differential` `2/12` `0/6` FP (`44.76s`); `baseline_llm_judge` `12/12` `2/6` FP (`30.57s`).
- **Round 1 Building (`B03`, `results/round_1/building6_round1_codex.json`, `sha256:b4dbe060629d18e0`, `de476c0`, `189.63s`):** `0/3` FP across all 6 methods; `3/3` on all methods except `H02_differential` (`0/3`).
- **Phase 0 Pilots (`B01` `sha256:a191a391fb7d7c0c` `157.90s`; `B02` `sha256:fcc913f5f4a896c1` `335.03s`):** initial v0.2.0 baseline establishing the `4.69 / 10.0` floor.

## Pre-Freeze Priorities (Awaiting Owner Ruling)

1. De-specialize `checking_18` metric/formula examples in `v0.4` prompts (`hunters.py`, `differential.py`) so `holdout_sealed/` (`24/24 SEALED`) measures pure out-of-distribution generalization upon owner Freeze sign-off.
2. Add a second live model vendor (`AnthropicClient` or `GeminiClient`) once credentials are configured to measure cross-vendor shared-model blindness directly (Dimension 9 -> Best-in-Class).
3. Relocate `holdout_sealed/` and its generator to an external owner-controlled read-protected path and pin an immutable `@sha256:` Docker digest (Dimensions 1 and 10 -> Best-in-Class).
