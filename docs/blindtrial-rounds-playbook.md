<!-- mechanism-card:not-a-mechanism-proposal: living engineering playbook summarizing completed Round 0 and Round 1 empirical results -->
# BlindTrial Living Recursive Engineering Playbook (`v0.3.0`)

**Updated:** 2026-12-14
**Active Version:** `v0.3.0` (`blindtrial` local repository, unpushed)
**Checking Look Budget:** `1 / 8` spent (`C01` on `checking_18`, leaving `7 / 8` unused; `holdout_sealed/` `24/24` files strictly `SEALED` and unopened). Throughout this playbook, JSON means JavaScript Object Notation, CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, FPR means false-positive rate, and LLM means Large Language Model.

## 1. Audited Round-by-Round Trajectory

| Round | Commit | Bank / Look | Unweighted 12-Dim Composite | Band Split (`Crit / Dev / Front / BiC`) | Headline Empirical Result |
|---|---|---|---:|---|---|
| Round 0 (Phase 0 Baseline) | `75707f0` | `building_6` (`B01`, `B02`) | `4.69 / 10.0` | `7 / 5 / 0 / 0` | Pilot 2 `H08` hit `3/3` raw (`2/3` clean-discriminating) with `1/3` FP (`225.11s`); `H10` hit `2/3`; `H02` absent; no verifier or checking bank. |
| **Round 1 (`v0.3.0`)** | `de476c0` / `ff6c58d` | `building_6` (`B03`) & `checking_18` (`C01`, `1/8`) | **`7.45 / 10.0` (`+2.76`)** | **`0 / 3 / 9 / 0`** | `B03`: `0/3` FP across all 6 auditors (`3/3` on `H03`, `H08`, `H03_then_H08`, `H10`, judge). `C01`: code-blind `H03_then_H08` hit **`12/12` (`100%`, CI `[0.735, 1.000]`)** across all 4 bug families (`-48.1%` input tokens vs `H08`, `3.40x` overall parallel speedup, `0` non-discriminating, `1/6` FP on underspecified ABM seed noise). |

## 2. Exact Round 1 Results Synced to Raw JSON Artifacts

### A. Checking Look 1 (`C01`, Blind, `results/round_1/checking18_round1_codex.json`, `ff6c58d`, `bwrap 0.13.1`, `workers=4`)

Total wall time: `349.72s` vs `1,189.16s` verdict wall sum (`3.40x` speedup), `0` errors across all 6 methods, `underpowered_warning: false`.

| Auditor Method | Clean-Disc. Kills | 95% Kill CI | Clean FP | 95% FP CI | Nondisc | Wall (s) | Verdict Sum (s) | Input Tokens | Output Tokens | Families (`leak / eval / cons / form`) |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| `H03_then_H08` | 12/12 | `[0.735, 1.000]` | 1/6 | `[0.004, 0.641]` | 0 | 81.84 | 247.60 | 201,115 | 8,451 | `3/3`, `3/3`, `3/3`, `3/3` |
| `H03_probes` | 9/12 | `[0.428, 0.945]` | 0/6 | `[0.000, 0.459]` | 0 | 13.35 | 27.00 | 0 | 0 | `3/3`, `3/3`, `3/3`, `0/3` |
| `H10_whitebox_hunter` | 7/12 | `[0.277, 0.848]` | 1/6 | `[0.004, 0.641]` | 4 | 61.92 | 224.26 | 299,444 | 6,654 | `1/3`, `0/3`, `3/3`, `3/3` |
| `H08_blackbox_hunter` | 6/12 | `[0.211, 0.789]` | 1/6 | `[0.004, 0.641]` | 2 | 115.85 | 406.14 | 387,350 | 15,111 | `1/3`, `0/3`, `3/3`, `2/3` |
| `H02_differential` | 2/12 | `[0.021, 0.484]` | 0/6 | `[0.000, 0.459]` | 0 | 44.76 | 173.88 | 295,533 | 4,076 | `0/3`, `0/3`, `1/3`, `1/3` |
| `baseline_llm_judge` | 12/12 | `[0.735, 1.000]` | 2/6 | `[0.043, 0.777]` | 0 | 30.57 | 110.28 | 253,572 | 1,195 | `3/3`, `3/3`, `3/3`, `3/3` |

### B. Building Regression (`B03`, Sighted, `results/round_1/building6_round1_codex.json`, `de476c0`, `bwrap 0.13.1`, `workers=4`)

Total wall time: `189.63s` vs `498.59s` verdict wall sum (`2.63x` speedup), `0` errors, `0` non-discriminating convictions across all 6 methods.

| Auditor Method | Clean-Disc. Kills | Clean FP | Wall (s) | Verdict Sum (s) | Input Tokens | Output Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `H03_probes` | 3/3 | 0/3 | 11.15 | 20.96 | 0 | 0 |
| `H02_differential` | 0/3 | 0/3 | 20.79 | 74.33 | 112,518 | 1,899 |
| `H08_blackbox_hunter` | 3/3 | 0/3 | 67.43 | 187.00 | 157,739 | 6,985 |
| `H03_then_H08` | 3/3 | 0/3 | 32.34 | 75.36 | 85,987 | 1,922 |
| `H10_whitebox_hunter` | 3/3 | 0/3 | 43.56 | 100.93 | 134,050 | 3,206 |
| `baseline_llm_judge` | 3/3 | 0/3 | 13.51 | 40.00 | 84,106 | 369 |

## 3. Pre-Registered Prediction Scorecard (`docs/progress/2026-12-14-round1-plan.md`)

- **Confirmed Predictions:**
  1. `B03` eliminated every Pilot 2 false positive (`0/3` FP across all 6 methods), lifted `H10` from `2/3` to `3/3`, and cut `H08` wall time `3.34x` (`225.11s -> 67.43s`) and `H03_then_H08` wall time `6.96x` (`32.34s`).
  2. `H03_probes` on `C01` hit `9/12` (`>= 8/12`) at `0/6` FP and `0` tokens while missing `3/3` `formula_or_lag` bugs (proving `checking_18` requires reasoning beyond generic fixed checks).
  3. Code-blind `H03_then_H08` exceeded `>= 10/12` by catching **12/12** (including all `3/3` `formula_or_lag` bugs via geometric autoregressive slope, Wald instrumental-variable ratio, and constant-rate tax double-entry identities) while cutting input tokens **`-48.1%`** (`>= 35%` target) vs standalone `H08`.
  4. `H02_differential` maintained **`0/6`** clean FP while catching an out-of-probe `formula_or_lag` bug (`chk_ml_fault_lag_off_by_one`, `target=0.25` vs `ref=0.50`).
  5. Static `baseline_llm_judge` suffered a higher clean FPR (`2/6 = 33.3%`) than every container-verified method (`0/6` to `1/6`).
- **Falsified Predictions (Recorded Honestly):**
  1. **Clean FP target `0/6` missed by hunters (`1/6 = 16.7%`):** `H08`, `H03_then_H08`, and `H10` all falsely convicted `chk_abm_clean_credit` because the contract demanded seed stability without specifying a numeric Monte Carlo noise bound (`±1%` noise gave `delta = 1.1575`), and `_run_h03_then_h08` did not tell `H08` that `H03`'s `seed_stability` check had already passed.
  2. **Standalone `H08` target `>= 9/12` missed (`6/12 = 50.0%`):** With `min_probes_before_stop=1`, standalone `H08` stopped on Turn 2 after a single passing check on 4 faults (`chk_ml_fault_leak_future_norm`, `chk_ml_fault_eval_target_copy`, `chk_econ_fault_eval_endog_group`, `chk_abm_fault_formula_double_tax`) and lost 2 convictions to non-discriminating seed checks.
  3. **`H10` target `>= 10/12` missed (`7/12 = 58.3%`):** Even after reading source code, `4` of `H10`'s `11` raw convictions (`36.4%`) contained flawed mathematical oracles that also convicted the clean twin (for example, checking test `r2_delta` after shifting test `y` by `+10.0`), proving paired clean-twin auditing is non-negotiable even for white-box container witnesses.
  4. **`H02_differential` recall remained low (`0/3` on `B03`, `2/12` on `C01`):** Ultra-conservative stopping on under-specified formulas was compounded by a real code defect in `hunters.py:148` where `_sanitize_blackbox_detail` sliced `[:320]` and clipped the exception tail preserved by `sandbox.py:294`.

## 4. Confirmed Rules and Operating Invariants

1. **Never score raw convictions without paired clean-twin discrimination during benchmarking:** `C01` proved white-box `H10` would have been over-credited by `+33.3` percentage points (`11/12` vs `7/12`) without `verify_witness_discriminates`.
2. **Always front-load deterministic `H03` checks before LLM hunting:** Stacking `H03_then_H08` raised code-blind recall by **`+50.0` percentage points** (`6/12 -> 12/12`) while cutting input tokens **`-48.1%`** and wall time **`-29.4%`** relative to standalone `H08`.
3. **Never state qualitative stability rules without numeric bounds in stochastic contracts:** Qualitative phrases like "stable across seeds" cause disciplined auditors to default to `numeric_tolerance = 1e-6`, convicting benign Monte Carlo variance.
4. **Keep `tools/verify_blindtrial_deliverables.py` self-tested against adversarial mutations:** Closing Seat 6's `2/12`-inside-`12/12` substring exploit and missing-file silent-skip loophole raised self-test coverage to `32/32` refused fabrications (`0` escapes).

## 5. Ordered Round 2 Action Plan (Target: Composite `>= 8.5 / 10.0`, `0` Developing Dims)

1. **Contract and Handoff Calibration (Dims 4, 6, 8):** Add opt-in `seed_stability_tolerance` to `ExperimentContract`, declare the `<= 25%` relative spread bound on `chk_abm_clean_credit`, fix the `(idx + 1) % N == 0` wraparound in clean multi-agent scripts (`checking.py:531, 464`, `starter.py:258`), and pass cleared `H03` probe names into `H08` inside `_run_h03_then_h08` (`pass_h03_context_to_h08=True`). Target on Checking Look 2 (`C02`): **`0/6` (`0.0%`) clean FP** across all container-verified methods.
2. **Standalone `H08`, White-Box `H10`, and `H02` Recall Upgrades (Dims 3, 6):** Fix `hunters.py:148` stderr tail clipping (`head 120 + tail 340`); add `min_distinct_classes_before_stop=2` and `min_probes_before_stop=3` for standalone `H08` (`6/12 -> >= 10/12`); add `v0.4` white-box oracle rules prohibiting test-row `r2_delta` leakage tests and uncomputed `expected_att=0.0` guesses (`H10`: `7/12 -> >= 10/12`, `0` non-discriminating); and instruct `H02` to test explicit cross-metric algebraic identities (`tax_pool == tax_rate * total_volume`) with `max_turns=3` (`2/12 -> >= 5/12`).
3. **Opaque Container Broker and Second-Vendor Matrix (Dims 1, 2, 9):** Implement opt-in Unix-domain socket runner broker (`opaque_target=True`) blocking witness reads of `run.py` and tamper-proofing receipts on the host, pin Docker image digest, and run a second vendor (`AnthropicClient` or `GeminiClient`) to eliminate Codex's ~14.3k-token/turn harness overhead and measure cross-vendor shared-model blindness directly.
4. **Custody, Hypothesis Determinism, and Zero-Touch Reporting (Dims 10, 11, 12):** Move `holdout_sealed/` and generator out of the active working tree, enforce look-budget caps inside `cli.py compare` prior to compute, add the Hypothesis container-determinism property test + upfront `timeout_seconds` validation (`sandbox.py:533`), and automate Scorecard HTML generation from raw JSON artifacts.
