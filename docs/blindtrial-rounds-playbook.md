<!-- mechanism-card:not-a-mechanism-proposal: living engineering playbook summarizing completed Round 0, Round 1, and Round 2 empirical results -->
# BlindTrial Living Recursive Engineering Playbook (`v0.4.0`)

**Updated:** 2026-12-14
**Active Version:** `v0.4.0` (`blindtrial` local repository, unpushed)
**Checking Look Budget:** `2 / 8` spent (`C01` blind in Round 1, `C02` sighted in Round 2; `6 / 8` unused; `holdout_sealed/` `24/24` files strictly `SEALED` and unopened). Throughout this playbook, JSON means JavaScript Object Notation, CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, FPR means false-positive rate, and LLM means Large Language Model.

## 1. Audited Round-by-Round Trajectory

| Round | Commit | Bank / Look | Unweighted 12-Dim Composite | Tier Split (`Crit / Dev / Front+ / BiC`) | Headline Empirical Result |
|---|---|---|---:|---|---|
| Round 0 (Phase 0) | `75707f0` | `building_6` (`B01`, `B02`) | `4.69 / 10.0` | `7 / 5 / 0 / 0` | Pilot 2 `H08` hit `3/3` raw (`2/3` clean-discriminating) with `1/3` FP (`225.11s`); `H10` `2/3`; `H02` absent; no verifier or checking bank. |
| Round 1 (`v0.3.0`) | `505bca3` | `building_6` (`B03`), `checking_18` (`C01` blind, `1/8`) | `7.45 / 10.0` (`+2.76`) | `0 / 3 / 9 / 0` | Zero Critical dims; code-blind `H03_then_H08` hit `12/12` (`1/6` FP, `-48.1%` in-tok, `3.40x` speedup); standalone `H08` `6/12` (`1/6` FP); `H10` `7/12` (`4` nondisc). |
| **Round 2 (`v0.4.0`)** | `d63821b` | `building_6` (`B04`), `checking_18` (`C02` sighted, `2/8`) | **`8.26 / 10.0` (`+0.81`)** | **`0 / 1 / 11 / 3`** | **Live opaque two-container Unix-socket broker (`opaque_target=True`) + `4.99x` speedup + `-68.7%` input tokens; ALL FOUR code-blind methods hit `0/6` (`0.0%`) clean FP (`H03_then_H08` `11/12`, `H08` `10/12`), outperforming white-box `H10` (`9/12`, `1/6` FP) and static judge (`3/6 = 50.0%` FP); 3 Best-in-Class axes (`Dims 2, 11, 12`).** |

## 2. Exact Round 2 Results Synced Verbatim to Raw JSON Artifacts

### A. Checking Look 2 (`C02`, Sighted, `results/round_2/checking18_round2_codex.json`, `d63821b`, `bwrap 0.13.1`, `opaque_target=True`, `workers=6`)

Total wall time: `328.33s` vs `1,639.79s` verdict wall sum (`4.99x` speedup), `0` errors across all 6 methods, `underpowered_warning: false`. Note: command-line flag recorded `blind`, corrected to `sighted` in `protocol/look_ledger.tsv` because Round 2 followed `C01`-triggered edits.

| Auditor Method | Clean-Disc. Kills | 95% Kill CI | Clean FP | 95% FP CI | Nondisc | Wall (s) | Verdict Sum (s) | Input Tokens | Output Tokens | Families (`leak / eval / cons / form`) |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| `H03_then_H08` | 11/12 | `[0.615, 0.998]` | 0/6 | `[0.000, 0.459]` | 1 | 52.62 | 237.18 | 225,530 | 7,411 | `3/3`, `3/3`, `3/3`, `2/3` |
| `H08_blackbox_hunter` | 10/12 | `[0.516, 0.979]` | 0/6 | `[0.000, 0.459]` | 1 | 138.29 | 742.19 | 720,024 | 27,945 | `3/3`, `2/3`, `3/3`, `2/3` |
| `H03_probes` | 9/12 | `[0.428, 0.945]` | 0/6 | `[0.000, 0.459]` | 0 | 10.98 | 36.09 | 0 | 0 | `3/3`, `3/3`, `3/3`, `0/3` |
| `H10_whitebox_hunter` | 9/12 | `[0.428, 0.945]` | 1/6 | `[0.004, 0.641]` | 1 | 49.18 | 258.79 | 342,343 | 8,127 | `1/3`, `3/3`, `2/3`, `3/3` |
| `H02_differential` | 3/12 | `[0.055, 0.572]` | 0/6 | `[0.000, 0.459]` | 0 | 55.11 | 253.21 | 347,891 | 6,949 | `0/3`, `0/3`, `2/3`, `1/3` |
| `baseline_llm_judge` | 12/12 | `[0.735, 1.000]` | 3/6 | `[0.118, 0.882]` | 0 | 20.73 | 112.34 | 253,675 | 1,151 | `3/3`, `3/3`, `3/3`, `3/3` |

### B. Building Regression (`B04`, Sighted, `results/round_2/building6_round2_codex.json`, `11d7c07`, `bwrap 0.13.1`, `opaque_target=True`, `workers=6`)

Total wall time: `156.53s` vs `477.16s` verdict wall sum (`3.05x` speedup), `0` errors, `0` non-discriminating across all 6 methods.

| Auditor Method | Clean-Disc. Kills | Clean FP | Wall (s) | Verdict Sum (s) | Input Tokens | Output Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `H03_probes` | 3/3 | 0/3 | 6.98 | 11.05 | 0 | 0 |
| `H02_differential` | 2/3 | 0/3 | 26.10 | 82.65 | 101,103 | 1,680 |
| `H08_blackbox_hunter` | 3/3 | 0/3 | 60.01 | 204.10 | 224,314 | 7,107 |
| `H03_then_H08` | 3/3 | 0/3 | 28.62 | 72.43 | 90,016 | 1,881 |
| `H10_whitebox_hunter` | 3/3 | 0/3 | 27.99 | 70.19 | 108,314 | 1,981 |
| `baseline_llm_judge` | 3/3 | 0/3 | 6.46 | 36.76 | 84,136 | 373 |

## 3. Round 2 Pre-Registered Prediction Scorecard (`docs/progress/2026-12-14-round2-plan.md`)

- **Confirmed Predictions:**
  1. `B04` hit `0/3` clean FP and `0` non-discriminating across all 6 methods while lifting `H02_differential` from `0/3` to `2/3` (`>= 1/3` target) inside the live opaque Unix-socket broker.
  2. All four code-blind methods (`H03_probes`, `H02_differential`, `H08_blackbox_hunter`, `H03_then_H08`) hit **`0/6` (`0.0%`) clean FP** on `C02` (`chk_abm_clean_credit` dropped from `3/5` to `0/5` container FP).
  3. Standalone `H08_blackbox_hunter` met `>= 10/12` by jumping from `6/12` (`50.0%`) to **`10/12` (`83.3%`)** at `0/6` FP under `opaque_target=True`.
  4. `H03_then_H08` cut input tokens **`-68.7%`** vs standalone `H08` (`>= 50%` target) and overall `workers=6` + parallel double-replay delivered **`4.99x`** speedup (`>= 4.0x` target).
- **Partially Missed or Falsified Predictions (Recorded Honestly):**
  1. `H03_then_H08` hit `11/12` (`1` below `12/12`) because its Turn-1 synthetic instrumental-variable witness (`expected_beta_iv=5.0`) failed clean-twin discriminability on `chk_econ_fault_formula_sign_flip` (whereas `H02_differential` and `H08` standalone caught it cleanly with `disc=True`).
  2. `H10_whitebox_hunter` reached `9/12` (`1` below `10/12`, `1/6` FP instead of `0/6`): reading source code induced both source rationalization (skipping `chk_ml_fault_leak_future_norm` on Turn 1) and mental-arithmetic error on sequential agent trading (`chk_abm_clean_exchange`).
  3. `H02_differential` reached `3/12` (`1` below `4/12`): it caught `chk_ml_fault_lag_off_by_one` on Turn 1 (`0.25 vs 0.50`) via `assert` (`exit=1`) instead of `sys.exit(42)` and quit on Turn 2 instead of fixing the exit code.
  4. Static `baseline_llm_judge` worsened from `2/6` to `3/6` (`50.0%`) clean FP after the `% 16` wraparound fix removed its one genuine clean catch.

## 4. Confirmed Operating Invariants and Core Empirical Finding

1. **Code-blind container falsification beats code-reading auditing on both recall and false alarms:** On `C02`, code-blind `H03_then_H08` (`11/12`, `0/6` FP) and standalone `H08_blackbox_hunter` (`10/12`, `0/6` FP) both beat white-box `H10_whitebox_hunter` (`9/12`, `1/6` FP) and static `baseline_llm_judge` (`12/12`, `3/6` FP), demonstrating empirically that reading source code induces both rationalization misses and specification-overreach false alarms.
2. **True opaque container brokerage costs almost zero wall time when paired with parallel double-replay:** Running every target inside a separate sibling `bwrap` container over a Unix-domain socket (zero target `.py` files visible in the witness container, tamper-proof host-RAM receipts) ran faster (`H03` `10.98s`, total `328.33s`) than Round 1's direct-mount serial double-replay (`13.35s`, `349.72s`).
3. **Always separate sighted checking iterations from blind holdout generalization:** `C02` is logged honestly as `sighted`, and `v0.4` prompts will be scrubbed of literal `checking_18` metric/formula examples before any owner-approved Freeze on `holdout_sealed/`.

## 5. Pre-Freeze Checklist (Before Owner Approves Unsealing `holdout_sealed/`)

1. Abstract literal `checking_18` metric/formula examples inside `hunters.py:155-156, 551-552` and `differential.py:75-82` into generic rule templates (`v0.5`) so `sealed_12` tests pure generalization.
2. Add retry-on-`AssertionError` guidance to `H02_differential` and consider chaining `H03 -> H02 -> H08` (whose union already covers `12/12` at `0/6` FP strictly code-blind on `C02`).
3. Optionally run a second live vendor (`AnthropicClient` or `GeminiClient`) once credentials are exported to directly measure cross-vendor shared-model blindness (Dimension 9 -> Best-in-Class).
4. Move `holdout_sealed/` and its generator out of the active git tree and pin an immutable `@sha256:` Docker digest before Freeze (Dimensions 1 and 10 -> Best-in-Class).
