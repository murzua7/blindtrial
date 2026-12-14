<!-- mechanism-card:not-a-mechanism-proposal: offline Post-Round-3 six-seat adversarial audit synthesis, proposes no new model mechanism -->
# BlindTrial Post-Round-3 Six-Seat Offline Adversarial Audit Panel

**Date:** 2026-12-14
**Audited Release:** `v0.5.0` (commit `4958ce9`, `git_dirty: false`; `B05` 3-lab building runs; `C03` OpenAI Codex and `C04` Google Gemini 4 Low checking runs; pushed to private `murzua7/blindtrial`)
**Panel Structure:** Six independent read-only audit seats inspecting `src/`, `tests/`, `tools/generate_round_scorecard.py`, `tools/verify_blindtrial_deliverables.py`, `protocol/`, and raw JavaScript Object Notation (JSON) logs. Zero files inside `holdout_sealed/` were opened or read (`24/24` files verified `SEALED` via Secure Hash Algorithm 256 manifest only). Throughout this memo, CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, FPR means false-positive rate, and LLM means Large Language Model.

## 1. Audited Round 0 -> Round 1 -> Round 2 -> Round 3 Progression

Score tiers defined in `protocol/rounds-config.yaml`: Critical (`< 5.0`), Developing (`5.0` to `6.9`), Frontier (`7.0` to `8.9`), Best-in-Class (`>= 9.0`).
- **Round 0 Baseline (`75707f0`, `v0.2.0`):** `4.69 / 10.0` (`7` Critical, `5` Developing, `0` Frontier, `0` Best-in-Class).
- **Round 1 (`505bca3`, `v0.3.0`):** `7.45 / 10.0` (`+2.76`; `0` Critical, `3` Developing, `9` Frontier, `0` Best-in-Class).
- **Round 2 (`05d0507`, `v0.4.0`):** `8.26 / 10.0` (`+0.81`; `0` Critical, `1` Developing, `11` Frontier or higher, `3` Best-in-Class).
- **Round 3 (`4958ce9`, `v0.5.0`):** **`8.73 / 10.0`** (**`+0.47` vs Round 2, `+4.04` vs Round 0; `0` Critical, `0` Developing, `12/12` Frontier or higher, `5` Best-in-Class [Dimensions 1, 2, 9, 11, 12]**).

| Dim | Dimension Name | Seat | R0 | R1 | R2 | R3 | Delta (R3-R2) | R3 Tier | Key Audited Evidence and Remaining Gaps |
|---:|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | Container Isolation, Zero-Tool Enforcement and Host Immutability | Seat 1 | 5.4 | 7.6 | 8.8 | **9.1** | +0.3 | **Best-in-Class** | Opaque two-container `bwrap` broker verified `102/102` host-RAM receipts (`45` `C03` + `57` `C04`), added `@sha256` Docker digest-pin validator, and `_parse_agy_stream_json` caught and refused a live `step_type='tool'` attempt on `C04` `H02`. |
| 2 | Parallel Throughput, Wall Time and Token Efficiency | Seat 1 | 4.5 | 7.7 | 9.1 | **9.2** | +0.1 | **Best-in-Class** | Replicated both BiC bars across 2 labs: `C03` Codex `5.08x` speedup (`366.22s` vs `1,859.38s`) with `-57.7%` stack input tokens (`56.99s`); `C04` Gemini 4 `4.79x` speedup (`348.72s` vs `1,671.27s`) with `-51.9%` token cut (`70.05s`). |
| 3 | Code-Blind Hunter Recall (H08 Semantic Fault Kill Rate) | Seat 2 | 5.2 | 6.4 | 7.8 | **8.5** | +0.7 | Frontier | `100%` de-specialized `v0.5` prompts (zero `checking_18` identifiers) hit `12/12` (`100%`, CI `[0.735, 1.000]`) on both `H03_then_H08` and `H08` under Gemini 4 (`C04`) and `11/12` stack on Codex (`C03`). Held `< 9.0` by Codex standalone `H08` (`9/12`) and sighted status. |
| 4 | False-Positive Control and Hunter-Authored Oracle Calibration | Seat 2 | 3.2 | 5.8 | 7.6 | **7.8** | +0.2 | Frontier | Flagship `H03_then_H08` (`0/6` FP, `0` nondisc) and `H10` (`0/6` FP) cleared Frontier on both vendors while Codex static judge hit `2/6` FP. Docked by standalone `H08` `1/6` FP on both labs (`abs(m)` signed-null bug + boundary clamp) and `B05` Codex stack `1/3` FP. |
| 5 | Deterministic Check Coverage (H03) and Positive Controls | Seat 3 | 5.4 | 7.4 | 7.6 | **8.1** | +0.5 | Frontier | Added contract-driven composable `build_contract_probes` auto-gating 8 check types strictly from `ExperimentContract`; `H03` sustained `9/12` (`75.0%`), `0/6` FP, `0` nondisc, `0` tokens in `10.77s`/`11.18s`. Still `0/3` `formula_or_lag`. |
| 6 | White-Box (H10) and Cross-Paradigm Differential (H02) Complementarity | Seat 3 | 4.3 | 6.3 | 6.8 | **8.3** | +1.5 | Frontier | Eliminated sole Developing dim: generic `v0.5` + `--h10-min-probes 1` lifted `H10` to `10/12` (`83.3%`, `0/6` FP, `0` nondisc) on `C03` and `11/12` (`91.7%`, `0/6` FP) on `C04` (union `12/12`, `kappa = -0.125`); `H02` rose to `4/12` (`2/3` formula, `0/6` FP) on `C03` and `11/12` kills on `C04`. |
| 7 | Benchmark Statistical Power and Exact Binomial Calibration (H05) | Seat 4 | 5.3 | 8.0 | 8.2 | **8.4** | +0.2 | Frontier | Verified `underpowered_warning: false` across `C03` and `C04` (`H03_then_H08` CI `[0.615, 0.998]` / `[0.735, 1.000]`) plus automated cross-vendor agreement and Cohen's kappa matrix. Full 36-pipeline power awaits `sealed_12` Freeze. |
| 8 | Cross-Domain and Four-Family Silent-Fault Realism | Seat 4 | 4.8 | 7.6 | 8.3 | **8.4** | +0.1 | Frontier | Validated 4-family separation under strictly generic `v0.5` prompts across 3 frontier labs on `B05` and 2 labs on `C03`/`C04` (`H03` `0/3` vs `H08`/`H10` `3/3` on `formula_or_lag`). Held `< 9.0` by compact single-file scripts. |
| 9 | Multi-Provider Portability and Anti-Shared-Model-Blindness | Seat 5 | 4.8 | 7.4 | 7.9 | **9.1** | +1.2 | **Best-in-Class** | Shipped zero-tool `cli:agy` stream-JSON client, proved live 3-lab portability (OpenAI Codex, Google Gemini 4 Low `18/18` `0/18` FP, Anthropic Claude Sonnet 5.5 `9/9` `0/9` FP), and directly measured cross-vendor blindness on `checking_18` (`H10` `kappa = -0.125`, union `12/12`). |
| 10 | Anti-Overfitting, Look-Budget Discipline and Sealed Custody | Seat 4 | 4.5 | 8.3 | 8.6 | **8.9** | +0.3 | Frontier | Committed Round 3 plan (`4646bf3`) before compute, mechanically refused `--tag blind` in `check_look_budget` after prior checking looks, pushed private `murzua7/blindtrial` keeping `24/24` `holdout_sealed/` files `SEALED` (`4/8` looks spent). Note: `C04` ran `gemini-4-hydrogen-low` vs pre-registered `medium` after `B05` timed 2x faster with `18/18` `0/18` FP. |
| 11 | Codebase Hygiene, 1-to-1 Test Coverage and Numerical Safety | Seat 5 | 5.4 | 8.5 | 9.2 | **9.4** | +0.2 | **Best-in-Class** | `12/12` 1-to-1 tests, `78/78` pytest passing (`76` sandboxed + `2` live host `bwrap`), `ruff` `0`, `mypy --strict` `0` across 30 files, all 3 Hypothesis suites, plus `v0.5` prompt-hygiene, `cli:agy` zero-tool, Docker digest-pin, `build_contract_probes`, blind-tag, and cross-vendor tests. |
| 12 | Provenance Sync and Self-Tested Deliverable Verifier | Seat 6 | 3.5 | 8.4 | 9.2 | **9.6** | +0.4 | **Best-in-Class** | Fixed live GitHub Actions relative-path verifier bug, upgraded `verify_blindtrial_deliverables.py` to `40/40` planted fabrications refused (`m37`..`m40` incl. cross-vendor `kappa` recomputation, opaque receipts, and byte-identical generator parity), and auto-rendered Round 3 cross-vendor HTMLs. |

## 2. Audited Round 3 Six-Rival Matrix (Unweighted Mean Across 7 Matrix Dimensions)

| Rival Method | Dim 1 | Dim 2 | Dim 3 | Dim 4 | Dim 5 | Dim 6 | Dim 8 | Unweighted Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `blindtrial_stack` (`H03_then_H08`) | 9.1 | 9.3 | 9.1 | 8.3 | 8.1 | 8.6 | 8.8 | **8.76** |
| `h03_probes` (`H03_probes`) | 9.3 | 9.5 | 6.6 | 8.2 | 8.1 | 3.0 | 6.6 | **7.33** |
| `h10_whitebox` (`H10_whitebox_hunter`) | 7.7 | 7.8 | 6.8 | 7.7 | 2.0 | 8.2 | 8.2 | **6.91** |
| `h08_blackbox` (`H08_blackbox_hunter`) | 8.9 | 7.4 | 8.2 | 6.0 | 2.5 | 7.1 | 7.9 | **6.86** |
| `static_llm_judge` (`baseline_llm_judge`) | 3.4 | 7.9 | 4.5 | 4.0 | 0.5 | 4.5 | 5.6 | **4.34** |
| `unit_tests_only` (Exit-0 Smoke Only) | 2.5 | 8.0 | 0.5 | 5.5 | 1.0 | 0.5 | 1.0 | **2.71** |

## 3. Freeze Readiness Assessment (Owner Decision Gate)

All numerical Freeze Gate criteria in `protocol/evaluation_protocol.md` are exceeded with margin (`0` Critical, `0` Developing, `12/12` Frontier or higher, `5` Best-in-Class, `100%` de-specialized `v0.5` prompts, `40/40` verifier self-test, `4/8` checking looks remaining in reserve, `24/24` `holdout_sealed/` files strictly `SEALED`). Three surgical pre-freeze hygiene items remain optional before owner-approved one-shot scoring on `sealed_12`: (1) Seat 2's 1-line signed-null fix (`m * sign(base) > 0` instead of unsigned `abs(m)` in `hunters.py:134-135` and `probes.py:309-311`), (2) Seat 5's `compute_cross_vendor_blindness` error-surfacing guard + `_validate_max_turns` in `differential.py`, and (3) moving `holdout_sealed/` to an owner-managed external keeper outside the git tree.
