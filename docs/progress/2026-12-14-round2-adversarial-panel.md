<!-- mechanism-card:not-a-mechanism-proposal: offline Post-Round-2 six-seat adversarial audit synthesis, proposes no new model mechanism -->
# BlindTrial Post-Round-2 Six-Seat Offline Adversarial Audit Panel

**Date:** 2026-12-14
**Audited Release:** `v0.4.0` (`results/round_2/building6_round2_codex.json` at commit `11d7c07`, look `B04`; `results/round_2/checking18_round2_codex.json` at commit `d63821b`, look `C02`)
**Panel Structure:** Six independent read-only audit seats inspecting `src/`, `tests/`, `tools/generate_round_scorecard.py`, `tools/verify_blindtrial_deliverables.py`, `protocol/`, and raw JavaScript Object Notation (JSON) logs. Zero files inside `holdout_sealed/` were opened or read (`24/24` files verified `SEALED` via Secure Hash Algorithm 256 manifest only). Throughout this memo, CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, FPR means false-positive rate, and LLM means Large Language Model.

## 1. Audited Round 0 -> Round 1 -> Round 2 Progression

Score tiers defined in `protocol/rounds-config.yaml`: Critical (`< 5.0`), Developing (`5.0` to `6.9`), Frontier (`7.0` to `8.9`), Best-in-Class (`>= 9.0`).
- **Round 0 Baseline (`75707f0`, `v0.2.0`):** `4.69 / 10.0` (`7` Critical, `5` Developing, `0` Frontier, `0` Best-in-Class).
- **Round 1 (`505bca3`, `v0.3.0`):** `7.45 / 10.0` (`+2.76`; `0` Critical, `3` Developing, `9` Frontier, `0` Best-in-Class).
- **Round 2 (`d63821b`, `v0.4.0`):** **`8.26 / 10.0`** (**`+0.81` vs Round 1, `+3.57` vs Round 0; `0` Critical, `1` Developing [Dimension 6 = `6.8`], `11` Frontier+, `3` Best-in-Class [Dimensions 2, 11, 12]**).

| Dim | Dimension Name | Seat | R0 | R1 | R2 | Delta (R2-R1) | R2 Tier | Key Audited Evidence and Remaining Gaps |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | Container Isolation, Zero-Tool Enforcement and Host Immutability | Seat 1 | 5.4 | 7.6 | **8.8** | +1.2 | Frontier | Live opaque Unix-domain socket two-container `bwrap` broker (`opaque_target=True`: zero target `.py` files visible in witness container, host-RAM receipts enforced on both `run1` and `run2` across `61/61` live convictions). Held at `8.8` pending `@sha256:` Docker digest pin. |
| 2 | Parallel Throughput, Wall Time and Token Efficiency | Seat 1 | 4.5 | 7.7 | **9.1** | +1.4 | **Best-in-Class** | Cleared BOTH quantitative Best-in-Class bars on `C02` (`workers=6`, `parallel_double_replay=True`): `4.99x` overall speedup (`328.33s` vs `1,639.79s` verdict sum), `H03_then_H08` `-68.7%` input token cut vs `H08` (`52.62s` vs `138.29s`), `H03` dropped to `10.98s`, and `discriminability_seconds` logged. |
| 3 | Code-Blind Hunter Recall (H08 Semantic Fault Kill Rate) | Seat 2 | 5.2 | 6.4 | **7.8** | +1.4 | Frontier | Cleared Frontier under `opaque_target=True`: standalone `H08` jumped `6/12 (50.0%) -> 10/12 (83.3%, CI [0.516, 0.979], 0/6 FP)`, and `H03_then_H08` hit `11/12 (91.7%, CI [0.615, 0.998], 0/6 FP)`. Pre-Freeze cleanup will de-specialize `v0.4` prompt examples. |
| 4 | False-Positive Control and Hunter-Authored Oracle Calibration | Seat 2 | 3.2 | 5.8 | **7.6** | +1.8 | Frontier | Cleared Frontier: ALL FOUR code-blind auditors (`H03`, `H02`, `H08`, `H03_then_H08`) achieved `0/6 (0.0%)` clean FP on `C02` (`0/5` container FP on `chk_abm_clean_credit`) and `0/3` across all 6 auditors on `B04`, while static `baseline_llm_judge` hit `3/6 (50.0%)` FP. Held at `7.6` by `H10` `1/6` FP and 3 residual non-discriminating kills. |
| 5 | Deterministic Check Coverage (H03) and Positive Controls | Seat 3 | 5.4 | 7.4 | **7.6** | +0.2 | Frontier | Sustained `9/12 (75.0%)` at `0/6` FP, `0` non-discriminating, `0` tokens in `10.98s` on `C02` under opaque parallel replay; closed `pure_noise` and `row_permutation` conviction unit tests. Held `< 9.0` by `0/3` `formula_or_lag` and hand-wired check specs. |
| 6 | White-Box (H10) and Cross-Paradigm Differential (H02) Complementarity | Seat 3 | 4.3 | 6.3 | **6.8** | +0.5 | Developing | `H10` rose `7/12 (4 nondisc) -> 9/12 (75.0%, 1 nondisc, 3/3 formula_or_lag)`, `H02` rose `0/3 -> 2/3` on `B04` and `2/12 -> 3/12` (`0/6` FP) on `C02` uniquely catching `chk_econ_fault_formula_sign_flip`, stderr tail fixed, and `unique_kills_over_h03` logged. Held `< 7.0` because `H10` missed `>= 80% at 0% FPR` (`1/6` FP on `chk_abm_clean_exchange` + source rationalization on `chk_ml_fault_leak_future_norm`). |
| 7 | Benchmark Statistical Power and Exact Binomial Calibration (H05) | Seat 4 | 5.3 | 8.0 | **8.2** | +0.2 | Frontier | Verified `C02` Clopper-Pearson CIs (`underpowered_warning: false`), added `unique_kills_over_h03` attribution, and extended Hypothesis Clopper-Pearson invariants with `k` and `alpha` monotonicity. Full 36-pipeline power awaits `sealed_12` Freeze. |
| 8 | Cross-Domain and Four-Family Silent-Fault Realism | Seat 4 | 4.8 | 7.6 | **8.3** | +0.7 | Frontier | Closed both Round 1 P1 realism defects: explicit `seed_stability_tolerance=0.25` cut `chk_abm_clean_credit` container FPs `3/5 -> 0/5`, and fixed `(agent + 1 + step % (N - 1)) % N` wraparound in all 3 multi-agent templates. |
| 9 | Multi-Provider Portability and Anti-Shared-Model-Blindness | Seat 5 | 4.8 | 7.4 | **7.9** | +0.5 | Frontier | Closed URL userinfo stripping, Codex `turn.failed`/untyped-item refusal, Gemini `error`/mandatory-`stats` refusal, `_scrubbed_cli_env` secret tests, and mocked `CliModelClient.complete`. Held `< 9.0` until a second live model vendor runs. |
| 10 | Anti-Overfitting, Look-Budget Discipline and Sealed Custody | Seat 4 | 4.5 | 8.3 | **8.6** | +0.3 | Frontier | Added pre-run CLI look-budget gate (`--enforce-look-budget`), committed Round 2 plan `5b8e442` before compute, corrected `C02` ledger tag to `sighted` (`2/8` looks spent), and kept `24/24` `holdout_sealed/` files `SEALED`. Held `< 9.0` until holdout moves to an external keeper. |
| 11 | Codebase Hygiene, 1-to-1 Test Coverage and Numerical Safety | Seat 5 | 5.4 | 8.5 | **9.2** | +0.7 | **Best-in-Class** | `12/12` (100%) 1-to-1 tests, `71/71` passing (including 2 live host `bwrap` tests), `ruff` `0`, `mypy --strict` `0` across 30 files, all 3 Hypothesis suites live (Clopper-Pearson, JSON extraction, container determinism), upfront `timeout_seconds`/`max_turns`/`ReplayVerdict` guards, zero silent excepts. |
| 12 | Provenance Sync and Self-Tested Deliverable Verifier | Seat 6 | 3.5 | 8.4 | **9.2** | +0.8 | **Best-in-Class** | Zero-touch JSON-driven `tools/generate_round_scorecard.py` rendering Scorecard HTML + Round 2 Publication Report HTML, `.github/workflows/ci.yml` CI gate, and hardened `verify_blindtrial_deliverables.py` refusing `36/36` planted fabrications (`0` live findings). |

## 2. Audited Round 2 Six-Rival Matrix (Unweighted Mean Across 7 Matrix Dimensions)

| Rival Method | Dim 1 | Dim 2 | Dim 3 | Dim 4 | Dim 5 | Dim 6 | Dim 8 | Unweighted Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `blindtrial_stack` (`H03_then_H08`) | 8.8 | 9.2 | 8.4 | 7.9 | 7.6 | 8.0 | 8.5 | **8.34** |
| `h03_probes` (`H03_probes`) | 9.1 | 9.5 | 6.6 | 8.2 | 7.6 | 3.0 | 6.6 | **7.23** |
| `h08_blackbox` (`H08_blackbox_hunter`) | 8.6 | 7.2 | 7.6 | 7.6 | 2.5 | 7.2 | 7.8 | **6.93** |
| `h10_whitebox` (`H10_whitebox_hunter`) | 7.5 | 7.7 | 6.2 | 5.5 | 2.0 | 6.4 | 7.0 | **6.04** |
| `static_llm_judge` (`baseline_llm_judge`) | 3.2 | 7.9 | 4.5 | 2.0 | 0.5 | 3.5 | 4.8 | **3.77** |
| `unit_tests_only` (Exit-0 Smoke Only) | 2.5 | 8.0 | 0.5 | 5.5 | 1.0 | 0.5 | 1.0 | **2.71** |

## 3. Pre-Freeze Hygiene Checklist (Before Owner Signs Off on `sealed_12`)

1. **De-specialize `v0.4` prompt examples (`hunters.py:155-156, 551-552`, `differential.py:75-82`):** Replace literal `checking_18` metric/formula examples with domain-generic descriptions so `sealed_12` tests pure out-of-distribution generalization.
2. **Optional cross-vendor measurement (Dim 9 -> `>= 9.0`):** Run a second vendor (`AnthropicClient` or `GeminiClient`) alongside `cli:codex` once API credentials are configured.
3. **External sealed keeper (Dim 10 -> `>= 9.0`):** Move `holdout_sealed/` and its generator outside the active git tree before Freeze scoring; `protocol/evaluation_protocol.md` Freeze Gate (`0` Critical, `>= 10/12` Frontier) is already met numerically (`0` Critical, `11/12` Frontier+, `3` Best-in-Class) awaiting owner decision.
