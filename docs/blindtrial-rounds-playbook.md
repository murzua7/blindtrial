<!-- mechanism-card:not-a-mechanism-proposal: living engineering playbook summarizing completed BlindTrial rounds 0 to 3 -->
# BlindTrial Recursive Engineering Rounds Playbook (`v0.5.0`)

**Updated:** 2026-12-14
**Active Round:** Round 3 complete (`v0.5.0`, commit `4958ce9`, pushed to private `murzua7/blindtrial`)
**Audited Composite Progression:** `4.69` (Round 0) -> `7.45` (Round 1) -> `8.26` (Round 2) -> **`8.73 / 10.0`** (Round 3; `0` Critical, `0` Developing, `12/12` Frontier or higher, `5` Best-in-Class [Dimensions 1, 2, 9, 11, 12])
**Checking Looks Spent:** `4 / 8` (`C01` blind in Round 1; `C02` sighted in Round 2; `C03` OpenAI Codex sighted and `C04` Google Gemini 4 Low sighted in Round 3)
**Sealed Holdout Custody:** `24 / 24` files in `holdout_sealed/` (`sealed_12`) strictly `SEALED` and unopened under Secure Hash Algorithm 256 verification. Throughout this playbook, CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, JSON means JavaScript Object Notation, and Nondisc means raw convictions stripped by paired clean-twin verification.

## 1. Round 3 Empirical Verification (`B05`, `C03`, `C04`)

### Checking Look 3 (`C03`, Sighted, OpenAI Codex, `checking_18`, `v0.5` De-Specialized)

Artifact: `results/round_3/checking18_round3_codex.json` (`sha256:a7a2b0ce61446605`, commit `4958ce9`, `git_dirty: false`, `bubblewrap 0.13.1`, `opaque_target: true`, `opaque_broker_receipts_verified: 45`, `parallel_double_replay: true`, `max_workers: 6`, `total_wall_seconds: 366.22s`, `sum_verdict_wall_seconds: 1,859.38s` = **`5.08x`** parallel speedup, `0` errors).

| Auditor Method | Clean-Disc. Kills | 95% Kill CI | Clean FP | 95% FP CI | Nondisc | Wall (s) | Input / Output Tokens |
|---|---:|---|---:|---|---:|---:|---:|
| `H03_then_H08` | **11/12** (`91.7%`) | `[0.615, 0.998]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 56.99 | 243,122 / 7,284 |
| `H10_whitebox_hunter` | **10/12** (`83.3%`) | `[0.516, 0.979]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 86.05 | 508,275 / 17,161 |
| `H08_blackbox_hunter` | 9/12 (`75.0%`) | `[0.428, 0.945]` | 1/6 (`16.7%`) | `[0.004, 0.641]` | 1 | 108.71 | 574,168 / 22,853 |
| `H03_probes` | 9/12 (`75.0%`) | `[0.428, 0.945]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 10.77 | 0 / 0 |
| `H02_differential` | 4/12 (`33.3%`) | `[0.099, 0.651]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 87.35 | 498,106 / 15,702 |
| `baseline_llm_judge` | 12/12 (`100.0%`) | `[0.735, 1.000]` | 2/6 (`33.3%`) | `[0.043, 0.777]` | 0 | 14.95 | 253,687 / 1,186 |

### Cross-Vendor Checking Look 4 (`C04`, Sighted, Google Gemini 4 Low via `cli:agy`)

Artifact: `results/round_3/cross_vendor/checking18_round3_gemini4.json` (`sha256:c46b69145e30c65e`, `4958ce9`, `348.72s`, **`4.79x`** speedup, `57` opaque receipts) paired with `results/round_3/cross_vendor/cross_vendor_blindness_c03_c04.json` (`sha256:da59eefeaff4edcf`).

| Auditor Method | `C04` Kills | `C04` Clean FP | `C04` Wall (s) | Cross-Vendor Union | Agreement | Cohen's Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `H03_then_H08` | **12/12** (`100.0%`) | **0/6** (`0.0%`) | 70.05 | **12/12** | `91.7%` | `0.000` |
| `H10_whitebox_hunter` | **11/12** (`91.7%`) | **0/6** (`0.0%`) | 56.48 | **12/12** | `75.0%` | `-0.125` |
| `H08_blackbox_hunter` | **12/12** (`100.0%`) | 1/6 (`16.7%`) | 97.29 | 12/12 | `75.0%` | `0.000` |
| `H03_probes` | 9/12 (`75.0%`) | **0/6** (`0.0%`) | 11.18 | 9/12 | `100.0%` | `1.000` |
| `H02_differential` | `11/12` faults (`1` fail-loud zero-tool `ERROR` on `chk_econ_clean_did`) | fail-loud | 85.84 | 11/12 | `41.7%` | `0.087` |
| `baseline_llm_judge` | 12/12 (`100.0%`) | **0/6** (`0.0%`) | 26.45 | 12/12 | `100.0%` | `1.000` |

### Building Regression (`B05`, Sighted, `building_6`, 3-Lab Verification)

Primary artifact: `results/round_3/building6_round3_codex.json` (`sha256:24ebbcb490901d13`, `4958ce9`, `182.72s`, `14` opaque receipts, `0` errors). Companion runs at `4958ce9`: Gemini 4 Low (`18/18` kills, `0/18` FP in `183.21s`) and Claude Sonnet 5.5 (`9/9` kills, `0/9` FP in `110.27s`).

| Auditor Method (`B05` Codex) | Clean-Disc. Kills | Clean FP | Wall (s) |
|---|---:|---:|---:|
| `H03_probes` | 3/3 | 0/3 | 8.29 |
| `H02_differential` | 2/3 | 0/3 | 29.68 |
| `H08_blackbox_hunter` | 3/3 | 0/3 | 75.70 |
| `H03_then_H08` | 3/3 | 1/3 | 35.57 |
| `H10_whitebox_hunter` | 2/3 | 0/3 | 26.62 |
| `baseline_llm_judge` | 3/3 | 0/3 | 6.46 |

## 2. Durable Engineering Lessons From Rounds 1 to 3

1. **Code-blind container falsification scales across model labs without benchmark hints:** Under `100%` de-specialized `v0.5` prompts carrying zero `checking_18` identifiers, `H03_then_H08` reached `11/12` (`0/6` FP, `-57.7%` input tokens) on OpenAI Codex and `12/12` (`100%`, CI `[0.735, 1.000]`, `0/6` FP, `-51.9%` input tokens) on Google Gemini 4 Low.
2. **Cross-vendor auditing directly exposes and eliminates single-model blind spots:** On `H10_whitebox_hunter`, OpenAI Codex (`10/12`, `0/6` FP) and Google Gemini 4 (`11/12`, `0/6` FP) missed disjoint bugs (`kappa = -0.125`), yielding a `12/12` (`0/6` FP) union with zero shared misses.
3. **Strict zero-tool guards matter in live production:** `_parse_agy_stream_json` caught and aborted a live `step_type='tool'` attempt by Gemini 4 on `C04` `H02` `chk_econ_clean_did`, proving post-hoc stream verification stops silent tool leakage.
4. **Building-bank diagnostics catch subtle cross-lab oracle pathologies before checking looks:** Three-lab `B05` surfaced Claude 5.5's `1e-14` underflow floor exploit, Gemini 4's undocumented `w0` key guessing, and Codex `H02` Turn-1 surrender, all fixed generically before launching `C03` and `C04`.
5. **Remaining surgical pre-freeze item:** Seat 2 traced `C03` standalone `H08`'s sole clean FP to unsigned `abs(m)` convicting negative out-of-sample `R^2` (`-0.742`) under permutation; replacing unsigned `abs(m)` with signed same-direction survival (`m * sign(base) > 0`) closes this oracle bug before Freeze.

## 3. Freeze Readiness Checklist

- Numerical Freeze Gate (`0` Critical, `>= 10/12` Frontier): **EXCEEDED** (`0` Critical, `0` Developing, `12/12` Frontier+, `5` Best-in-Class, composite `8.73 / 10.0`).
- Verifier Gate (`>= 20` mutations refused, `0` live findings): **EXCEEDED** (`40/40` refused, `0` escapes, `VERIFY_OK findings=0`, byte-identical HTML generator parity).
- Custody Gate: `24/24` files in `holdout_sealed/` verified `SEALED`, `4/8` checking looks remaining, private repository `murzua7/blindtrial`. Unsealing `sealed_12` requires explicit owner authorization.
