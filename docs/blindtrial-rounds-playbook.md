<!-- mechanism-card:not-a-mechanism-proposal: living engineering playbook summarizing completed BlindTrial rounds 0 to Freeze v0.6.0 -->
# BlindTrial Recursive Engineering Rounds Playbook (`v0.6.0`)

**Updated:** 2026-12-14
**Active Milestone:** Single-Shot Sealed Holdout Freeze and Track B Real-World Replication Packages (`v0.6.0`, frozen auditor tag `v0.6.0-freeze-code` at `24aafa1`, Freeze runner `1b3e528`, real papers `72e9454`, zero post-unseal edits to `src/blindtrial/`)
**Audited Composite Progression:** `4.69` (Round 0) -> `7.45` (Round 1) -> `8.26` (Round 2) -> `8.73` (Round 3) -> **`8.84 / 10.0`** (Freeze `v0.6.0`; `0` Critical, `1` Developing [Dimension 5 `6.4`], `11` Frontier or higher, **`8` Best-in-Class [Dimensions 1, 2, 7, 8, 9, 10, 11, 12]**)
**Checking Looks Spent:** `4 / 8` (`C01` blind in Round 1; `C02` sighted in Round 2; `C03` OpenAI Codex sighted and `C04` Google Gemini 4 Low sighted in Round 3)
**Sealed Holdout Custody:** `24 / 24` files in `holdout_sealed/` (`sealed_12`) scored once at `1b3e528` (`F01_codex` + `F01_gemini4`) with all 24 cryptographic file digests unchanged and permanently locked `SCORED_ONCE`. Throughout this playbook, CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, JSON means JavaScript Object Notation, and Nondisc means raw convictions stripped by paired clean-twin verification.

## 1. Single-Shot Locked Freeze (`F01_codex`, `F01_gemini4`, `sealed_12`)

Artifacts: `results/freeze/sealed12_freeze_codex.json` (`1b3e528`, `279.90s`, `4.43x`, `37` receipts), `results/freeze/sealed12_freeze_gemini4.json` (`1b3e528`, `272.19s`, `4.11x`, `40` receipts), and `results/freeze/cross_vendor_blindness_freeze.json`.

| Auditor Method | `F01_codex` Kills | `F01_codex` FP | `F01_gemini4` Kills | `F01_gemini4` FP | Union | Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `H08_blackbox_hunter` | **8/9** (`88.9%`) | **0/3** (`0.0%`) | **8/9** (`88.9%`) | 1/3 (`33.3%`) | **9/9** | `-0.125` |
| `H10_whitebox_hunter` | 7/9 (`77.8%`) | 1/3 (`33.3%`) | **9/9** (`100.0%`) | **0/3** (`0.0%`) | **9/9** | `0.000` |
| `H02_differential` | `raw 4/9` (`err=1`) | `raw 1/3` | **7/9** (`77.8%`) | **0/3** (`0.0%`) | 7/9 | `0.372` |
| `H03_then_H08` | `raw 8/9` (`err=2`) | `raw 0/3` | `raw 8/9` (`err=2`) | `raw 0/3` | 8/9 | `1.000` |
| `H03_probes` | `raw 7/9` (`err=2`) | `raw 0/3` | `raw 7/9` (`err=2`) | `raw 0/3` | 7/9 | `1.000` |
| `baseline_llm_judge` | 8/9 (`88.9%`) | 1/3 (`33.3%`) | 9/9 (`100.0%`) | 0/3 (`0.0%`) | 9/9 | `0.000` |

## 2. Track B: Real-World Academic Replication Packages (`RP01_codex`, `RP01_gemini4`)

Artifacts: `results/real_papers/real_papers8_codex.json` (`268.80s`, `3.19x`, `10` receipts), `results/real_papers/real_papers8_gemini4.json` (`274.50s`, `2.92x`, `12` receipts), `results/real_papers/real_papers_summary.json` (`4` open-licensed papers: `2` human Massachusetts Institute of Technology (MIT) license + `2` AI-authored Sakana AI and Apache-2.0).

- **Stage 2 (Controlled Planted Silent Bugs):** Code-blind `H08_blackbox_hunter` hit **`4/4` (`100.0%`, `4/4` clean-discriminating, `0` errors)** on **BOTH** OpenAI Codex (`88.83s`) and Google Gemini 4 Low (`83.70s`), catching planted bugs on `2/2` human-authored papers and `2/2` AI-authored papers.
- **Stage 1 (Wild Unmodified Audit):** Code-blind Gemini 4 `H08` and Codex/Gemini 4 `H10` proved a real bug in unmodified Sakana AI `rl_lr_adaptation` (`best_val_loss = 1e9` causing `max_q = 99,999,999.9` on worsening loss), and Codex `H10` proved Kansoy 2026 `change()` step-0 denominator mismatch under uneven abstentions, while REPE ABM and SINDy passed cleanly (`baseline_llm_judge` on Codex false-alarmed on clean REPE ABM).

## 3. Round 3 Checking Bank Archive (`C03`, `C04`, `B05`)

### Checking Look 3 (`C03`, OpenAI Codex, `checking_18`)

Artifact: `results/round_3/checking18_round3_codex.json` (`sha256:a7a2b0ce61446605`, commit `4958ce9`, `366.22s`, `5.08x`, `45` opaque receipts, `0` errors).

| Auditor Method | Clean-Disc. Kills | 95% Kill CI | Clean FP | 95% FP CI | Nondisc | Wall (s) | Input / Output Tokens |
|---|---:|---|---:|---|---:|---:|---:|
| `H03_then_H08` | **11/12** (`91.7%`) | `[0.615, 0.998]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 56.99 | 243,122 / 7,284 |
| `H10_whitebox_hunter` | **10/12** (`83.3%`) | `[0.516, 0.979]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 86.05 | 508,275 / 17,161 |
| `H08_blackbox_hunter` | 9/12 (`75.0%`) | `[0.428, 0.945]` | 1/6 (`16.7%`) | `[0.004, 0.641]` | 1 | 108.71 | 574,168 / 22,853 |
| `H03_probes` | 9/12 (`75.0%`) | `[0.428, 0.945]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 10.77 | 0 / 0 |
| `H02_differential` | 4/12 (`33.3%`) | `[0.099, 0.651]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 87.35 | 498,106 / 15,702 |
| `baseline_llm_judge` | 12/12 (`100.0%`) | `[0.735, 1.000]` | 2/6 (`33.3%`) | `[0.043, 0.777]` | 0 | 14.95 | 253,687 / 1,186 |

### Building Regression (`B05`, `building_6`, 3-Lab Verification)

Primary artifact: `results/round_3/building6_round3_codex.json` (`sha256:24ebbcb490901d13`, `4958ce9`, `182.72s`, `14` opaque receipts, `0` errors).

| Auditor Method (`B05` Codex) | Clean-Disc. Kills | Clean FP | Wall (s) |
|---|---:|---:|---:|
| `H03_probes` | 3/3 | 0/3 | 8.29 |
| `H02_differential` | 2/3 | 0/3 | 29.68 |
| `H08_blackbox_hunter` | 3/3 | 0/3 | 75.70 |
| `H03_then_H08` | 3/3 | 1/3 | 35.57 |
| `H10_whitebox_hunter` | 2/3 | 0/3 | 26.62 |
| `baseline_llm_judge` | 3/3 | 0/3 | 6.46 |

## 4. Durable Lessons and Post-Freeze Backlog (For Future `v0.7.0`, Never Back-Ported to `sealed_12`)

1. **Same-sign null survival (`same_sign = (mean_s * base_val) > 0.0`) generalized out-of-sample:** Zero negative-`R^2` false positives on `sealed_ml_clean` on both vendors, lifting `F01_codex` `H08` to `8/9` at `0/3` FP.
2. **Why single-shot locked holdouts earn their keep (`build_pure_noise_witness` defect):** `sealed_12` caught a real bug in `build_contract_probes` (`build_pure_noise_witness` defaulted to `use_abs=True` with only 1 dataset execution under `NULL_SURVIVAL`), causing `err=2` on `sealed_ml`. Future `v0.7.0` work (never re-scored on `sealed_12`) should run baseline + pure noise (2 distinct input hashes) and enforce `same_sign` inside `build_pure_noise_witness`.
3. **Cross-vendor blindness replicated out-of-sample AND on real papers:** On `sealed_12`, Codex and Gemini 4 `H08` each caught `8/9` with disjoint misses (`kappa = -0.125`, union `9/9`). On real papers, Gemini 4 `H08` caught Sakana AI's `1e9` bug code-blind while Codex `H10` proved Kansoy's denominator mismatch.
4. **Queued `v0.7.0` hygiene items (post-Freeze only):** Key `compute_cross_vendor_blindness` on `(pair_name, repo_name)` so directories sharing `planted_fault` never collide, exclude errored verdicts from `shared_misses`, and wire `--require-digest-pin` into command-line Docker mode.
