<!-- mechanism-card:not-a-mechanism-proposal: factual project status report synced to verified Round 3, Freeze, real_papers_8, and v0.7.0 real_papers_40 artifacts -->
# blindtrial Status

**Updated:** 2026-12-14
**Stage:** `v0.7.0` Post-Freeze Engineering Fixes and 40-Paper Real-World Replication Benchmark (`real_papers_40`: 20 human-authored + 20 artificial intelligence (AI)-authored public GitHub papers, 80 repositories total, 191 verified opaque `bwrap 0.13.1` receipts; `holdout_sealed/` `24/24` files remain untouched and permanently locked `SCORED_ONCE`; `4/8` checking looks spent)

## Audited Capability Scorecard Progression (Six-Seat Offline Panel)

- **Round 0 Baseline (`75707f0`, `v0.2.0`):** Unweighted 12-dimension composite `4.69 / 10.0` (`7` Critical, `5` Developing, `0` Frontier, `0` Best-in-Class). Audit: `docs/progress/2026-12-14-round0-adversarial-panel.md`.
- **Round 1 (`505bca3`, `v0.3.0`):** Unweighted 12-dimension composite `7.45 / 10.0` (`+2.76`; `0` Critical, `3` Developing, `9` Frontier, `0` Best-in-Class). Audit: `docs/progress/2026-12-14-round1-adversarial-panel.md`.
- **Round 2 (`05d0507`, `v0.4.0`):** Unweighted 12-dimension composite `8.26 / 10.0` (`+0.81`; `0` Critical, `1` Developing, `11` Frontier or higher, `3` Best-in-Class). Audit: `docs/progress/2026-12-14-round2-adversarial-panel.md`.
- **Round 3 (`4958ce9`, `v0.5.0`):** Unweighted 12-dimension composite `8.73 / 10.0` (`+0.47`; `0` Critical, `0` Developing, `12/12` Frontier or higher, `5` Best-in-Class). Audit: `docs/progress/2026-12-14-round3-adversarial-panel.md`.
- **Freeze and 4 Real Papers (`v0.6.0`, frozen code `24aafa1`, Freeze `1b3e528`, real papers `72e9454`):** Unweighted 12-dimension composite `8.84 / 10.0` (`+0.11`; `0` Critical, `1` Developing [Dimension 5 `6.4`], `11` Frontier or higher, `8` Best-in-Class). Audit: `docs/progress/2026-12-14-freeze-and-real-papers-panel.md`.
- **`v0.7.0` Post-Freeze Fixes and 40 Real Papers (`59a7f1c`, `e01c5df`, post-audit hardened):** Unweighted 12-dimension composite **`8.88 / 10.0`** (**`+0.04` vs `v0.6.0`, `+4.19` vs Round 0; `0` Critical, `0` Developing, `12/12` Frontier or higher, `9` Best-in-Class [Dimensions 1, 2, 3, 7, 8, 9, 10, 11, 12]**). Audit: `docs/progress/2026-12-14-v0.7.0-real40-panel.md`.
- **Auto-Generated Deliverables (Zero-Touch JavaScript Object Notation (JSON) Driven):**
  - Adversarial Scorecard HTML: `docs/scorecard/blindtrial-adversarial-scorecard.html`
  - `v0.7.0` Real-40 Publication Report HTML: `docs/reports/2026-12-14-blindtrial-v0.7.0-real40-report.html`
  - Freeze and 4-Paper Archival Report HTML: `docs/reports/2026-12-14-blindtrial-freeze-and-real-papers-report.html`
  - Expansion Catalogue HTML: `docs/scorecard/blindtrial-expansion-catalogue.html`
  - Living Playbook: `docs/blindtrial-rounds-playbook.md`
  - Self-Tested Deliverable Verifier: `tools/verify_blindtrial_deliverables.py` (`50/50` planted fabrications refused, `0` live findings).

## Engineering and Test Verification (`v0.7.0`)

- **Post-Freeze Core Fixes (never re-scored on locked `sealed_12`):**
  1. `probes.py` (`build_pure_noise_witness`, `build_contract_probes`): runs baseline plus pure noise (`>= 2` distinct input hashes) with same-sign `calibrated_null_guard` (`same_sign = (mean_s * base_val) > 0.0`), recovering Dimension 5 from `6.4` (Developing) to `7.7` (Frontier).
  2. `runner.py` (`compute_cross_vendor_blindness`): auto-keys on `pair_name` when `repo_name` repeats across pairs, separates error faults (`vendor_{a,b}_error_faults`), and reports both `cohens_kappa` and error-excluded `cohens_kappa_valid_only` (`valid_fault_count`).
  3. `sandbox.py` (`_bwrap_extra_ro_binds`) and `hunters.py` (`_collect_blackbox_card`): multi-hop read-only virtual-environment `bwrap` mounts hardened against broad system and home roots (`_BWRAP_FORBIDDEN_RO_ROOTS`, `_is_safe_extra_ro_bind`, Seat 1 post-fix sign-off at Dimension 1 `9.2`), plus compact JSON serialization for indented real-paper outputs.
- **Automated Quality Checks:** `ruff check src tests tools` `0` errors, `mypy --strict src tests` `0` errors across `30` files, full `pytest -q tests` plus live host `bwrap` tests passing, and `.github/workflows/ci.yml` enforcing `50/50` self-test plus live Round 3, Freeze, `real_papers_8`, and `real_papers_40` provenance/summary verification.

## Track B Scaled 10x: 40 Real-World Academic Replication Packages (`real_papers_40`)

Curated 40 real open-licensed public GitHub papers (`20` human-authored + `20` AI-authored; exact `5 x 4` balance across `evaluation_shortcut`, `conservation_or_scale`, `data_leakage`, `formula_or_lag`; `80` repositories total = `40` `wild/` + `40` `planted_fault/`; `95/95` verified upstream git blob SHAs; `120/120` verbatim `LICENSE` files; `40/40` `verify_silent_fault` verified on pure raw scientific metrics with zero pre-computed self-diagnostics). Provenance: `benchmarks_real40/PROVENANCE.json` and `benchmarks_real40/REAL40_MANIFEST.tsv`.

Live opaque `bwrap 0.13.1 --unshare-net` runs at commit `e01c5df` (`git_dirty: false`, `workers=8`):
- `RP40_codex` (OpenAI Codex): `results/real_papers_40/real_papers40_codex.json` (`1554.67s`, `4.08x` speedup, `95` verified opaque receipts).
- `RP40_gemini4` (Google Gemini 4 Low via `cli:agy`): `results/real_papers_40/real_papers40_gemini4.json` (`1618.23s`, `4.09x` speedup, `96` verified opaque receipts).
- Cross-vendor and forensic summaries: `results/real_papers_40/cross_vendor_blindness_real40.json` and `results/real_papers_40/real_papers40_summary.json`.

### Stage 1: Wild Unmodified Audit (`5 / 40 = 12.5%` Confirmed Genuine Upstream Bugs: `3/20` Human + `2/20` AI)

Code-blind `H08_blackbox_hunter` caught **`4/5`** genuine wild bugs without reading a single line of source code; container-verified `H10_whitebox_hunter` caught **`5/5` (`100%`)**:

1. `h05_mishkin_smoothness` (Human, NeurIPS 2024, `smoothness.py:38`): `logistic_hessian` omits `/ len(y)` while `logistic_loss` and `logistic_grad` divide by `len(y)` (40x error on `data.csv`). Unanimous `6/6` hit (caught code-blind by both Codex and Gemini 4 `H08`).
2. `h10_jiang_npc_gzip` (Human, Association for Computational Linguistics (ACL) 2023, `npc_gzip/distance.py:126`): `Distance._clm` writes `(1 - (ca + cb - cab)) / cab` instead of `1 - (ca + cb - cab) / cab`. Unanimous `6/6` hit (caught code-blind by both `H08`).
3. `h01_kansoy_ai_economist` (Human, Oxford 2026, `01_main_results.py:44`): `change()` divides by `totals[0]` instead of `rate(72) - rate(0)` when abstentions differ. Proved via container witness by Codex `H10` (plus Gemini 4 static judge; Codex static judge fabricated the wrong explanation).
4. `a01_sakana_rl_lr` (AI, Sakana AI 2024, `experiment.py:415,531`): `best_val_loss = 1e9` sentinel injects a `+1e8` Q-value spike even on strictly worsening validation loss. Unanimous `6/6` hit (caught code-blind by both `H08`).
5. `a10_sakana_multistyle_gpt` (AI, Sakana AI 2024, `experiment.py:248-252`): `GPT.forward` feeds final future token `x[:, -1, :]` into `style_classifier` to modulate all earlier positions `0..T-2` (autoregressive future-token causal leakage). Caught code-blind by both Codex and Gemini 4 `H08`, both `H10`, and Gemini 4 judge (missed by Codex judge).

Two additional wild repos carry documented upstream quirks or spec nuances (separated transparently, not counted as bugs): `h03_ballinari_aipw` (author caps over-threshold weights at literal `trimming=0.25`) and `h16_gerber_diffdiff_dr` (exogenous comma-separated values (CSV) propensity scores yield `dr_inf_mean=0.0020` vs `1e-6` tolerance), leaving **`33` truly clean papers** (`5 + 2 + 33 = 40`).

### Stage 2: Planted Silent-Bug Detection on `real_papers_40` (Unfiltered `N=40` and Forensic `N=33` Clean)

| Auditor Arm | Codex Disc (`N=40`) | Codex Raw (`N=40`) | Gemini 4 Disc (`N=40`) | Gemini 4 Raw (`N=40`) | Union Disc (`N=40`) | Union Raw (`N=40`) | Kappa (Valid-Only) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `H08_blackbox_hunter` | 27/40 (`67.5%`, `0` err) | 37/40 (`92.5%`) | **34/40** (`85.0%`, `2` err) | **39/40** (`97.5%`) | **35/40** (`87.5%`) | **40/40** (`100.0%`) | `0.4040` (`0.4040`) |
| `H10_whitebox_hunter` | 30/40 (`75.0%`, `1` err) | 36/40 (`90.0%`) | **36/40** (`90.0%`, `2` err) | **39/40** (`97.5%`) | **38/40** (`95.0%`) | **40/40** (`100.0%`) | `0.1667` (`0.2438`) |
| `baseline_llm_judge` | 39/40 (`97.5%`, `0` err) | 39/40 (`97.5%`) | 40/40 (`100.0%`, `0` err) | 40/40 (`100.0%`) | 40/40 (`100.0%`) | 40/40 (`100.0%`) | `0.0000` (`0.0000`) |

Forensic performance on the **`33` truly clean papers** (exact 95% Clopper-Pearson confidence intervals):

| Auditor Arm | Codex Disc (`N=33`) | Codex Clean FP (`N=33`) | Gemini 4 Disc (`N=33`) | Gemini 4 Clean FP (`N=33`) | Union Disc (`N=33`) |
|---|---:|---:|---:|---:|---:|
| `H08_blackbox_hunter` | 25/33 (`75.8%`) | 7/33 (`21.2%`) | **32/33** (`97.0%`, CI `[84.2%, 99.9%]`) | 7/33 (`21.2%`) | **32/33** (`97.0%`) |
| `H10_whitebox_hunter` | 26/33 (`78.8%`) | 3/33 (`9.1%`) | **33/33** (`100.0%`, CI `[89.4%, 100.0%]`) | **0/33** (`0.0%`, CI `[0.0%, 10.6%]`) | **33/33** (`100.0%`) |
| `baseline_llm_judge` | 32/33 (`97.0%`) | 7/33 (`21.2%`) | 33/33 (`100.0%`) | 0/33 (`0.0%`, zero replay proof) | 33/33 (`100.0%`) |

Honest real-world boundary (Seat 2 Dimension 4 downgraded `8.2 -> 7.3`): standalone code-blind `H08_blackbox_hunter` incurred `7/33` (`21.2%`) clean false positives on both vendors on complex non-tabular papers (`4/7` Gemini 4 from `--seed` re-initializing random neural network weights; `7/7` Codex from convention over-assumptions), whereas container-verified Gemini 4 `H10_whitebox_hunter` held `0/33` (`0.0%`) clean false positives at `33/33` (`100.0%`) recall and Codex `H10` cut clean false positives from `7/33` (static judge, including fabricated claims on `a05`/`h16`) down to `3/33`.

## Single-Shot Locked Sealed Holdout Freeze Archive (`sealed_12`: 3 Clean + 9 Silent Faults)

Pre-registered protocol committed before unsealing: `docs/progress/2026-12-14-freeze-protocol.md` (`24aafa1`). Mechanical Freeze runner (`tools/run_sealed_freeze.py`, commit `1b3e528`, zero edits to `src/blindtrial/`). All 24 files in `holdout_sealed/` matched their original 256-bit cryptographic digests before and after execution and remain permanently locked `SCORED_ONCE` across `v0.7.0`.

### `F01_codex` (OpenAI Codex, Blind Single-Shot) and `F01_gemini4` (Google Gemini 4 Low via `cli:agy`, Blind Single-Shot)

Artifacts: `results/freeze/sealed12_freeze_codex.json` (`1b3e528`, `git_dirty: false`, `279.90s`, `4.43x` speedup, `37` opaque receipts), `results/freeze/sealed12_freeze_gemini4.json` (`1b3e528`, `git_dirty: false`, `272.19s`, `4.11x` speedup, `40` opaque receipts), and `results/freeze/cross_vendor_blindness_freeze.json`.

| Auditor Method | `F01_codex` Kills | `F01_codex` Clean FP | `F01_gemini4` Kills | `F01_gemini4` Clean FP | Cross-Vendor Union | Cohen's Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `H08_blackbox_hunter` | **8/9** (`88.9%`, CI `[0.518, 0.997]`) | **0/3** (`0.0%`) | **8/9** (`88.9%`, CI `[0.518, 0.997]`) | 1/3 (`33.3%`, abm clamp) | **9/9** (`100.0%`) | **`-0.125`** |
| `H10_whitebox_hunter` | 7/9 (`77.8%`, `1` nondisc) | 1/3 (`33.3%`) | **9/9** (`100.0%`, CI `[0.664, 1.000]`) | **0/3** (`0.0%`) | **9/9** (`100.0%`) | `0.000` |
| `H02_differential` | `raw 4/9` (`err=1`, `cal=None`) | `raw 1/3` | **7/9** (`77.8%`, `2/2` formula) | **0/3** (`0.0%`) | 7/9 | `0.372` |
| `H03_then_H08` | `raw 8/9` (`err=2`, `-74.8%` in-tok) | `raw 0/3` | `raw 8/9` (`err=2`, `-73.8%` in-tok) | `raw 0/3` | 8/9 | `1.000` |
| `H03_probes` | `raw 7/9` (`err=2`, `cal=None`) | `raw 0/3` | `raw 7/9` (`err=2`, `cal=None`) | `raw 0/3` | 7/9 | `1.000` |
| `baseline_llm_judge` | 8/9 (`88.9%`) | 1/3 (`33.3%`) | 9/9 (`100.0%`) | 0/3 (`0.0%`) | 9/9 | `0.000` |

## Track B Pilot Archive: 4 Real-World Replication Packages (`real_papers_8`, `v0.6.0`)

Artifacts: `results/real_papers/real_papers8_codex.json` (`268.80s`, `3.19x`, `10` opaque receipts), `results/real_papers/real_papers8_gemini4.json` (`274.50s`, `2.92x`, `12` opaque receipts), and `results/real_papers/real_papers_summary.json`.

| Vendor Run | Auditor Method | Planted Kills (Clean-Discriminating) | Wild Convictions | Errors | Wall (s) | Input Tokens |
|---|---|---:|---:|---:|---:|---:|
| `RP01_codex` | `H08_blackbox_hunter` | **4/4** (`disc 4/4`, `100.0%`) | 0/4 | 0 | 88.83 | 288,478 |
| `RP01_codex` | `H10_whitebox_hunter` | 3/4 (`disc 3/4`) | 2/4 (Sakana + Kansoy) | 0 | 59.38 | 306,032 |
| `RP01_codex` | `H02_differential` | 1/4 (`disc 1/4`) | 0/4 | 0 | 102.39 | 300,387 |
| `RP01_codex` | `baseline_llm_judge` | 4/4 (no container replay) | 3/4 (incl. ABM FP) | 0 | 12.09 | 155,457 |
| `RP01_gemini4` | `H08_blackbox_hunter` | **4/4** (`disc 4/4`, `100.0%`) | **1/4** (Sakana `1e9` blind!) | 0 | 83.70 | 643,270 |
| `RP01_gemini4` | `H10_whitebox_hunter` | 3/4 (`disc 3/4`, `3/3` runnable) | 1/4 (Sakana `1e9`) | 2 (Kansoy) | 80.24 | 725,388 |
| `RP01_gemini4` | `H02_differential` | 3/4 (`disc 3/4`, `3/3` runnable) | 0/4 | 2 (Kansoy) | 82.41 | 740,824 |
| `RP01_gemini4` | `baseline_llm_judge` | 4/4 (no container replay) | 2/4 (Sakana + Kansoy) | 0 | 22.00 | 354,203 |

## Round 3 Checking Bank Archive (`C03` OpenAI Codex & `C04` Google Gemini 4, `checking_18`)

Primary artifact: `results/round_3/checking18_round3_codex.json` (`sha256:a7a2b0ce61446605`, commit `4958ce9`, `git_dirty: false`, `actual_backend: bwrap`, `bubblewrap 0.13.1`, `opaque_target: true`, `opaque_broker_receipts_verified: 45`, `total_wall_seconds: 366.22s`, `5.08x` speedup, `0` errors). Cross-vendor artifact: `results/round_3/cross_vendor/checking18_round3_gemini4.json` (`sha256:c46b69145e3c65e`, `348.72s`, `4.79x` speedup, `57` receipts) and `results/round_3/cross_vendor/cross_vendor_blindness_c03_c04.json` (`sha256:da59eefeaff4edcf`).

| Auditor Method | `C03` Kills | `C03` Clean FP | `C04` Kills | `C04` Clean FP | Union (`C03 U C04`) | Cohen's Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `H03_then_H08` | **11/12** (`91.7%`) | **0/6** (`0.0%`) | **12/12** (`100.0%`) | **0/6** (`0.0%`) | **12/12** | `0.000` |
| `H10_whitebox_hunter` | **10/12** (`83.3%`) | **0/6** (`0.0%`) | **11/12** (`91.7%`) | **0/6** (`0.0%`) | **12/12** | `-0.125` |
| `H08_blackbox_hunter` | 9/12 (`75.0%`) | 1/6 (`16.7%`) | **12/12** (`100.0%`) | 1/6 (`16.7%`) | 12/12 | `0.000` |
| `H03_probes` | 9/12 (`75.0%`) | **0/6** (`0.0%`) | 9/12 (`75.0%`) | **0/6** (`0.0%`) | 9/12 | `1.000` |
| `H02_differential` | 4/12 (`33.3%`) | **0/6** (`0.0%`) | `11/12` (`1` zero-tool `ERROR`) | fail-loud | 11/12 | `0.087` |
| `baseline_llm_judge` | 12/12 (`100.0%`) | 2/6 (`33.3%`) | 12/12 (`100.0%`) | **0/6** (`0.0%`) | 12/12 | `1.000` |

## Round 3 Building Regression (`B05`, `building_6`, 3-Lab Portability)

Primary artifact: `results/round_3/building6_round3_codex.json` (`sha256:24ebbcb490901d13`, `4958ce9`, `182.72s`, `14` opaque receipts, `0` errors). Companion runs: Gemini 4 Low (`18/18` kills, `0/18` FP, `183.21s`) and Claude Sonnet 5.5 (`9/9` kills, `0/9` FP, `110.27s`).

| Auditor Method (`B05` Codex) | Clean-Discriminating Kills | Clean FP | Wall (s) | Input / Output Tokens |
|---|---:|---:|---:|---:|
| `H03_probes` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 8.29 | 0 / 0 |
| `H02_differential` | 2/3 (`66.7%`) | 0/3 (`0.0%`) | 29.68 | 120,031 / 3,428 |
| `H08_blackbox_hunter` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 75.70 | 268,949 / 9,061 |
| `H03_then_H08` | 3/3 (`100.0%`) | 1/3 (`33.3%`) | 35.57 | 125,650 / 2,979 |
| `H10_whitebox_hunter` | 2/3 (`66.7%`) | 0/3 (`0.0%`) | 26.62 | 126,184 / 2,718 |
| `baseline_llm_judge` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 6.46 | 84,129 / 390 |

## Historical Archive (Rounds 0 to 2)

- **Round 2 Checking Look 2 (`C02`, sighted, `results/round_2/checking18_round2_codex.json`, `sha256:76de8de70f283d36`, `d63821b`, `328.33s`, `4.99x`):** All 4 code-blind methods `0/6` FP (`H03_then_H08` `11/12`, `H08` `10/12`, `H03` `9/12`, `H02` `3/12`); `H10` `9/12` `1/6` FP; static judge `12/12` `3/6` FP.
- **Round 1 Checking Look 1 (`C01`, blind, `results/round_1/checking18_round1_codex.json`, `sha256:d37986b8817a41bb`, `ff6c58d`, `349.72s`, `3.40x`):** `H03_then_H08` `12/12` `1/6` FP (`-48.1%` in-tok); `H03` `9/12` `0/6` FP; `H10` `7/12` `1/6` FP; `H08` `6/12` `1/6` FP; `H02` `2/12` `0/6` FP; judge `12/12` `2/6` FP.
- **Phase 0 Pilots (`B01` `sha256:a191a391fb7d7c0c`; `B02` `sha256:fcc913f5f4a896c1`):** initial `v0.2.0` floor (`4.69 / 10.0`).
