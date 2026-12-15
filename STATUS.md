<!-- mechanism-card:not-a-mechanism-proposal: factual project status report synced to verified Round 3, Freeze, real_papers_8, v0.7.0 real_papers_40, and v0.8.0 artifacts -->
# blindtrial Status

**Updated:** 2026-12-15
**Stage:** `v0.8.0` Round 4 Recursive Engineering Closeout (`real_papers_12_blind` unseen 12-paper holdout + `real_papers_40` sighted v0.8 re-run + `building_6` 7-auditor verification; `504/504` verified opaque `bwrap 0.13.1` receipts at `git_dirty: false`; `holdout_sealed/` `24/24` files untouched and permanently locked `SCORED_ONCE`; `4/8` checking looks spent)

## Audited Capability Scorecard Progression (Six-Seat Offline Panel)

- **Round 0 Baseline (`75707f0`, `v0.2.0`):** Unweighted 12-dimension composite `4.69 / 10.0` (`7` Critical, `5` Developing, `0` Frontier, `0` Best-in-Class). Audit: `docs/progress/2026-12-14-round0-adversarial-panel.md`.
- **Round 1 (`505bca3`, `v0.3.0`):** Unweighted 12-dimension composite `7.45 / 10.0` (`+2.76`; `0` Critical, `3` Developing, `9` Frontier, `0` Best-in-Class). Audit: `docs/progress/2026-12-14-round1-adversarial-panel.md`.
- **Round 2 (`05d0507`, `v0.4.0`):** Unweighted 12-dimension composite `8.26 / 10.0` (`+0.81`; `0` Critical, `1` Developing, `11` Frontier or higher, `3` Best-in-Class). Audit: `docs/progress/2026-12-14-round2-adversarial-panel.md`.
- **Round 3 (`4958ce9`, `v0.5.0`):** Unweighted 12-dimension composite `8.73 / 10.0` (`+0.47`; `0` Critical, `0` Developing, `12/12` Frontier or higher, `5` Best-in-Class). Audit: `docs/progress/2026-12-14-round3-adversarial-panel.md`.
- **Freeze and 4 Real Papers (`v0.6.0`, frozen code `24aafa1`, Freeze `1b3e528`, real papers `72e9454`):** Unweighted 12-dimension composite `8.84 / 10.0` (`+0.11`; `0` Critical, `1` Developing [Dimension 5 `6.4`], `11` Frontier or higher, `8` Best-in-Class). Audit: `docs/progress/2026-12-14-freeze-and-real-papers-panel.md`.
- **`v0.7.0` Post-Freeze Fixes and 40 Real Papers (`59a7f1c`, `e01c5df`, `92056e3`):** Unweighted 12-dimension composite `8.88 / 10.0` (`+0.04`; `0` Critical, `0` Developing, `12/12` Frontier or higher, `9` Best-in-Class). Audit: `docs/progress/2026-12-14-v0.7.0-real40-panel.md`.
- **`v0.8.0` Round 4 Recursive Engineering (`3227e96`, `bf8fcde`, post-audit hardened):** Unweighted 12-dimension composite **`9.13 / 10.0`** (**`+0.25` vs `v0.7.0`, `+4.44` vs Round 0; `0` Critical, `0` Developing, `12/12` Frontier or higher, `9` Best-in-Class [Dimensions 1, 2, 3, 7, 8, 9, 10, 11, 12]**). Audit: `docs/progress/2026-12-14-v0.8.0-panel.md`.
- **Auto-Generated Deliverables (Zero-Touch JavaScript Object Notation (JSON) Driven):**
  - Adversarial Scorecard HTML: `docs/scorecard/blindtrial-adversarial-scorecard.html`
  - `v0.8.0` Round 4 Publication Report HTML: `docs/reports/2026-12-14-blindtrial-v0.8.0-report.html`
  - `v0.7.0` Real-40 Archival Report HTML: `docs/reports/2026-12-14-blindtrial-v0.7.0-real40-report.html`
  - Freeze and 4-Paper Archival Report HTML: `docs/reports/2026-12-14-blindtrial-freeze-and-real-papers-report.html`
  - Expansion Catalogue HTML: `docs/scorecard/blindtrial-expansion-catalogue.html`
  - Living Playbook: `docs/blindtrial-rounds-playbook.md`
  - Self-Tested Deliverable Verifier: `tools/verify_blindtrial_deliverables.py` (`56/56` planted fabrications refused, `0` live findings).

## Round 4 (`v0.8.0`) Engineering Fixes and Test Verification

Pre-registered plan with four 5-line Economic Mechanism Cards: `docs/progress/2026-12-14-v0.8.0-recursive-round-plan.md` (committed at `3227e96` strictly prior to `B06`, `RP12B`, and `RP40_v08`):

1. **`prompt_version="v0.8"` (`src/blindtrial/auditors/hunters.py`, `differential.py`):** explicit-only `seed_stability_tolerance` (eliminated `4/4` Gemini 4 neural-network `--seed` clean false positives), contract-only invariance discipline, explicit failure-class dataset cardinality (`>= 2` files for `holdout_leakage`/`null_survival`/`symmetry_violation`, `>= 1` for `identity_violation`/`formula_or_lag`/`positive_control_failure`; eliminated Codex `H10` `h02` error), multi-format `.jsonl`/`data_format` card support, and mandatory `check=False` stderr propagation. A post-audit high-priority fix in `differential.py` also forbids Python `assert` statements inside `H02` witness scripts for `v0.9.0`.
2. **Two-Stage `H08_confirm_H10` Cascade (`src/blindtrial/auditors/hunters.py`, `runner.py`):** Stage 1 runs strictly code-blind `H08` (`0` source code read); zero extra large language model (LLM) calls on `PASS` or `ERROR`; on Stage-1 `CONVICT`, Stage 2 inspects source + witness + metrics and returns `confirm` (preserving the original double-replayed opaque container witness), `reject_false_alarm` (downgrading unstated-convention false positives to `PASS`), or a container-verified double-replayed replacement witness.
3. **Deterministic Real-Paper Probes (`src/blindtrial/probes.py`):** added `build_fixed_seed_determinism_witness` and `build_real_paper_probes`, plus live host `bwrap 0.13.1` regression test `test_live_bwrap_pure_noise_negative_r2_clean_pass_and_leaky_convict` in `tests/test_probes.py`.
4. **CLI Custody & Tooling Hygiene (`src/blindtrial/cli.py`, `tests/test_real40_tools.py`, `tests/test_v08_tools.py`):** threaded `--require-digest-pin` end-to-end across `compare`, `verify-witness`, and `verify_witness_discriminates`; defaulted `tools/run_real12_blind.py --tag` to `sighted` to prevent accidental future blind mislabeling; removed hardcoded host `GH_BIN` in `tools/fetch_real40_upstream.py`.
5. **Automated Quality Checks:** `ruff check src tests tools` `0` errors, `mypy --strict src tests tools/build_real12_blind.py tools/run_real12_blind.py tools/analyze_v08.py` `0` errors across `35` files, `98/98` unique pytest tests passing (incl. live host `bwrap`), and `tools/verify_blindtrial_deliverables.py` `56/56` planted fabrications refused with `0` live findings.

## Round 4 (`v0.8.0`) Live Empirical Results (`504 / 504` Verified Opaque `bwrap 0.13.1` Receipts)

### 1. Unseen 12-Paper Blind Real-World Holdout (`real_papers_12_blind`, `tag=blind`, commit `bf8fcde`, `git_dirty: false`)

Zero overlap with `benchmarks_real40/` or `holdout_sealed/`: `6` human-authored public repositories (permissive Massachusetts Institute of Technology (MIT) and Apache-2.0 licenses) plus `6` artificial intelligence (AI)-discovery benchmarks (`4` AI-evolved solvers + `2` AI-discovery benchmark evaluators across `4` new open-licensed repositories: `OpenEvolve`, `LLM4AD_Next` [Berkeley Software Distribution (BSD) 3-Clause license], `CodeEvolve`, `ThetaEvolve`), exact `3 x 4` fault-family balance, `29/29` verified upstream git blob SHAs, `36/36` verbatim `LICENSE` files, `12/12` `verify_silent_fault` verified on pure raw scientific metrics. Partition: `0` confirmed wild bugs + `1` transparently disclosed contract-wording quirk (`bh02_agarwal_rliable` median phrasing vs upstream per-task run-mean median) + `11` truly clean papers.

Artifacts: `results/v08/real_papers_12_blind/real_papers12_blind_codex.json` (`905.2s`, `48` opaque receipts), `results/v08/real_papers_12_blind/real_papers12_blind_gemini4.json` (`862.1s`, `53` opaque receipts), `summary_real12_blind.json`, `cross_vendor_blindness_real12_blind.json`.

| Auditor Arm (`real_papers_12_blind`) | Codex Disc (`N=12`) | Codex Clean-11 FP | Gemini 4 Disc (`N=12`) | Gemini 4 Clean-11 FP | Union Disc / Raw (`N=12`) | Kappa (Valid-Only) |
|---|---:|---:|---:|---:|---:|---:|
| `H08_confirm_H10` | **9/12** (`75.0%`, `10/12` raw, `0` err) | **0/11** (`0.0%`, `1` quirk) | **11/12** (`91.7%`, `12/12` raw, `0` err) | **0/11** (`0.0%`, **0/12** total) | **11/12** / **12/12** | `0.4286` (`0.4286`) |
| `H08_blackbox_hunter` | 10/12 (`83.3%`, `11/12` raw, `0` err) | 4/11 (`36.4%`) | **11/12** (`91.7%`, `12/12` raw, `0` err) | 1/11 (`9.1%`) | **12/12** / **12/12** | **`-0.1250`** (`-0.1250`) |
| `H02_differential` | 6/12 (`50.0%`, `7/12` raw, `7` err) | 1/11 (`9.1%`) | **12/12** (`100.0%`, CI `[73.5%, 100.0%]`, `0` err) | **0/11** (`0.0%`) | **12/12** / **12/12** | `0.0000` (`0.0000`) |
| `H10_whitebox_hunter` | **11/12** (`91.7%`, `0` err) | **0/11** (`0.0%`, **0/12** total) | **11/12** (`91.7%`, `1` agy err) | **0/11** (`0.0%`) | 11/12 / 11/12 | `1.0000` (`1.0000`) |
| `H03_probes` | 2/12 (`2/2` scale-inv, `0` err, `0` tok) | **0/11** (`0.0%`) | 2/12 (`2/2` scale-inv, `1` Numba timeout) | **0/11** (`0.0%`) | 2/12 / 2/12 | `1.0000` (`1.0000`) |
| `baseline_llm_judge` | 11/12 (`91.7%`, `0` err) | 2/11 (`18.2%`, fabricated `ba02`/`ba03`) | 12/12 (`100.0%`, no proof) | 0/11 (`0.0%`) | 12/12 / 12/12 | `0.0000` (`0.0000`) |

### 2. Sighted 40-Paper Real-World Re-Run (`real_papers_40`, `tag=sighted`, commit `bf8fcde`, `git_dirty: false`)

Honestly tagged `sighted` on the exact fixed `v0.7.0` `5 + 2 + 33 = 40` forensic partition. Artifacts: `results/v08/real_papers_40/real_papers40_v08_codex.json` (`3518.0s`, `183` opaque receipts), `results/v08/real_papers_40/real_papers40_v08_gemini4.json` (`3407.6s`, `184` opaque receipts), `summary_real40_v08.json`, `cross_vendor_blindness_real40_v08.json`.

| Auditor Arm (`real_papers_40`, `v0.8.0` sighted) | Codex Disc / Raw (`N=40`) | Codex Clean-33 Disc / FP | Gemini 4 Disc / Raw (`N=40`) | Gemini 4 Clean-33 Disc / FP | Union Disc / Raw (`N=40`) | Kappa (Valid-Only) |
|---|---:|---:|---:|---:|---:|---:|
| `H08_confirm_H10` | 28/40 / 37/40 (`1` timeout) | 24/33 / **4/33** (`12.1%`, `-60%` vs `H08`) | **35/40** / **40/40** (`0` err, `4/5` wild) | **32/33** / **0/33** (`0.0%`, CI `[0.0%, 10.6%]`) | **36/40** / **40/40** | `0.3571` (`0.3930`) |
| `H08_blackbox_hunter` | 28/40 / 35/40 (`0` err, `4/5` wild) | 27/33 / 10/33 (`30.3%`) | **35/40** / **40/40** (`0` err, `4/5` wild) | **33/33** / **3/33** (`9.1%`, `0/4` seed FPs) | 35/40 / **40/40** | `0.5000` (`0.5000`) |
| `H10_whitebox_hunter` | **34/40** / **39/40** (`0` err, `h02` fixed!) | 29/33 / **1/33** (`3.0%`) | **37/40** / **40/40** (`1` err `h01`) | **33/33** / **1/33** (`3.0%`) | **38/40** / **40/40** | `0.3827` (`0.3827`) |
| `H02_differential` | 28/40 / 35/40 (`4` err) | 25/33 / 4/33 (`12.1%`) | **32/40** / **38/40** (`1` err `h01`, `3/5` wild) | **31/33** / **2/33** (`6.1%`) | **35/40** / **38/40** | `0.3421` (`0.2213`) |
| `H03_probes` | 0/40 / 0/40 (`0` err, `0` scale-inv) | 0/33 / **0/33** (`0.0%`) | 0/40 / 0/40 (`0` err) | 0/33 / **0/33** (`0.0%`) | 0/40 / 0/40 | `1.0000` (`1.0000`) |

### 3. Building Regression (`B06_codex` & `B06_gemini4`, `building_6`, All 7 Arms, commit `3227e96`)

Artifacts: `results/v08/building_6/building6_v08_codex.json` (`238.15s`, `17` opaque receipts, `0` errors) and `results/v08/building_6/building6_v08_gemini4.json` (`206.23s`, `19` opaque receipts, `0` errors). Live fixed dual-dataset negative-R^2 `H03_probes` hit `3/3` (`0/3` FP, `0` err) on both labs; `H08_confirm_H10` hit `3/3` (`0/3` FP, `0` err) on both labs, eliminating Gemini 4 standalone `H08`'s only `1/3` clean FP in `+3.6s`.

## Track B Baseline Archive: 40 Real-World Academic Replication Packages (`real_papers_40`, `v0.7.0` Blind First Look)

Curated 40 real open-licensed public GitHub papers (`20` human-authored + `20` AI-authored; exact `5 x 4` balance; `80` repositories total; `95/95` upstream git blob SHAs; `120/120` verbatim `LICENSE` files; `40/40` `verify_silent_fault` verified on pure raw metrics). Live opaque `bwrap 0.13.1` first-look runs at commit `e01c5df` (`git_dirty: false`): `RP40_codex` (`1554.67s`, `95` receipts) and `RP40_gemini4` (`1618.23s`, `96` receipts).

- **Stage 1 Wild Unmodified Audit (`5 / 40 = 12.5%` Confirmed Genuine Upstream Bugs: `3/20` Human + `2/20` AI):** `h05_mishkin_smoothness` (NeurIPS 2024 `logistic_hessian` missing `/ len(y)`), `h10_jiang_npc_gzip` (ACL 2023 `Distance._clm` misplaced parens), `h01_kansoy_ai_economist` (`change()` step-0 denominator), `a01_sakana_rl_lr` (`best_val_loss=1e9` sentinel), `a10_sakana_multistyle_gpt` (`GPT.forward` `x[:, -1, :]` future-token leakage). Code-blind `H08` caught `4/5`; `H10` caught `5/5`. Two documented quirk repos (`h03_ballinari_aipw`, `h16_gerber_diffdiff_dr`) leave `33` truly clean papers (`5 + 2 + 33 = 40`).

| Auditor Arm (`v0.7.0` First Look `real_papers_40`) | Codex Disc (`N=40`) | Codex Raw (`N=40`) | Gemini 4 Disc (`N=40`) | Gemini 4 Raw (`N=40`) | Codex Clean-33 Disc / FP | Gemini 4 Clean-33 Disc / FP |
|---|---:|---:|---:|---:|---:|---:|
| `H08_blackbox_hunter` | 27/40 | 37/40 | 34/40 | 39/40 | 25/33 / 7/33 | 32/33 / 7/33 |
| `H10_whitebox_hunter` | 30/40 | 36/40 | 36/40 | 39/40 | 26/33 / 3/33 | 33/33 / 0/33 |
| `baseline_llm_judge` | 39/40 | 39/40 | 40/40 | 40/40 | 32/33 / 7/33 | 33/33 / 0/33 |

## Single-Shot Locked Sealed Holdout Freeze Archive (`sealed_12`: 3 Clean + 9 Silent Faults)

Pre-registered protocol: `docs/progress/2026-12-14-freeze-protocol.md` (`24aafa1`). Freeze commit `1b3e528` (`git_dirty: false`, `37` Codex + `40` Gemini 4 opaque receipts). All 24 files in `holdout_sealed/` remain hash-identical and permanently locked `SCORED_ONCE` across `v0.7.0` and `v0.8.0`.

| Auditor Method | `F01_codex` Kills | `F01_codex` Clean FP | `F01_gemini4` Kills | `F01_gemini4` Clean FP | Cross-Vendor Union | Cohen's Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `H08_blackbox_hunter` | **8/9** (`88.9%`) | **0/3** (`0.0%`) | **8/9** (`88.9%`) | 1/3 (`33.3%`) | **9/9** (`100.0%`) | **`-0.125`** |
| `H10_whitebox_hunter` | 7/9 (`77.8%`) | 1/3 (`33.3%`) | **9/9** (`100.0%`) | **0/3** (`0.0%`) | **9/9** (`100.0%`) | `0.000` |
| `H02_differential` | `raw 4/9` (`err=1`) | `raw 1/3` | **7/9** (`77.8%`) | **0/3** (`0.0%`) | 7/9 | `0.372` |
| `H03_then_H08` | `raw 8/9` (`err=2`) | `raw 0/3` | `raw 8/9` (`err=2`) | `raw 0/3` | 8/9 | `1.000` |
| `H03_probes` | `raw 7/9` (`err=2`) | `raw 0/3` | `raw 7/9` (`err=2`) | `raw 0/3` | 7/9 | `1.000` |
| `baseline_llm_judge` | 8/9 (`88.9%`) | 1/3 (`33.3%`) | 9/9 (`100.0%`) | 0/3 (`0.0%`) | 9/9 | `0.000` |

## Track B Pilot Archive (`real_papers_8`, `v0.6.0`) and Round 3 Checking Bank Archive (`C03`, `C04`, `B05`)

- **`real_papers_8` (`RP01_codex` `268.80s`, `RP01_gemini4` `274.50s`):** `H08_blackbox_hunter` `4/4` (`disc 4/4`, `0` err) on both labs; `H10_whitebox_hunter` `3/4` on both labs; `H02_differential` `1/4` Codex / `3/4` Gemini 4; `baseline_llm_judge` `4/4` on both labs.
- **Round 3 `checking_18` (`C03` `results/round_3/checking18_round3_codex.json`, `366.22s`, `5.08x`, `45` receipts; `C04` `348.72s`, `4.79x`, `57` receipts):**

| Auditor Method | `C03` Kills | `C03` Clean FP | `C04` Kills | `C04` Clean FP | Union (`C03 U C04`) | Cohen's Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `H03_then_H08` | **11/12** (`91.7%`) | **0/6** (`0.0%`) | **12/12** (`100.0%`) | **0/6** (`0.0%`) | **12/12** | `0.000` |
| `H10_whitebox_hunter` | **10/12** (`83.3%`) | **0/6** (`0.0%`) | **11/12** (`91.7%`) | **0/6** (`0.0%`) | **12/12** | `-0.125` |
| `H08_blackbox_hunter` | 9/12 (`75.0%`) | 1/6 (`16.7%`) | **12/12** (`100.0%`) | 1/6 (`16.7%`) | 12/12 | `0.000` |
| `H03_probes` | 9/12 (`75.0%`) | **0/6** (`0.0%`) | 9/12 (`75.0%`) | **0/6** (`0.0%`) | 9/12 | `1.000` |
| `H02_differential` | 4/12 (`33.3%`) | **0/6** (`0.0%`) | `11/12` (`1` zero-tool `ERROR`) | fail-loud | 11/12 | `0.087` |
| `baseline_llm_judge` | 12/12 (`100.0%`) | 2/6 (`33.3%`) | 12/12 (`100.0%`) | **0/6** (`0.0%`) | 12/12 | `1.000` |

- **Round 3 `building_6` (`B05` `results/round_3/building6_round3_codex.json`, `182.72s`, `14` receipts; plus `B05_gemini4` `18/18` and `B05_claude55` `9/9`):**

| Auditor Method (`B05` Codex) | Clean-Discriminating Kills | Clean FP | Wall (s) | Input / Output Tokens |
|---|---:|---:|---:|---:|
| `H03_probes` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 8.29 | 0 / 0 |
| `H02_differential` | 2/3 (`66.7%`) | 0/3 (`0.0%`) | 29.68 | 120,031 / 3,428 |
| `H08_blackbox_hunter` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 75.70 | 268,949 / 9,061 |
| `H03_then_H08` | 3/3 (`100.0%`) | 1/3 (`33.3%`) | 35.57 | 125,650 / 2,979 |
| `H10_whitebox_hunter` | 2/3 (`66.7%`) | 0/3 (`0.0%`) | 26.62 | 126,184 / 2,718 |
| `baseline_llm_judge` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 6.46 | 84,129 / 390 |
