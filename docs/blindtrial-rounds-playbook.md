<!-- mechanism-card:not-a-mechanism-proposal: living engineering playbook summarizing completed BlindTrial rounds 0 to v1.0.0 Round 6 -->
# BlindTrial Recursive Engineering Rounds Playbook (`v1.0.0`)

**Updated:** 2026-12-15
**Active Milestone:** Round 6 Final Recursive Engineering & Public Open-Source Release (`v1.0.0`, pre-registered plan `364d63d`, core release & open-source scaffolding `67e1cb5`, brand-new 4-way disjoint `0`-tell `4x3` 12-paper blind holdout `9670335`; all 9 live opaque `bwrap 0.13.1` campaigns harvested at `git_dirty=false`, `427` new receipts; `holdout_sealed/` permanently locked `SCORED_ONCE` at `v0.6.0-freeze-code` `24aafa1` / `1b3e528`)
**Audited Composite Progression:** `4.69` (Round 0) -> `7.45` (Round 1) -> `8.26` (Round 2) -> `8.73` (Round 3) -> `8.84` (Freeze `v0.6.0`) -> `8.88` (`v0.7.0` Real-40) -> `9.13` (`v0.8.0` Round 4) -> `9.36` (`v0.9.0` Round 5) -> **`9.57 / 10.0`** (`v1.0.0` Round 6; `0` Critical, `0` Developing, **`12/12` Best-in-Class [Dimensions 1-12]**)
**Checking Looks Spent:** `4 / 8` (`C01` blind in Round 1; `C02` sighted in Round 2; `C03` OpenAI Codex sighted and `C04` Google Gemini 4 Low sighted in Round 3)
**Sealed Holdout Custody:** `24 / 24` files in `holdout_sealed/` (`sealed_12`) scored once at `1b3e528` (`F01_codex` + `F01_gemini4`) with all 24 cryptographic file digests unchanged and permanently locked `SCORED_ONCE`. Throughout this playbook, CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, JSON means JavaScript Object Notation, and Nondisc means raw convictions stripped by paired clean-twin verification.

## 1. Round 6 (`v1.0.0` Public Open-Source Release): Zero-Tell 3-Lab Blind Holdout (`RP12R6`), Stratified 76-Paper Summary, and Codex Calibration (`427` Opaque Receipts)

### R6.1 Brand-New Four-Way Disjoint Zero-Tell 12-Paper Blind Holdout (`real_papers_12_r6`, `tag=blind`, `9670335`, 3 Live Frontier Labs, `145` Opaque Receipts)

Four-way disjoint from `benchmarks_real40/`, `benchmarks_real12_blind/`, `benchmarks_real12_r5/`, and `holdout_sealed/`: `11` newly cloned repositories (`100%` Open Source Initiative [OSI] MIT, Apache-2.0, and BSD-3-Clause licenses), exact `4x3` domain balance, exact `3x4` fault-family balance, `6` human-authored packages (`ffn`, `river`, `quantstats`, `darts`, `mesa`, `scikit-learn`) + `6` AI-discovered/evolved solvers (`google/automl` Lion, DeepMind AlphaTensor 4x4, `ShinkaEvolve` circle packing, `ReEvo` online bin packing & TSP ACO, `HSEvo` constructive TSP), **`0/12` white-box tells** verified by strict `m57` with zero allowlist exceptions, and `24/24` live `bwrap` smoke pass in `4.08s`.

Three headline blind discoveries: (1) static Gemini 4 `baseline_llm_judge` **missed** the single-sign flip in DeepMind's 49-column AlphaTensor factorization (`r6a02_alphatensor_4x4`) whereas every container auditor caught it (`11/12` vs `12/12`), (2) both Gemini 4 (`H10`) and Anthropic Claude Sonnet 5.5 (code-blind `H08` + `H08_confirm_H10`) independently proved a **6th genuine upstream wild bug** in `online-ml/river@40c3190` (`EWMean.update` line 52 `if self.mean else x` resets filter state when the running mean hits `0.0`), and (3) Claude Sonnet 5.5 via `cli:agy` completed `H03`, `H02` (**PERFECT `12/12`, `0/12` FP**), and `H08` (`12/12` raw / `10/12` disc) with `0` errors before hitting the 5-hour third-party usage limit mid-way through `H08_confirm_H10` (16 errors; `H10` and `judge` 24 errors each, all recorded fail-loud as `ERROR`).

| Auditor Method (`RP12R6`, blind) | Codex Disc (`N=12`) | Codex Clean-12 FP | Gemini 4 Disc (`N=12`) | Gemini 4 Clean-12 FP | Claude 5.5 Disc / Run | Claude 5.5 Clean FP | 3-Lab Union Disc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `H08_confirm_H10` | **11/12** (`0` err) | 1/12 (`8.3%`) | **12/12** (`0` err) | **0/12** (`0.0%`) | 4/5 run (`16` quota err) | 1/3 run (`r6h02` wild) | **12/12** |
| `H08_blackbox_hunter` | **11/12** (`0` err) | 1/12 (`8.3%`) | **12/12** (`0` err) | 1/12 (`8.3%`) | 10/12 (`12/12` raw, `0` err) | 2/12 (incl. `r6h02` wild) | **12/12** |
| `H02_differential` | 10/12 (`2` err) | **0/11** run (`0.0%`) | **11/12** (`0` err) | **0/12** (`0.0%`) | **12/12** (`0` err) | **0/12** (`0.0%`) | **12/12** |
| `H10_whitebox_hunter` | **11/12** (`0` err) | 1/12 (`8.3%`) | **12/12** (`0` err) | 1/12 (`r6h02` wild) | quota err (`24` err) | `0/0` run | **12/12** |
| `H03_probes` | **6/12** (`0` err, `0` tok) | **0/12** (`0.0%`) | **6/12** (`0` err, `0` tok) | **0/12** (`0.0%`) | **6/12** (`0` err, `0` tok) | **0/12** (`0.0%`) | **6/12** |
| `baseline_llm_judge` | 12/12 (`0` err) | **6/12** (`50.0%`) | 11/12 (missed AlphaTensor!) | 0/12 (`0.0%`) | quota err (`24` err) | `0/0` run | 12/12 |

### R6.2 Stratum 1: Strictly Unseen Blind 36 Real Academic Papers (`RP12B + RP12R5 + RP12R6`, `35` Clean) and All-76 Zero-Token `H03`

Pooled from `results/v10/pooled_summary_76_real_papers.json` (`76` real academic papers / `152` real pipelines / `188` total benchmarks incl. 36 synthetic): zero-token `H03_probes` held **`0/69` (`0.0%`, 95% CI `[0.0%, 5.2%]`) clean FP and `0` errors** across all 76 real papers while catching `27/76` disc (`29/76` raw, plus genuine wild bug `a10`).

| Auditor Method (`blind_36_unseen`, `N=36`, `35` clean) | Codex Disc | Codex Clean FP (Runnable) | Gemini 4 Disc / Run | Gemini 4 Clean FP (Runnable) | 2-Lab Union Disc / Raw |
|---|---:|---:|---:|---:|---:|
| `H08_confirm_H10` | **32/36** (`88.9%`) | **1/35** (`2.9%`, CI `[0.1%, 14.9%]`) | **33/35** run (`94.3%`) | **0/34** (`0.0%`, CI `[0.0%, 10.3%]`) | **35/36** / **36/36** |
| `H10_whitebox_hunter` | **34/36** (`94.4%`) | 2/35 (`5.7%`) | **33/33** run (`100.0%`) | 2/33 (`6.1%`, incl. `r6h02` wild) | **35/36** / **35/36** |
| `H02_differential` | 25/36 (`25/31` run) | **1/31** (`3.2%`) | **35/36** (`97.2%`) | **1/35** (`2.9%`) | **35/36** / **35/36** |
| `H08_blackbox_hunter` | 33/36 (`91.7%`) | 7/35 (`20.0%`) | 35/36 (`97.2%`) | 3/35 (`8.6%`) | **36/36** / **36/36** |
| `H03_probes` | 15/36 (`41.7%`, `0` tok) | **0/35** (`0.0%`) | 15/36 (`41.7%`, `0` tok) | **0/34** (`0.0%`) | 15/36 / 15/36 |
| `baseline_llm_judge` | 35/36 (no proof) | **13/35** (`37.1%`, CI `[21.5%, 55.1%]`) | 35/36 (missed AlphaTensor) | 0/35 (`0.0%`) | 36/36 / 36/36 |

### R6.3 Sighted `v1.0.0` Verification: Codex `RP40_v10_codex`, `RP12R5_v10`, and 3-Lab `B08` (`282` Opaque Receipts)

- **`RP40_v10_codex` (`2183.1s`, `143` receipts, `unique_kills_over_h03` counts `15/21/24`):** `v1.0` contract-equivalence calibration slashed Codex `H10` clean-33 FP by **80%** (`5/33 -> 1/33 = 3.0%`, `32/40` disc, `4/5` wild, `0` err, `-26%` wall `677.5s -> 501.8s`), cut `H08_confirm_H10` clean-33 FP by **40%** (`5/33 -> 3/33 = 9.1%`, `30/40` disc / `40/40` raw, `0` err), and recovered `H02_differential` from `22/40 -> 33/40` raw (`18 -> 23` disc, `4/33` FP, `3` err).
- **`RP12R5_v10` (`42` Codex + `44` Gemini 4 receipts):** `cli:agy --input-format stream-json` eliminated **100%** of Round 5 `Errno 7` errors (`6 -> 0`), lifting Gemini 4 `H02` to `12/12` (`0/12` FP), `H08_confirm_H10` to `12/12` (`0/11` FP), and `H10` to `12/12` (`0` errors); Codex `H10` hit `10/12` (`0/12` FP, `0` errors) and `H08_confirm_H10` hit `11/12` (`12/12` raw, `2/11` FP).
- **3-Lab `B08` Regression (`53` receipts, `0/126` errors):** Claude 5.5 hit `0/21` clean FP across all 7 arms (`3/3` on `H03`, `H08`, `H03_then_H08`, `H08_confirm_H10`, `H10`, `judge`; `2/3` on `H02`); Gemini 4 hit `3/3 0/3` FP on `H03`, `H08`, `H08_confirm_H10`, `H10`, `judge`; Codex hit `3/3 0/3` FP on `H03`, `H03_then_H08`, `H08`, `H08_confirm_H10`, `judge`.

## 2. Round 5 (`v0.9.0`) Archive: Unseen `4x3` Blind 12-Paper Holdout (`RP12R5`), Sighted Re-Runs (`RP12B_v09`, `RP40_v09`), and Stratified 64-Paper Summary (`535` Opaque Receipts)

### 1.1 Brand-New Unseen `4x3` Domain-Balanced 12-Paper Blind Holdout (`real_papers_12_r5`, `tag=blind`, `b232860`, `110` Opaque Receipts)

Three-way disjoint from `benchmarks_real40/`, `benchmarks_real12_blind/`, and `holdout_sealed/`: `4` machine learning + `4` econometrics + `4` agent-based/operations research, exact `3x4` fault-family balance, `6` human-authored repositories + `6` strictly artificial intelligence (AI)-evolved solver programs (pure Massachusetts Institute of Technology (MIT), Apache-2.0, and Berkeley Software Distribution (BSD) 3-Clause licenses; `33/33` git blob SHAs; `12/12` sandboxed silent faults). White-box disclosure: frozen `r5a02`, `r5a06`, and `r5h02` planted diffs contain minor inline comment/dead-code tells (zero effect on code-blind arms; future banks mechanically guarded by `m57`).

| Auditor Method (`RP12R5`, blind) | Codex Disc (`N=12`) | Codex Clean-12 FP | Gemini 4 Disc (`N=12`) | Gemini 4 Clean FP (Runnable) | Union Disc (`N=12`) | Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `H08_confirm_H10` | **12/12** (`0` err) | **0/12** (`0.0%`) | 10/12 (`10/11` run, `2` agy Errno 7 err) | **0/11** run (`0/12` tot) | **12/12** | `0.0000` |
| `H08_blackbox_hunter` | **12/12** (`0` err) | 2/12 (`16.7%`) | **12/12** (`0` err) | 1/12 (`8.3%`) | **12/12** | `1.0000` |
| `H02_differential` | 9/12 (`0` err) | **0/12** (`0.0%`) | **12/12** (`0` err) | 1/12 (`8.3%`) | **12/12** | `0.0000` |
| `H10_whitebox_hunter` | **12/12** (`0` err) | 1/12 (`8.3%`) | 10/12 (`4` agy Errno 7 err) | 1/10 run (`1/12` tot) | **12/12** | `0.0000` (`1.0000`) |
| `H03_probes` | **7/12** (`0` err, `0` tok) | **0/12** (`0.0%`) | **7/12** (`0` err, `0` tok) | **0/12** (`0.0%`) | **7/12** | `1.0000` |
| `baseline_llm_judge` | 12/12 (`0` err) | 5/12 (`41.7%`) | 12/12 (`0` err) | 0/12 (`0.0%`) | 12/12 | `1.0000` |

### 1.2 Sighted `v0.9.0` Re-Run on `real_papers_12_blind` (`RP12B_v09`, `tag=sighted`, `b232860`, `106` Opaque Receipts, `clean=12`)

| Auditor Method (`RP12B_v09`, sighted) | Codex Disc (`N=12`) | Codex Clean-12 FP | Gemini 4 Disc (`N=12`) | Gemini 4 Clean-12 FP | Union Disc (`N=12`) | Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `H03_probes` | **5/12** (`0` err, `0` tok) | **0/12** (`0.0%`) | **5/12** (`0` err, fixed `bh03` JIT!) | **0/12** (`0.0%`) | **5/12** | `1.0000` |
| `H02_differential` | 8/12 (`0` err, down from `7`!) | 2/12 (`16.7%`) | **12/12** (`0` err) | **0/12** (`0.0%`) | **12/12** | `0.0000` |
| `H08_blackbox_hunter` | **11/12** (`0` err) | **0/12** (`0.0%`) | **12/12** (`0` err) | 1/12 (`8.3%`) | **12/12** | `0.0000` |
| `H08_confirm_H10` | 10/12 (`2` web_search catches) | 2/11 run (`2/12` tot) | **11/12** (`0` err) | **0/12** (`0.0%`) | **11/12** | `0.6250` (`1.0000`) |
| `H10_whitebox_hunter` | **11/12** (`0` err) | **0/12** (`0.0%`) | **12/12** (`0` err) | **0/12** (`0.0%`) | **12/12** | `0.0000` |

### 1.3 Sighted `v0.9.0` Re-Run on `real_papers_40` (`RP40_v09`, `tag=sighted`, `b232860`, `283` Opaque Receipts, Fixed `5+2+33` Partition)

Matched 4-arm wall delta vs `v0.8.0`: Codex `-16.3%` arm-only (`-19.1%` precheck-inclusive, `-37.4%` raw vs 5-arm total `3518.0s -> 2201.9s`); Gemini 4 `-6.0%` arm-only (`-9.6%` precheck-inclusive, `-32.2%` raw vs 5-arm total `3407.6s -> 2311.2s`).

| Auditor Method (`RP40_v09`, sighted) | Codex Disc / Raw (`N=40`) | Codex Clean-33 FP | Gemini 4 Disc / Raw (`N=40`) | Gemini 4 Clean-33 FP | Union Disc (`N=40`) | Kappa (Valid) |
|---|---:|---:|---:|---:|---:|---:|
| `H03_probes` | **9/40** / **11/40** (+ `a10` wild, `0` err) | **0/33** (`0.0%`) | **9/40** / **11/40** (+ `a10` wild, `0` err) | **0/33** (`0.0%`) | **9/40** (`11/40` raw) | `1.0000` (`1.0000`) |
| `H02_differential` | 18/40 / 22/40 (`1` err; `differential.py:217` bug) | **0/33** (`0.0%`) | **34/40** / **39/40** (`0 h01` err, `1` tool catch) | 2/32 run (`2/33` tot) | **34/40** (`39/40` raw) | `0.2523` (`0.2239`) |
| `H08_confirm_H10` | **32/40** / **38/40** (`0` err, `3/5` wild) | 5/33 (`15.2%`) | **35/40** / **40/40** (`0` err, `4/5` wild) | **1/33** (`3.0%`) | **36/40** (`40/40` raw) | `0.5455` (`0.5455`) |
| `H10_whitebox_hunter` | 33/40 / 39/40 (`0` err, `4/5` wild) | 5/33 (`15.2%`) | **35/40** / **40/40** (`1` err `h01`, `4/5` wild) | **0/33** (`0.0%`) | **37/40** (`40/40` raw) | `0.4146` (`0.4146`) |

### 1.4 Building Regression (`B07_codex` & `B07_gemini4`, All 7 Arms, `68463c8`, `sandboxed_precheck=True`, `36` Opaque Receipts, `0` Errors)

Gemini 4 hit PERFECT `21/21` kills (`0/21` FP); Codex hit `3/3` (`0/3` FP) on `H03`, `H08`, `H03_then_H08`, `H08_confirm_H10`, and `judge` (`0.11s` parallel sandboxed precheck).

## 2. Round 4 (`v0.8.0`) Archive: Unseen Blind 12-Paper Holdout (`RP12B`) and Sighted 40-Paper Re-Run (`RP40_v08`)

### 2.1 Unseen Blind 12-Paper Real-World Holdout (`real_papers_12_blind`, `tag=blind`, `bf8fcde`, `101` Opaque Receipts)

| Auditor Method (`RP12B`, blind) | Codex Disc (`N=12`) | Codex Clean-11 FP | Gemini 4 Disc (`N=12`) | Gemini 4 Clean-11 FP | Union Disc (`N=12`) | Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `H08_confirm_H10` | **9/12** (`10/12` raw, `0` err) | **0/11** (`0.0%`) | **11/12** (`12/12` raw, `0` err) | **0/11** (**0/12** total) | **11/12** (`12/12` raw) | `0.4286` |
| `H08_blackbox_hunter` | 10/12 (`11/12` raw, `0` err) | 4/11 (`36.4%`) | **11/12** (`12/12` raw, `0` err) | 1/11 (`9.1%`) | **12/12** | `-0.1250` |
| `H02_differential` | 6/12 (`7` err) | 1/11 (`9.1%`) | **12/12** (`100.0%`, `0` err) | **0/11** (`0.0%`) | **12/12** | `0.0000` |
| `H10_whitebox_hunter` | **11/12** (`0` err) | **0/11** (`0/12` total) | **11/12** (`1` agy err) | **0/11** (`0.0%`) | 11/12 | `1.0000` |
| `H03_probes` | 2/12 (`2/2` scale-inv, `0` err) | **0/11** (`0.0%`) | 2/12 (`1` Numba timeout) | **0/11** (`0.0%`) | 2/12 | `1.0000` |
| `baseline_llm_judge` | 11/12 (`0` err) | 2/11 (fabricated `ba02`/`ba03`) | 12/12 (`0` err) | 0/11 (`0.0%`) | 12/12 | `0.0000` |

### 2.2 Sighted 40-Paper Real-World Re-Run (`real_papers_40`, `tag=sighted`, `bf8fcde`, `367` Opaque Receipts)

| Auditor Method (`RP40_v08`, sighted) | Codex Disc / Raw (`N=40`) | Codex Clean-33 Disc / FP | Gemini 4 Disc / Raw (`N=40`) | Gemini 4 Clean-33 Disc / FP | Union Disc (`N=40`) | Kappa (Valid) |
|---|---:|---:|---:|---:|---:|---:|
| `H08_confirm_H10` | 28/40 / 37/40 (`1` timeout) | 24/33 / **4/33** (`12.1%`) | **35/40** / **40/40** (`0` err, `4/5` wild) | **32/33** / **0/33** (`0.0%`) | **36/40** (`40/40` raw) | `0.3571` (`0.3930`) |
| `H08_blackbox_hunter` | 28/40 / 35/40 (`0` err) | 27/33 / 10/33 (`30.3%`) | **35/40** / **40/40** (`0` err, `4/5` wild) | **33/33** / **3/33** (`9.1%`) | 35/40 (`40/40` raw) | `0.5000` (`0.5000`) |
| `H10_whitebox_hunter` | **34/40** / **39/40** (`0` err) | 29/33 / **1/33** (`3.0%`) | **37/40** / **40/40** (`1` err `h01`) | **33/33** / **1/33** (`3.0%`) | **38/40** (`40/40` raw) | `0.3827` (`0.3827`) |
| `H02_differential` | 28/40 / 35/40 (`4` err) | 25/33 / 4/33 (`12.1%`) | **32/40** / **38/40** (`1` err `h01`) | **31/33** / **2/33** (`6.1%`) | **35/40** (`38/40` raw) | `0.3421` (`0.2213`) |
| `H03_probes` | 0/40 / 0/40 (`0` err) | 0/33 / **0/33** (`0.0%`) | 0/40 / 0/40 (`0` err) | 0/33 / **0/33** (`0.0%`) | 0/40 | `1.0000` (`1.0000`) |

## 3. Track B Baseline Archive: 40 Real Papers (`RP40_codex`, `RP40_gemini4`, `v0.7.0` Blind First Look)

Artifacts: `results/real_papers_40/real_papers40_codex.json` (`1554.67s`, `95` receipts) and `results/real_papers_40/real_papers40_gemini4.json` (`1618.23s`, `96` receipts). Stage 1 wild audit surfaced `5 / 40` (`12.5%`) confirmed genuine upstream bugs (`h05`, `h10`, `h01`, `a01`, `a10`; `4/5` caught code-blind by `H08`, `5/5` by `H10`, and `a10` caught at `0` tokens by `v0.9.0` `H03`).

## 4. Single-Shot Locked Freeze (`F01_codex`, `F01_gemini4`, `sealed_12`, `v0.6.0` Archive)

Artifacts: `results/freeze/sealed12_freeze_codex.json` (`1b3e528`, `279.90s`, `37` receipts), `results/freeze/sealed12_freeze_gemini4.json` (`1b3e528`, `272.19s`, `40` receipts). `H08_blackbox_hunter` `8/9` (`0/3` FP) Codex and `8/9` (`1/3` FP) Gemini 4 (union `9/9`, `kappa=-0.125`); `H10_whitebox_hunter` `7/9` (`1/3` FP) Codex and `9/9` (`0/3` FP) Gemini 4; `H02_differential` `7/9` (`0/3` FP) Gemini 4.

## 5. Round 3 Checking Bank Archive (`C03`, `C04`, `B05`)

Artifact: `results/round_3/checking18_round3_codex.json` (`sha256:a7a2b0ce61446605`, `4958ce9`, `366.22s`, `5.08x`, `45` opaque receipts, `0` errors).

| Auditor Method | Clean-Disc. Kills | 95% Kill CI | Clean FP | 95% FP CI | Nondisc | Wall (s) | Input / Output Tokens |
|---|---:|---|---:|---|---:|---:|---:|
| `H03_then_H08` | **11/12** (`91.7%`) | `[0.615, 0.998]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 56.99 | 243,122 / 7,284 |
| `H10_whitebox_hunter` | **10/12** (`83.3%`) | `[0.516, 0.979]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 86.05 | 508,275 / 17,161 |
| `H08_blackbox_hunter` | 9/12 (`75.0%`) | `[0.428, 0.945]` | 1/6 (`16.7%`) | `[0.004, 0.641]` | 1 | 108.71 | 574,168 / 22,853 |
| `H03_probes` | 9/12 (`75.0%`) | `[0.428, 0.945]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 10.77 | 0 / 0 |
| `H02_differential` | 4/12 (`33.3%`) | `[0.099, 0.651]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 87.35 | 498,106 / 15,702 |
| `baseline_llm_judge` | 12/12 (`100.0%`) | `[0.735, 1.000]` | 2/6 (`33.3%`) | `[0.043, 0.777]` | 0 | 14.95 | 253,687 / 1,186 |

Primary building regression (`B05`, `results/round_3/building6_round3_codex.json`, `sha256:24ebbcb490901d13`):

| Auditor Method (`B05` Codex) | Clean-Disc. Kills | Clean FP | Wall (s) |
|---|---:|---:|---:|
| `H03_probes` | 3/3 | 0/3 | 8.29 |
| `H02_differential` | 2/3 | 0/3 | 29.68 |
| `H08_blackbox_hunter` | 3/3 | 0/3 | 75.70 |
| `H03_then_H08` | 3/3 | 1/3 | 35.57 |
| `H10_whitebox_hunter` | 2/3 | 0/3 | 26.62 |
| `baseline_llm_judge` | 3/3 | 0/3 | 6.46 |

## 7. Durable `v1.0.0` Public Release Lessons

1. **Zero-token deterministic probes scale to published research code when driven by neutral contract invariants:** Across all 76 real academic papers (`4` disjoint banks), `H03_probes` held **`0/69` (`0.0%`, 95% CI `[0.0%, 5.2%]`) clean FP and `0` errors** while catching `27/76` disc (`29/76` raw, plus genuine upstream wild bug `a10`) at `0` LLM tokens.
2. **Executable witnesses beat static LLM visual review in both directions:** Across 36 strictly unseen blind real papers (`blind_36_unseen`), static OpenAI Codex LLM-as-a-judge false-positived on **`13/35` (`37.1%`)** clean papers (`6/12 = 50.0%` on unseen `RP12R6`), while static Google Gemini 4 missed the single-sign flip in DeepMind's 49-column AlphaTensor factorization (`r6a02_alphatensor_4x4`) caught by every container auditor. Two-stage `H08_confirm_H10` achieved **`0/34` (`0.0%`)** clean FP on Gemini 4 and **`1/35` (`2.9%`)** on Codex (`35/36` disc / `36/36` raw cross-vendor union).
3. **Wild bugs hide in heavily downloaded open-source scientific libraries too:** BlindTrial surfaced `6` genuine upstream bugs across `76` real papers (`5/40` in `real_papers_40` plus `online-ml/river@40c3190` `EWMean.update` line 52 zero-state reset in `RP12R6`), independently proved by multiple frontier labs without reading target code in Stage 1.
4. **Opt-in prompt versions and explicit release gates protect backward compatibility and open-source provenance:** Shipping `prompt_version="v1.0"` alongside untouched `v0.9`/`v0.8`, maintaining a `74/74` self-tested deliverable and open-source release verifier (checking MIT `LICENSE`, `THIRD_PARTY_NOTICES.md` across all 54 upstream repos + Sakana Sections 3.1-3.3 scope, zero secrets, zero workstation paths, and `0`-tell `m57`), and verifying clean zero-dependency wheel installs make `v1.0.0` publication-ready.
