<!-- mechanism-card:not-a-mechanism-proposal: living engineering playbook summarizing completed BlindTrial rounds 0 to v0.9.0 Round 5 -->
# BlindTrial Recursive Engineering Rounds Playbook (`v0.9.0`)

**Updated:** 2026-12-15
**Active Milestone:** Round 5 Recursive Engineering (`v0.9.0`, pre-registered plan `9690406`, core fixes `68463c8`, brand-new unseen `4x3` domain-balanced 12-paper blind holdout + sighted re-runs at `b232860`, post-audit `sandbox.py`/`client.py`/`differential.py`/`runner.py`/`cli.py` hardening; `holdout_sealed/` permanently locked `SCORED_ONCE` at `v0.6.0-freeze-code` `24aafa1` / `1b3e528`)
**Audited Composite Progression:** `4.69` (Round 0) -> `7.45` (Round 1) -> `8.26` (Round 2) -> `8.73` (Round 3) -> `8.84` (Freeze `v0.6.0`) -> `8.88` (`v0.7.0` Real-40) -> `9.13` (`v0.8.0` Round 4) -> **`9.36 / 10.0`** (`v0.9.0` Round 5; `0` Critical, `0` Developing, `12/12` Frontier or higher, **`9` Best-in-Class [Dimensions 1, 2, 3, 7, 8, 9, 10, 11, 12]**)
**Checking Looks Spent:** `4 / 8` (`C01` blind in Round 1; `C02` sighted in Round 2; `C03` OpenAI Codex sighted and `C04` Google Gemini 4 Low sighted in Round 3)
**Sealed Holdout Custody:** `24 / 24` files in `holdout_sealed/` (`sealed_12`) scored once at `1b3e528` (`F01_codex` + `F01_gemini4`) with all 24 cryptographic file digests unchanged and permanently locked `SCORED_ONCE`. Throughout this playbook, CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, JSON means JavaScript Object Notation, and Nondisc means raw convictions stripped by paired clean-twin verification.

## 1. Round 5 (`v0.9.0`): Unseen `4x3` Blind 12-Paper Holdout (`RP12R5`), Sighted Re-Runs (`RP12B_v09`, `RP40_v09`), and Stratified 64-Paper Summary (`535` Opaque Receipts)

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

## 6. Durable `v0.9.0` Lessons and Round 6 (`v1.0.0`) Backlog

1. **Zero-token probes scale to published research code when driven by neutral contract invariants:** Declaring mathematical invariants (`metric_bounds`, `prefix_invariant_metrics`, `is_row_order_invariant`) with zero knowledge of planted bugs lifted `H03_probes` from `0/40 -> 9/40` disc (catching genuine upstream wild bug `a10_sakana_multistyle_gpt` at `0` tokens!), `2/12 -> 5/12` on `RP12B_v09`, and `7/12` (`58.3%`) on unseen `RP12R5` with **`0/57` (`0.0%`) clean FP and `0` errors** across all 64 real papers.
2. **Never pass multi-file source bundles via command-line interface (CLI) `argv`:** Passing `sktime`/`agentpy` source via `agy -p` hit Linux's `128 KiB` `MAX_ARG_STRLEN` cliff (`[Errno 7]`). Switching `cli:agy` to `--input-format stream-json` over `stdin` removes the `argv` size limit permanently (verified live at `160 KB`).
3. **Never add a new `prompt_version` without an explicit version-set invariant test:** Omitting `"v0.9"` from `differential.py:217`'s `{"v0.5", "v0.8"}` set silently reset `min_probes_before_stop=0` and cost Codex `H02` 20 Turn-1 stops (`28/40 -> 18/40`). Closed and guarded by both `tests/test_differential.py` and `verify_blindtrial_deliverables.py` (`m61`).
4. **Queued Round 6 (`v1.0.0`) items:** (a) live-verify recovered Codex `H02`, `agy` stream-json stdin on `r5h03`/`r5h05`, `pair.name` `unique_kills_over_h03`, and `H03` continue-past-`INCONCLUSIVE` (+ escalate `INCONCLUSIVE` inside `_run_h03_then_h08`), (b) tighten Codex Stage-2 `H08_confirm_H10` & `H10` clean FP from `15.2%` (`5/33`) down to `<= 5%` without losing recall, (c) add Docker `OMP/OPENBLAS/MKL_NUM_THREADS=1` inside `_OpaqueTargetBroker` and log `docker_image` in `BenchmarkComparisonReport`, and (d) add a `0`-tell blind bank verified by `m57` plus a 3rd live vendor (Anthropic Claude) once billing resumes.
