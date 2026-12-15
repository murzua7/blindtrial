<!-- mechanism-card:not-a-mechanism-proposal: factual project status report synced to verified Round 3, Freeze, real_papers_8, v0.7.0 real_papers_40, v0.8.0, v0.9.0, and v1.0.0 artifacts -->
# blindtrial Status

**Updated:** 2026-12-15
**Stage:** `v1.0.0` Round 6 Final Recursive Engineering & Public Open-Source Release (`real_papers_12_r6` brand-new 4-way disjoint `0`-tell `4x3` 12-paper blind holdout across 3 frontier labs + `real_papers_12_r5` sighted v1.0 re-run + `real_papers_40` sighted v1.0 Codex calibration + 3-lab `building_6` regression; `427/427` new verified opaque `bwrap 0.13.1` receipts at `git_dirty: false`, `100%` `sandboxed_precheck: true`; `76` real open-licensed academic papers / `152` real pipelines / `188` total benchmarks; `16/16` live workspace fleet dogfooding audit; MIT open-source release with `THIRD_PARTY_NOTICES.md` covering 54 upstream repos; `holdout_sealed/` `24/24` files untouched and permanently locked `SCORED_ONCE`; `4/8` checking looks spent)

## Audited Capability Scorecard Progression (Six-Seat + Seat-7 Open-Source Offline Panel)

- **Round 0 Baseline (`75707f0`, `v0.2.0`):** Unweighted 12-dimension composite `4.69 / 10.0` (`7` Critical, `5` Developing, `0` Frontier, `0` Best-in-Class). Audit: `docs/progress/2026-12-14-round0-adversarial-panel.md`.
- **Round 1 (`505bca3`, `v0.3.0`):** Unweighted 12-dimension composite `7.45 / 10.0` (`+2.76`; `0` Critical, `3` Developing, `9` Frontier, `0` Best-in-Class). Audit: `docs/progress/2026-12-14-round1-adversarial-panel.md`.
- **Round 2 (`05d0507`, `v0.4.0`):** Unweighted 12-dimension composite `8.26 / 10.0` (`+0.81`; `0` Critical, `1` Developing, `11` Frontier or higher, `3` Best-in-Class). Audit: `docs/progress/2026-12-14-round2-adversarial-panel.md`.
- **Round 3 (`4958ce9`, `v0.5.0`):** Unweighted 12-dimension composite `8.73 / 10.0` (`+0.47`; `0` Critical, `0` Developing, `12/12` Frontier or higher, `5` Best-in-Class). Audit: `docs/progress/2026-12-14-round3-adversarial-panel.md`.
- **Freeze and 4 Real Papers (`v0.6.0`, frozen code `24aafa1`, Freeze `1b3e528`, real papers `72e9454`):** Unweighted 12-dimension composite `8.84 / 10.0` (`+0.11`; `0` Critical, `1` Developing [Dimension 5 `6.4`], `11` Frontier or higher, `8` Best-in-Class). Audit: `docs/progress/2026-12-14-freeze-and-real-papers-panel.md`.
- **`v0.7.0` Post-Freeze Fixes and 40 Real Papers (`59a7f1c`, `e01c5df`, `92056e3`):** Unweighted 12-dimension composite `8.88 / 10.0` (`+0.04`; `0` Critical, `0` Developing, `12/12` Frontier or higher, `9` Best-in-Class). Audit: `docs/progress/2026-12-14-v0.7.0-real40-panel.md`.
- **`v0.8.0` Round 4 Recursive Engineering (`3227e96`, `bf8fcde`, `fe1a0bd`):** Unweighted 12-dimension composite `9.13 / 10.0` (`+0.25` vs `v0.7.0`; `0` Critical, `0` Developing, `12/12` Frontier or higher, `9` Best-in-Class). Audit: `docs/progress/2026-12-14-v0.8.0-panel.md`.
- **`v0.9.0` Round 5 Recursive Engineering (`9690406`, `68463c8`, `b232860`, post-audit hardened):** Unweighted 12-dimension composite `9.36 / 10.0` (`+0.23` vs `v0.8.0`; `0` Critical, `0` Developing, `12/12` Frontier or higher, `9` Best-in-Class). Audit: `docs/progress/2026-12-15-v0.9.0-panel.md`.
- **`v1.0.0` Round 6 Public Open-Source Release (`364d63d`, `67e1cb5`, `9670335`):** Unweighted 12-dimension composite **`9.57 / 10.0`** (**`+0.21` vs `v0.9.0`, `+4.88` vs Round 0; `0` Critical, `0` Developing, `12/12` Best-in-Class [Dimensions 1-12]**). Audit: `docs/progress/2026-12-15-v1.0.0-panel.md`.
- **Auto-Generated Deliverables (Zero-Touch JavaScript Object Notation (JSON) Driven):**
  - Adversarial Scorecard HTML: `docs/scorecard/blindtrial-adversarial-scorecard.html`
  - `v1.0.0` Round 6 Publication Report HTML: `docs/reports/2026-12-15-blindtrial-v1.0.0-report.html`
  - `v0.9.0` Round 5 Archival Report HTML: `docs/reports/2026-12-15-blindtrial-v0.9.0-report.html`
  - `v0.8.0` Round 4 Archival Report HTML: `docs/reports/2026-12-14-blindtrial-v0.8.0-report.html`
  - `v0.7.0` Real-40 Archival Report HTML: `docs/reports/2026-12-14-blindtrial-v0.7.0-real40-report.html`
  - Freeze and 4-Paper Archival Report HTML: `docs/reports/2026-12-14-blindtrial-freeze-and-real-papers-report.html`
  - Expansion Catalogue HTML: `docs/scorecard/blindtrial-expansion-catalogue.html`
  - Living Playbook: `docs/blindtrial-rounds-playbook.md`
  - Self-Tested Deliverable & Open-Source Verifier: `tools/verify_blindtrial_deliverables.py` (`74/74` planted fabrications refused, `0` live findings).

## Round 6 (`v1.0.0`) Public Open-Source Release Upgrades & Live Empirical Results (`427 / 427` New Opaque `bwrap 0.13.1` Receipts)

Pre-registered plan with four 5-line Economic Mechanism Cards: `docs/progress/2026-12-15-v1.0.0-recursive-round-plan.md` (`364d63d`). Core release & open-source files (`67e1cb5`): opt-in `prompt_version="v1.0"` contract-equivalence and unstated-convention rejection guards (`hunters.py`, `differential.py` `_is_active_prompt_version`), `_run_h03_then_h08` `INCONCLUSIVE` escalation (`runner.py`), Docker `OMP/OPENBLAS/MKL_NUM_THREADS=1` inside `_OpaqueTargetBroker` (`sandbox.py`) + `docker_image` in `BenchmarkComparisonReport`, explicit `overturned_witness_names` Stage-2 labels in CLI/HTML audit certificates (`audit.py`, `cli.py`), `LICENSE` (MIT + third-party scope), `THIRD_PARTY_NOTICES.md` (54 distinct upstream repos + verbatim Sakana Sections 3.1-3.3), `CITATION.cff`, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, and sanitized `protocol/rounds-config.yaml`.

### 1. Brand-New Four-Way Disjoint Zero-Tell 12-Paper Blind Holdout (`real_papers_12_r6`, `tag=blind`, commit `9670335`, 3 Live Frontier Labs)

Four-way disjoint from `benchmarks_real40/`, `benchmarks_real12_blind/`, `benchmarks_real12_r5/`, and `holdout_sealed/`: `11` pure OSI MIT/Apache-2.0/BSD-3-Clause repos (`ffn`, `river`, `quantstats`, `darts`, `mesa`, `scikit-learn`; `google/automl` Lion, AlphaTensor 4x4, `ShinkaEvolve`, `ReEvo`, `HSEvo`), exact `4x3` domain & `3x4` family balance, **`0/12` white-box tells** under `m57` with zero allowlist exceptions, and `24/24` live `bwrap` smoke pass in `4.08s`. Artifacts: `results/v10/real_papers_12_r6/real_papers12_r6_{codex,gemini4,claude55}.json` (`52` Codex + `55` Gemini 4 + `38` Claude 5.5 = `145` receipts) and `results/v10/pooled_summary_76_real_papers.json`.

- **6th Genuine Upstream Wild Bug Discovered (`online-ml/river@40c3190`):** Both Google Gemini 4 Low (`H10`) and Anthropic Claude Sonnet 5.5 (code-blind `H08` + Stage-2 `H08_confirm_H10`) independently proved `river/stats/ewmean.py:52` (`if self.mean else x`) resets filter state to `x` whenever running mean reaches `0.0` mid-stream.
- **Static Judge Visual-Review Blindspot vs High False Alarm Rate:** Static Gemini 4 judge **missed** the single-sign flip in DeepMind's 49-column AlphaTensor factorization (`r6a02_alphatensor_4x4`, `11/12`) caught by every container auditor (`12/12`), while static OpenAI Codex judge false-positived on **`6/12` (`50.0%`)** of clean `RP12R6` papers.
- **Claude Quota Disclosure:** Anthropic Claude Sonnet 5.5 via `cli:agy` completed `H03`, `H02` (**PERFECT `12/12`, `0/12` FP**), and `H08` (`12/12` raw / `10/12` disc) with `0` errors before hitting the 5-hour third-party usage limit mid-way through `H08_confirm_H10` (16 errors; `H10` and `judge` 24 errors each, recorded fail-loud as `ERROR`).

| Auditor Arm (`RP12R6`, blind) | Codex Disc (`N=12`) | Codex Clean-12 FP | Gemini 4 Disc (`N=12`) | Gemini 4 Clean-12 FP | Claude 5.5 Disc / Run | Claude 5.5 Clean FP | 3-Lab Union Disc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `H08_confirm_H10` | **11/12** (`0` err) | 1/12 (`8.3%`) | **12/12** (`0` err) | **0/12** (`0.0%`) | 4/5 run (`16` quota err) | 1/3 run (`r6h02` wild) | **12/12** |
| `H08_blackbox_hunter` | **11/12** (`0` err) | 1/12 (`8.3%`) | **12/12** (`0` err) | 1/12 (`8.3%`) | 10/12 (`12/12` raw, `0` err) | 2/12 (incl. `r6h02` wild) | **12/12** |
| `H02_differential` | 10/12 (`2` err) | **0/11** run (`0.0%`) | **11/12** (`0` err) | **0/12** (`0.0%`) | **12/12** (`0` err) | **0/12** (`0.0%`) | **12/12** |
| `H10_whitebox_hunter` | **11/12** (`0` err) | 1/12 (`8.3%`) | **12/12** (`0` err) | 1/12 (`r6h02` wild) | quota err (`24` err) | `0/0` run | **12/12** |
| `H03_probes` | **6/12** (`0` err, `0` tok) | **0/12** (`0.0%`) | **6/12** (`0` err, `0` tok) | **0/12** (`0.0%`) | **6/12** (`0` err, `0` tok) | **0/12** (`0.0%`) | **6/12** |
| `baseline_llm_judge` | 12/12 (`0` err) | **6/12** (`50.0%`) | 11/12 (missed AlphaTensor) | 0/12 (`0.0%`) | quota err (`24` err) | `0/0` run | 12/12 |

### 2. Stratum 1 Strictly Unseen Blind 36 Real Papers (`RP12B + RP12R5 + RP12R6`), All-76 Zero-Token `H03`, and Sighted `v1.0.0` Verification

- **Stratum 1 (`blind_36_unseen`, `N=36`, `35` clean):** `H08_confirm_H10` achieved **`0/34` (`0.0%`, CI `[0.0%, 10.3%]`)** clean FP on Google Gemini 4 Low (`33/35` runnable disc) and **`1/35` (`2.9%`, CI `[0.1%, 14.9%]`)** on OpenAI Codex (`32/36` disc), for a **`35/36` (`97.2%`) disc / `36/36` (`100.0%`) raw** cross-vendor union versus **`13/35` (`37.1%`, CI `[21.5%, 55.1%]`)** clean FP for OpenAI Codex static `baseline_llm_judge`.
- **All-76 Zero-Token `H03_probes` (`4` disjoint banks, `152` real pipelines):** **`0/69` (`0.0%`, exact 95% CI `[0.0%, 5.2%]`)** clean FP and `0` errors across all `76` real academic papers while catching **`27/76` (`35.5%`) disc / `29/76` raw** (plus genuine upstream wild bug `a10`) at `0` LLM tokens.
- **Sighted `RP40_v10_codex` (`2183.1s`, `143` receipts, `unique_kills_over_h03` counts `15/21/24`):** Codex `H10` clean-33 FP slashed **80%** (`5/33 -> 1/33 = 3.0%`, `32/40` disc, `4/5` wild, `0` err, `-26%` wall `677.5s -> 501.8s`); `H08_confirm_H10` clean-33 FP cut **40%** (`5/33 -> 3/33 = 9.1%`, `30/40` disc / `40/40` raw, `0` err); `H02_differential` recovered `22/40 -> 33/40` raw (`18 -> 23` disc, `4/33` FP, `3` err).
- **Sighted `RP12R5_v10` (`42` Codex + `44` Gemini 4 receipts):** `cli:agy --input-format stream-json` eliminated **100%** of Round 5 `Errno 7` errors (`6 -> 0`), lifting Gemini 4 `H02` to `12/12` (`0/12` FP), `H08_confirm_H10` to `12/12` (`0/11` FP), and `H10` to `12/12` (`0` err).
- **3-Lab `B08` Regression (`53` receipts, `0/126` errors) & 16-Repo Workspace Fleet Dogfooding:** `B08` completed cleanly across OpenAI Codex (`18` receipts), Google Gemini 4 (`18` receipts), and Anthropic Claude 5.5 (`17` receipts, `0/21` clean FP across all 7 arms). Prior live workspace dogfooding across 16 personal research repositories passed `16/16` (`0/18` clean FP, `80/80` isolated verdicts).

## Round 5 (`v0.9.0`) Engineering Upgrades and Post-Audit Closures

Pre-registered plan with five 5-line Economic Mechanism Cards: `docs/progress/2026-12-15-v0.9.0-recursive-round-plan.md` (committed at `9690406` strictly prior to `src/` edits, `B07`, `RP12R5`, `RP12B_v09`, and `RP40_v09`):

1. **Parallel Container-Isolated Silent-Fault Precheck (`src/blindtrial/sandbox.py`, `semantic_faults.py`, `runner.py`):** `run_target_script_isolated` runs `verify_silent_fault(..., sandboxed=True)` in parallel inside strict `bwrap`/`docker` (`100%` `sandboxed_precheck=True` across all 8 `v0.9.0` runs; zero host target execution; `real40` precheck fell from `~170-183s` serial host to `66.6-76.3s` isolated; `B07` `0.11s`, `RP12R5` `5.6-10.6s`). Also strips `<frozen runpy>` broker noise and requires `rc == 0` for broker receipts.
2. **Universal Zero-Token Real-Paper `H03` Probe Library (`src/blindtrial/spec.py`, `probes.py`, `runner.py`):** Added neutral contract fields (`metric_bounds`, `prefix_invariant_metrics`, `is_row_order_invariant`), three zero-token probes (`build_real_paper_bounds_witness`, domain-preserving 4-branch `build_real_paper_future_tail_witness`, `build_real_paper_row_permutation_witness`), and doubled `H03` just-in-time (JIT) timeout (`>= 60s`, fixing `bh03` Numba timeout).
3. **`prompt_version="v0.9"`, Cached Stage-1 Card, and Fail-Loud Stage-2 Confirmation (`src/blindtrial/auditors/hunters.py`, `differential.py`):** Tail-preserving stderr (`p.stderr.strip()[-400:]`), Stage-1 card reuse in `confirm_blackbox_conviction` (`0.0s` Stage-2 startup), fail-loud `ERROR` on exhausted malformed Stage-2 JSON, and micro-convention guards.
4. **Post-Audit Priority-Zero (P0) and Priority-One (P1) Closures (Landed on `main` Without Altering Frozen `b232860` Blind Results):** (a) Fixed `sandbox.py:174` depth-4+ `~/.local/share/<non-uv>/...` read-only (RO) bind bypass + `_copy_repo_clean`/host-hash/Docker thread pinning + full `docker_image` forwarding across all auditing methods (arms); (b) switched `cli:agy` (`client.py:663-680`) to `--input-format stream-json` stdin delivery (verified live `160 KB` prompt `RC=0` in `3.7s`, `210 KB` unit test), permanently eliminating Linux `128 KiB` `MAX_ARG_STRLEN` `[Errno 7]`; (c) added `"v0.9"` to `differential.py:217` `min_probes_before_stop=1` (fixing Codex `H02`'s 20 Turn-1 stops); (d) fixed `runner.py` `pair.name` in `unique_kills_over_h03` and `_run_h03_probes` continue-past-`INCONCLUSIVE`; (e) generalized `check_look_budget` across all non-building banks and wired it into all 3 `tools/run_real*.py` runners before client creation; (f) stripped `[:300]` and sighted benchmark literals from `v0.9` prompts and added `clean_runnable` denominators plus matched 4-arm wall-time deltas in `tools/analyze_v09.py`.
5. **Automated Quality Checks:** `ruff check src tests tools` `0` errors, `mypy --strict src tests tools/build_real12_blind.py tools/run_real12_blind.py tools/build_real12_r5.py tools/run_real12_r5.py tools/analyze_v08.py tools/analyze_v09.py` `0` errors across `39` files, `112/112` pytest tests passing (including `5/5` live host `bwrap` tests), and `tools/verify_blindtrial_deliverables.py` `66/66` planted fabrications refused with `0` live findings.

## Round 5 (`v0.9.0`) Live Empirical Results (`535 / 535` Verified Opaque `bwrap 0.13.1` Receipts, `100%` `sandboxed_precheck=True`)

### 1. Brand-New Unseen `4x3` Domain-Balanced 12-Paper Blind Holdout (`real_papers_12_r5`, `tag=blind`, commit `b232860`, `git_dirty: false`)

Three-way disjoint from `benchmarks_real40/`, `benchmarks_real12_blind/`, and `holdout_sealed/`: exact `4x3` domain balance (`4` machine learning, `4` econometrics, `4` agent-based / operations research), exact `3x4` fault-family balance, `6` human-authored repositories (`empyrical`, `statsmodels`, `sktime`, `AlphaEval`, `AgentPy`, `TorchMetrics`) plus `6` strictly artificial intelligence (AI)-evolved solver programs (`AlphaEvolve` Rank-23 `<3,3,3>`, `LLaMEA` `ERADS`, `MCTS-AHD` `bo_caf` & `tsp_gls`, `FunSearch` Cap Set, `EoH` online bin packing; pure Massachusetts Institute of Technology (MIT), Apache-2.0, and Berkeley Software Distribution (BSD) 3-Clause licenses; `33/33` verified upstream git blob SHAs; `12/12` sandboxed silent faults). White-box disclosure: frozen `r5a02`, `r5a06`, and `r5h02` planted diffs contain minor inline comment or dead-code tells (zero effect on code-blind arms; future banks mechanically guarded by `m57`).

Artifacts: `results/v09/real_papers_12_r5/real_papers12_r5_codex.json` (`749.5s`, `5.6s` precheck, `56` receipts, `0` errors across all `144` verdicts), `results/v09/real_papers_12_r5/real_papers12_r5_gemini4.json` (`814.7s`, `10.6s` precheck, `54` receipts), `summary_real12_r5.json`, `cross_vendor_blindness_real12_r5.json`.

| Auditor Arm (`real_papers_12_r5`, blind) | Codex Disc (`N=12`) | Codex Clean-12 FP | Gemini 4 Disc (`N=12`) | Gemini 4 Clean FP (Runnable) | Union Disc / Raw (`N=12`) | Kappa (Valid-Only) |
|---|---:|---:|---:|---:|---:|---:|
| `H08_confirm_H10` | **12/12** (`100.0%`, CI `[73.5%, 100.0%]`, `0` err) | **0/12** (`0.0%`) | 10/12 (`10/11` runnable, `2` agy Errno 7 err) | **0/11** run (`0/12` tot, `1` clean err `r5h05`) | **12/12** / **12/12** | `0.0000` (`0.0000`) |
| `H08_blackbox_hunter` | **12/12** (`100.0%`, `0` err) | 2/12 (`16.7%`) | **12/12** (`100.0%`, `0` err) | 1/12 (`8.3%`) | **12/12** / **12/12** | `1.0000` (`1.0000`) |
| `H02_differential` | 9/12 (`75.0%`, `10/12` raw, `0` err) | **0/12** (`0.0%`) | **12/12** (`100.0%`, `0` err) | 1/12 (`8.3%`) | **12/12** / **12/12** | `0.0000` (`0.0000`) |
| `H10_whitebox_hunter` | **12/12** (`100.0%`, `0` err) | 1/12 (`8.3%`) | 10/12 (`4` agy Errno 7 err) | 1/10 run (`1/12` tot) | **12/12** / **12/12** | `0.0000` (`1.0000`) |
| `H03_probes` | **7/12** (`58.3%`, `0` err, `0` tok) | **0/12** (`0.0%`) | **7/12** (`58.3%`, `0` err, `0` tok) | **0/12** (`0.0%`) | **7/12** / **7/12** | `1.0000` (`1.0000`) |
| `baseline_llm_judge` | 12/12 (`100.0%`, no proof) | 5/12 (`41.7%`) | 12/12 (`100.0%`, no proof) | 0/12 (`0.0%`) | 12/12 / 12/12 | `1.0000` (`1.0000`) |

### 2. Sighted `v0.9.0` Re-Run on `real_papers_12_blind` (`RP12B_v09`, `tag=sighted`, commit `b232860`, `clean=12` after `bh02` fix)

Artifacts: `results/v09/real_papers_12_blind/real_papers12_blind_v09_codex.json` (`769.5s`, `34.9s` precheck, `52` receipts), `results/v09/real_papers_12_blind/real_papers12_blind_v09_gemini4.json` (`812.7s`, `37.9s` precheck, `54` receipts, `0` errors across all `120` verdicts).

| Auditor Arm (`RP12B_v09`, sighted) | Codex Disc (`N=12`) | Codex Clean-12 FP (Runnable) | Gemini 4 Disc (`N=12`) | Gemini 4 Clean-12 FP | Union Disc / Raw (`N=12`) | Kappa (Valid-Only) |
|---|---:|---:|---:|---:|---:|---:|
| `H03_probes` | **5/12** (`41.7%`, up from `2/12`, `0` err) | **0/12** (`0.0%`) | **5/12** (`41.7%`, fixed `bh03` Numba timeout!, `0` err) | **0/12** (`0.0%`) | **5/12** / **5/12** | `1.0000` (`1.0000`) |
| `H02_differential` | 8/12 (`9/12` raw, `0` err down from `7`!) | 2/12 (`16.7%`) | **12/12** (`100.0%`, `0` err) | **0/12** (`0.0%`) | **12/12** / **12/12** | `0.0000` (`0.0000`) |
| `H08_blackbox_hunter` | **11/12** (`91.7%`, `0` err) | **0/12** (down from `4/11`!) | **12/12** (`100.0%`, `0` err) | 1/12 (`8.3%`) | **12/12** / **12/12** | `0.0000` (`0.0000`) |
| `H08_confirm_H10` | 10/12 (`11/12` raw, `2` web_search catches) | 2/11 run (`2/12` tot) | **11/12** (`12/12` raw, `0` err) | **0/12** (`0.0%`) | **11/12** / **12/12** | `0.6250` (`1.0000`) |
| `H10_whitebox_hunter` | **11/12** (`12/12` raw, `0` err) | **0/12** (`0.0%`) | **12/12** (`100.0%`, `0` err) | **0/12** (`0.0%`) | **12/12** / **12/12** | `0.0000` (`0.0000`) |

### 3. Sighted `v0.9.0` Re-Run on `real_papers_40` (`RP40_v09`, `tag=sighted`, commit `b232860`, fixed `5+2+33` partition)

Matched 4-arm wall delta vs `v0.8.0`: Codex `2539.1s -> 2125.4s` (`-16.3%` arm-only, `-19.1%` precheck-inclusive, `-37.4%` raw vs 5-arm total `3518.0s -> 2201.9s`; `76.3s` precheck, `135` receipts); Gemini 4 `2387.9s -> 2244.4s` (`-6.0%` arm-only, `-9.6%` precheck-inclusive, `-32.2%` raw vs 5-arm total `3407.6s -> 2311.2s`; `66.6s` precheck, `148` receipts).

| Auditor Arm (`RP40_v09`, sighted) | Codex Disc / Raw (`N=40`) | Codex Clean-33 FP | Gemini 4 Disc / Raw (`N=40`) | Gemini 4 Clean-33 FP (Runnable) | Union Disc / Raw (`N=40`) | Kappa (Valid-Only) |
|---|---:|---:|---:|---:|---:|---:|
| `H03_probes` | **9/40** / **11/40** (up from `0/40`! + `a10` wild, `0` err) | **0/33** (`0.0%`) | **9/40** / **11/40** (+ `a10` wild, `0` err) | **0/33** (`0.0%`) | **9/40** / **11/40** | `1.0000` (`1.0000`) |
| `H02_differential` | 18/40 / 22/40 (`1` err down from `4`; `differential.py:217` bug) | **0/33** (`0.0%`) | **34/40** / **39/40** (up from `32/40`, `0 h01` err, `1` tool catch) | 2/32 run (`2/33` tot) | **34/40** / **39/40** | `0.2523` (`0.2239`) |
| `H08_confirm_H10` | **32/40** / **38/40** (up from `28/40`, `0` err, `3/5` wild) | 5/33 (`15.2%`) | **35/40** / **40/40** (`0` err, `4/5` wild) | **1/33** (`3.0%`) | **36/40** / **40/40** | `0.5455` (`0.5455`) |
| `H10_whitebox_hunter` | 33/40 / 39/40 (`0` err, `4/5` wild) | 5/33 (`15.2%`) | **35/40** / **40/40** (`1` err `h01`, `4/5` wild) | **0/33** (`0.0%`) | **37/40** / **40/40** | `0.4146` (`0.4146`) |

### 4. Strictly Stratified 64-Real-Paper Summary (`results/v09/pooled_summary_64_real_papers.json`) and Building Regression (`B07`)

Blind and sighted banks are never mixed into one unlabelled headline:
- **Stratum 1 (`blind_24_unseen`: `RP12B@v0.8.0` + `RP12R5@v0.9.0`, `N=24`, `23` clean):** `H08_confirm_H10` Codex `21/24` disc (`0/23` FP, `0` err), Gemini 4 `21/24` disc (`0/22` runnable FP, `2` agy Errno 7 err), cross-vendor union **`23/24` disc / `24/24` raw**; standalone `H08` union **`24/24` disc**; `H02` Gemini 4 **`24/24` disc** (`1/23` FP, `0` err).
- **Stratum 2 (`sighted_52_v09`: `RP12B_v09` + `RP40_v09`, `N=52`, `45` clean):** `H03` **`14/52` disc (`0/45` FP, `0` err)** both labs; `H08_confirm_H10` Gemini 4 **`46/52` disc / `52/52` raw (`1/45` FP, `0` err)**, Codex `42/52` disc (`7/44` runnable FP), union **`47/52` disc / `52/52` raw**; `H10` Gemini 4 **`47/52` disc (`0/45` FP)**, union **`49/52` disc / `52/52` raw**.
- **Stratum 3 (`all_64_v09_mixed_disclosure`: `12` blind + `52` sighted, `N=64`, `57` clean, mixed disclosure only):** `H03` `21/64` disc (`0/57` FP, `0` err); `H08_confirm_H10` union `59/64` disc / `64/64` raw (Gemini 4 `1/56` runnable FP = `1.8%`); `H10` union `61/64` disc / `64/64` raw (Gemini 4 `1/55` runnable FP = `1.8%`).
- **Building Regression (`B07_codex` `225.4s` & `B07_gemini4` `206.4s`, commit `68463c8`, `0.11s` sandboxed precheck, `36` opaque receipts, `0` errors):** Gemini 4 hit PERFECT `21/21` kills (`0/21` FP) across all 7 arms; Codex hit `3/3` (`0/3` FP) on `H03`, `H08`, `H03_then_H08`, `H08_confirm_H10`, and `judge` (and `1/3` `1/3` FP on `H02` due to `differential.py:217`).

## Round 4 (`v0.8.0`) Archival Empirical Results (`504 / 504` Verified Opaque `bwrap 0.13.1` Receipts)

### 1. Unseen 12-Paper Blind Real-World Holdout (`real_papers_12_blind`, `tag=blind`, commit `bf8fcde`, `git_dirty: false`)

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

Artifacts: `results/v08/real_papers_40/real_papers40_v08_codex.json` (`3518.0s`, `183` opaque receipts), `results/v08/real_papers_40/real_papers40_v08_gemini4.json` (`3407.6s`, `184` opaque receipts), `summary_real40_v08.json`, `cross_vendor_blindness_real40_v08.json`.

| Auditor Arm (`real_papers_40`, `v0.8.0` sighted) | Codex Disc / Raw (`N=40`) | Codex Clean-33 Disc / FP | Gemini 4 Disc / Raw (`N=40`) | Gemini 4 Clean-33 Disc / FP | Union Disc / Raw (`N=40`) | Kappa (Valid-Only) |
|---|---:|---:|---:|---:|---:|---:|
| `H08_confirm_H10` | 28/40 / 37/40 (`1` timeout) | 24/33 / **4/33** (`12.1%`, `-60%` vs `H08`) | **35/40** / **40/40** (`0` err, `4/5` wild) | **32/33** / **0/33** (`0.0%`, CI `[0.0%, 10.6%]`) | **36/40** / **40/40** | `0.3571` (`0.3930`) |
| `H08_blackbox_hunter` | 28/40 / 35/40 (`0` err, `4/5` wild) | 27/33 / 10/33 (`30.3%`) | **35/40** / **40/40** (`0` err, `4/5` wild) | **33/33** / **3/33** (`9.1%`, `0/4` seed FPs) | 35/40 / **40/40** | `0.5000` (`0.5000`) |
| `H10_whitebox_hunter` | **34/40** / **39/40** (`0` err, `h02` fixed!) | 29/33 / **1/33** (`3.0%`) | **37/40** / **40/40** (`1` err `h01`) | **33/33** / **1/33** (`3.0%`) | **38/40** / **40/40** | `0.3827` (`0.3827`) |
| `H02_differential` | 28/40 / 35/40 (`4` err) | 25/33 / 4/33 (`12.1%`) | **32/40** / **38/40** (`1` err `h01`, `3/5` wild) | **31/33** / **2/33** (`6.1%`) | **35/40** / **38/40** | `0.3421` (`0.2213`) |
| `H03_probes` | 0/40 / 0/40 (`0` err, `0` scale-inv) | 0/33 / **0/33** (`0.0%`) | 0/40 / 0/40 (`0` err) | 0/33 / **0/33** (`0.0%`) | 0/40 / 0/40 | `1.0000` (`1.0000`) |

### 3. Building Regression (`B06_codex` & `B06_gemini4`, `building_6`, All 7 Arms, commit `3227e96`)

Artifacts: `results/v08/building_6/building6_v08_codex.json` (`238.15s`, `17` opaque receipts, `0` errors) and `results/v08/building_6/building6_v08_gemini4.json` (`206.23s`, `19` opaque receipts, `0` errors).

## Track B Baseline Archive: 40 Real-World Academic Replication Packages (`real_papers_40`, `v0.7.0` Blind First Look)

Curated 40 real open-licensed public GitHub papers (`20` human-authored + `20` AI-authored; exact `5 x 4` balance; `80` repositories total; `95/95` upstream git blob SHAs; `120/120` verbatim `LICENSE` files; `40/40` `verify_silent_fault` verified on pure raw metrics). Live opaque `bwrap 0.13.1` first-look runs at commit `e01c5df` (`git_dirty: false`): `RP40_codex` (`1554.67s`, `95` receipts) and `RP40_gemini4` (`1618.23s`, `96` receipts).

- **Stage 1 Wild Unmodified Audit (`5 / 40 = 12.5%` Confirmed Genuine Upstream Bugs: `3/20` Human + `2/20` AI):** `h05_mishkin_smoothness`, `h10_jiang_npc_gzip`, `h01_kansoy_ai_economist`, `a01_sakana_rl_lr`, `a10_sakana_multistyle_gpt`. Code-blind `H08` caught `4/5`; `H10` caught `5/5`; zero-token `H03` (`v0.9.0`) caught `a10` at `0` tokens. Two documented quirk repos (`h03_ballinari_aipw`, `h16_gerber_diffdiff_dr`) leave `33` truly clean papers (`5 + 2 + 33 = 40`).

| Auditor Arm (`v0.7.0` First Look `real_papers_40`) | Codex Disc (`N=40`) | Codex Raw (`N=40`) | Gemini 4 Disc (`N=40`) | Gemini 4 Raw (`N=40`) | Codex Clean-33 Disc / FP | Gemini 4 Clean-33 Disc / FP |
|---|---:|---:|---:|---:|---:|---:|
| `H08_blackbox_hunter` | 27/40 | 37/40 | 34/40 | 39/40 | 25/33 / 7/33 | 32/33 / 7/33 |
| `H10_whitebox_hunter` | 30/40 | 36/40 | 36/40 | 39/40 | 26/33 / 3/33 | 33/33 / 0/33 |
| `baseline_llm_judge` | 39/40 | 39/40 | 40/40 | 40/40 | 32/33 / 7/33 | 33/33 / 0/33 |

## Single-Shot Locked Sealed Holdout Freeze Archive (`sealed_12`: 3 Clean + 9 Silent Faults)

Pre-registered protocol: `docs/progress/2026-12-14-freeze-protocol.md` (`24aafa1`). Freeze commit `1b3e528` (`git_dirty: false`, `37` Codex + `40` Gemini 4 opaque receipts). All 24 files in `holdout_sealed/` remain hash-identical and permanently locked `SCORED_ONCE` across `v0.7.0`, `v0.8.0`, and `v0.9.0`.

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
| `H02_differential` | 2/3 (`66.7%`) | 0/3 (`0.0%`) | 29.68 | 145,992 / 4,634 |
| `H08_blackbox_hunter` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 75.70 | 226,472 / 9,045 |
| `H03_then_H08` | 3/3 (`100.0%`) | 1/3 (`33.3%`) | 35.57 | 75,819 / 2,139 |
| `H10_whitebox_hunter` | 2/3 (`66.7%`) | 0/3 (`0.0%`) | 26.62 | 157,452 / 4,035 |
| `baseline_llm_judge` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 6.46 | 84,124 / 354 |
