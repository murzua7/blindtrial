<!-- mechanism-card:not-a-mechanism-proposal: living engineering playbook summarizing completed BlindTrial rounds 0 to v0.8.0 Round 4 -->
# BlindTrial Recursive Engineering Rounds Playbook (`v0.8.0`)

**Updated:** 2026-12-15
**Active Milestone:** Round 4 Recursive Engineering (`v0.8.0`, core fixes `3227e96`, unseen blind 12-paper holdout + sighted 40-paper re-run at `bf8fcde`, post-audit `H02` prompt + tooling/test hardening; `holdout_sealed/` permanently locked `SCORED_ONCE` at `v0.6.0-freeze-code` `24aafa1` / `1b3e528`)
**Audited Composite Progression:** `4.69` (Round 0) -> `7.45` (Round 1) -> `8.26` (Round 2) -> `8.73` (Round 3) -> `8.84` (Freeze `v0.6.0`) -> `8.88` (`v0.7.0` Real-40) -> **`9.13 / 10.0`** (`v0.8.0` Round 4; `0` Critical, `0` Developing, `12/12` Frontier or higher, **`9` Best-in-Class [Dimensions 1, 2, 3, 7, 8, 9, 10, 11, 12]**)
**Checking Looks Spent:** `4 / 8` (`C01` blind in Round 1; `C02` sighted in Round 2; `C03` OpenAI Codex sighted and `C04` Google Gemini 4 Low sighted in Round 3)
**Sealed Holdout Custody:** `24 / 24` files in `holdout_sealed/` (`sealed_12`) scored once at `1b3e528` (`F01_codex` + `F01_gemini4`) with all 24 cryptographic file digests unchanged and permanently locked `SCORED_ONCE`. Throughout this playbook, CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, JSON means JavaScript Object Notation, and Nondisc means raw convictions stripped by paired clean-twin verification.

## 1. Round 4 (`v0.8.0`): Unseen Blind 12-Paper Holdout (`RP12B`) and Sighted 40-Paper Re-Run (`RP40_v08`)

### 1.1 Unseen Blind 12-Paper Real-World Holdout (`real_papers_12_blind`, `tag=blind`, `bf8fcde`, `101` Opaque Receipts)

Zero overlap with `benchmarks_real40/` or `holdout_sealed/`: `6` human-authored repositories (Massachusetts Institute of Technology (MIT) and Apache-2.0 licenses) + `6` artificial intelligence (AI)-discovery benchmarks (`4` AI-evolved solvers + `2` AI-discovery benchmark evaluators across `4` new open-licensed repositories: `OpenEvolve`, `LLM4AD_Next` [Berkeley Software Distribution (BSD) 3-Clause license], `CodeEvolve`, `ThetaEvolve`), exact `3 x 4` fault-family balance, `29/29` verified upstream git blob SHAs, `36/36` verbatim `LICENSE` files. Partition: `0` confirmed wild bugs + `1` transparently disclosed contract-wording quirk (`bh02_agarwal_rliable` median phrasing vs upstream per-task run-mean median) + `11` truly clean papers.

| Auditor Method (`RP12B`, blind) | Codex Disc (`N=12`) | Codex Clean-11 FP | Gemini 4 Disc (`N=12`) | Gemini 4 Clean-11 FP | Union Disc (`N=12`) | Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `H08_confirm_H10` | **9/12** (`10/12` raw, `0` err) | **0/11** (`0.0%`) | **11/12** (`12/12` raw, `0` err) | **0/11** (**0/12** total) | **11/12** (`12/12` raw) | `0.4286` |
| `H08_blackbox_hunter` | 10/12 (`11/12` raw, `0` err) | 4/11 (`36.4%`) | **11/12** (`12/12` raw, `0` err) | 1/11 (`9.1%`) | **12/12** | `-0.1250` |
| `H02_differential` | 6/12 (`7` err) | 1/11 (`9.1%`) | **12/12** (`100.0%`, `0` err) | **0/11** (`0.0%`) | **12/12** | `0.0000` |
| `H10_whitebox_hunter` | **11/12** (`0` err) | **0/11** (`0/12` total) | **11/12** (`1` agy err) | **0/11** (`0.0%`) | 11/12 | `1.0000` |
| `H03_probes` | 2/12 (`2/2` scale-inv, `0` err) | **0/11** (`0.0%`) | 2/12 (`1` Numba timeout) | **0/11** (`0.0%`) | 2/12 | `1.0000` |
| `baseline_llm_judge` | 11/12 (`0` err) | 2/11 (fabricated `ba02`/`ba03`) | 12/12 (`0` err) | 0/11 (`0.0%`) | 12/12 | `0.0000` |

### 1.2 Sighted 40-Paper Real-World Re-Run (`real_papers_40`, `tag=sighted`, `bf8fcde`, `367` Opaque Receipts)

| Auditor Method (`RP40_v08`, sighted) | Codex Disc / Raw (`N=40`) | Codex Clean-33 Disc / FP | Gemini 4 Disc / Raw (`N=40`) | Gemini 4 Clean-33 Disc / FP | Union Disc (`N=40`) | Kappa (Valid) |
|---|---:|---:|---:|---:|---:|---:|
| `H08_confirm_H10` | 28/40 / 37/40 (`1` timeout) | 24/33 / **4/33** (`12.1%`) | **35/40** / **40/40** (`0` err, `4/5` wild) | **32/33** / **0/33** (`0.0%`) | **36/40** (`40/40` raw) | `0.3571` (`0.3930`) |
| `H08_blackbox_hunter` | 28/40 / 35/40 (`0` err) | 27/33 / 10/33 (`30.3%`) | **35/40** / **40/40** (`0` err, `4/5` wild) | **33/33** / **3/33** (`9.1%`) | 35/40 (`40/40` raw) | `0.5000` (`0.5000`) |
| `H10_whitebox_hunter` | **34/40** / **39/40** (`0` err) | 29/33 / **1/33** (`3.0%`) | **37/40** / **40/40** (`1` err `h01`) | **33/33** / **1/33** (`3.0%`) | **38/40** (`40/40` raw) | `0.3827` (`0.3827`) |
| `H02_differential` | 28/40 / 35/40 (`4` err) | 25/33 / 4/33 (`12.1%`) | **32/40** / **38/40** (`1` err `h01`) | **31/33** / **2/33** (`6.1%`) | **35/40** (`38/40` raw) | `0.3421` (`0.2213`) |
| `H03_probes` | 0/40 / 0/40 (`0` err) | 0/33 / **0/33** (`0.0%`) | 0/40 / 0/40 (`0` err) | 0/33 / **0/33** (`0.0%`) | 0/40 | `1.0000` (`1.0000`) |

### 1.3 Building Regression (`B06_codex` & `B06_gemini4`, All 7 Arms, `3227e96`, `36` Opaque Receipts, `0` Errors)

Live fixed dual-dataset negative-R^2 `H03_probes` hit `3/3` (`0/3` FP, `0` err) on both labs; `H08_confirm_H10` hit `3/3` (`0/3` FP, `0` err) on both labs, eliminating Gemini 4 standalone `H08` `1/3` clean FP in `+3.6s`.

## 2. Track B Baseline Archive: 40 Real Papers (`RP40_codex`, `RP40_gemini4`, `v0.7.0` Blind First Look)

Artifacts: `results/real_papers_40/real_papers40_codex.json` (`1554.67s`, `95` receipts) and `results/real_papers_40/real_papers40_gemini4.json` (`1618.23s`, `96` receipts). Stage 1 wild audit surfaced `5 / 40` (`12.5%`) confirmed genuine upstream bugs (`h05`, `h10`, `h01`, `a01`, `a10`; `4/5` caught code-blind by `H08`, `5/5` by `H10`). Stage 2: `H08_blackbox_hunter` `27/40` Codex (`25/33` / `7/33` FP) and `34/40` Gemini 4 (`32/33` / `7/33` FP); `H10_whitebox_hunter` `30/40` Codex (`26/33` / `3/33` FP) and `36/40` Gemini 4 (`33/33` / `0/33` FP).

## 3. Single-Shot Locked Freeze (`F01_codex`, `F01_gemini4`, `sealed_12`, `v0.6.0` Archive)

Artifacts: `results/freeze/sealed12_freeze_codex.json` (`1b3e528`, `279.90s`, `37` receipts), `results/freeze/sealed12_freeze_gemini4.json` (`1b3e528`, `272.19s`, `40` receipts). `H08_blackbox_hunter` `8/9` (`0/3` FP) Codex and `8/9` (`1/3` FP) Gemini 4 (union `9/9`, `kappa=-0.125`); `H10_whitebox_hunter` `7/9` (`1/3` FP) Codex and `9/9` (`0/3` FP) Gemini 4; `H02_differential` `7/9` (`0/3` FP) Gemini 4.

## 4. Round 3 Checking Bank Archive (`C03`, `C04`, `B05`)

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

## 5. Durable `v0.8.0` Lessons and `v0.9.0` Backlog

1. **Two-stage `H08_confirm_H10` resolves the real-paper false-positive trade-off without losing code-blind discovery:** Stage 1 discovers bugs strictly without reading source code, and Stage 2 only runs on Stage-1 convictions (`+10.9%` to `+24.5%` wall time, zero extra large language model (LLM) calls on `PASS`). Across `44` truly clean real papers (`11` blind `RP12B` + `33` sighted `RP40_v08`), Gemini 4 `H08_confirm_H10` achieved **`0 / 44` (`0.0%`, exact 95% CI `[0.0%, 8.0%]`)** clean false positives while catching `43/44` clean-discriminating planted bugs and `4/5` genuine wild bugs. On Codex, `H08_confirm_H10` cut clean FP `4/11 -> 0/11` on blind `RP12B` and `10/33 -> 4/33` (`-60%`) on `RP40_v08`.
2. **Never write `"assert"` in witness-generation prompts:** Seat 3 traced Codex `H02_differential`'s `7` crashes on `RP12B` (`4` on `RP40_v08`) directly to `differential.py:55` instructing the hunter to `"assert any analytic self-check"`, which caused Codex to emit Python `assert` statements (`AssertionError`, exit code `1`) rather than explicit `if`-branch `sys.exit(42)` / `sys.exit(0)`. Fixed in `_DIFFERENTIAL_SYSTEM_PROMPT_V08` post-audit for `v0.9.0`.
3. **Queued `v0.9.0` items:** (a) run `verify_silent_fault` precheck inside `bwrap` and in parallel to eliminate the `170s-183s` host-side precheck overhead (Seats 1 & 2), (b) pass Stage 1's cached black-box card into `confirm_blackbox_conviction` instead of collecting it twice, (c) block Stage-2 `reject_false_alarm` from overriding exact closed-form Stage-1 formula witnesses (`bh05` Codex catch) and return `INCONCLUSIVE` on exhausted malformed JSON, (d) lift Numba and JAX just-in-time (JIT) compiled `H03` timeout budget to `>= 60s` to prevent `bh03` cold-compile timeout, and (e) restore 3-vendor Anthropic Claude live real-paper coverage once subscription billing resumes.
