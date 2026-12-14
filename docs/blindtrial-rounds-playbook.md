<!-- mechanism-card:not-a-mechanism-proposal: living engineering playbook summarizing completed BlindTrial rounds 0 to v0.7.0 Real-40 -->
# BlindTrial Recursive Engineering Rounds Playbook (`v0.7.0`)

**Updated:** 2026-12-14
**Active Milestone:** Post-Freeze Engineering Fixes and 40-Paper Real-World Replication Benchmark (`v0.7.0`, core fixes at `59a7f1c`, 40-paper benchmark and live runs at `e01c5df`, post-audit `bwrap` forbidden-root hardening and valid-only kappa; `holdout_sealed/` remains permanently locked `SCORED_ONCE` at `v0.6.0-freeze-code` `24aafa1` / `1b3e528`)
**Audited Composite Progression:** `4.69` (Round 0) -> `7.45` (Round 1) -> `8.26` (Round 2) -> `8.73` (Round 3) -> `8.84` (Freeze `v0.6.0`) -> **`8.88 / 10.0`** (`v0.7.0` Real-40; `0` Critical, `0` Developing, `12/12` Frontier or higher, **`9` Best-in-Class [Dimensions 1, 2, 3, 7, 8, 9, 10, 11, 12]**)
**Checking Looks Spent:** `4 / 8` (`C01` blind in Round 1; `C02` sighted in Round 2; `C03` OpenAI Codex sighted and `C04` Google Gemini 4 Low sighted in Round 3)
**Sealed Holdout Custody:** `24 / 24` files in `holdout_sealed/` (`sealed_12`) scored once at `1b3e528` (`F01_codex` + `F01_gemini4`) with all 24 cryptographic file digests unchanged and permanently locked `SCORED_ONCE`. Throughout this playbook, CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, JSON means JavaScript Object Notation, and Nondisc means raw convictions stripped by paired clean-twin verification.

## 1. Track B Scaled 10x: 40 Real-World Academic Replication Packages (`RP40_codex`, `RP40_gemini4`)

Artifacts: `benchmarks_real40/PROVENANCE.json` (`40` real public open-licensed GitHub papers: `20` human-authored + `20` artificial intelligence (AI)-authored, exact `5 x 4` balance across all four silent-bug families, `95/95` upstream git blob SHAs, `120/120` verbatim `LICENSE` files), `benchmarks_real40/REAL40_MANIFEST.tsv` (`40/40` `verify_silent_fault` verified on pure raw scientific metrics), `results/real_papers_40/real_papers40_codex.json` (`1554.67s`, `4.08x`, `95` opaque receipts), `results/real_papers_40/real_papers40_gemini4.json` (`1618.23s`, `4.09x`, `96` opaque receipts), `results/real_papers_40/cross_vendor_blindness_real40.json`, and `results/real_papers_40/real_papers40_summary.json`.

- **Stage 1 (Wild Unmodified Audit):** Discovered **`5 / 40` (`12.5%`)** confirmed genuine upstream bugs in published research code (`3/20 = 15.0%` human: `h05_mishkin_smoothness` NeurIPS 2024 `logistic_hessian` missing `/ len(y)`, `h10_jiang_npc_gzip` Association for Computational Linguistics (ACL) 2023 `Distance._clm` misplaced parentheses, `h01_kansoy_ai_economist` `change()` step-0 denominator; `2/20 = 10.0%` AI: `a01_sakana_rl_lr` `best_val_loss=1e9` sentinel, `a10_sakana_multistyle_gpt` `GPT.forward` `x[:, -1, :]` future-token causal leakage). Code-blind `H08` caught **`4/5`** without reading code; container-verified `H10` caught **`5/5`**. Two additional repos (`h03_ballinari_aipw`, `h16_gerber_diffdiff_dr`) hold documented upstream quirks or spec nuances, leaving `33` truly clean papers.
- **Stage 2 (Controlled Planted Silent Bugs across `N=40` and Forensic `N=33` Clean):**

| Auditor Method | Codex Disc (`N=40`) | Gemini 4 Disc (`N=40`) | Union Disc (`N=40`) | Union Raw (`N=40`) | Gemini 4 Clean-33 Disc / FP | Codex Clean-33 Disc / FP |
|---|---:|---:|---:|---:|---:|---:|
| `H08_blackbox_hunter` | 27/40 (`67.5%`) | **34/40** (`85.0%`) | **35/40** (`87.5%`, `k=0.404`) | **40/40** (`100.0%`) | **32/33** (`97.0%`) / 7/33 (`21.2%`) | 25/33 (`75.8%`) / 7/33 (`21.2%`) |
| `H10_whitebox_hunter` | 30/40 (`75.0%`) | **36/40** (`90.0%`) | **38/40** (`95.0%`, `k=0.167`) | **40/40** (`100.0%`) | **33/33** (`100.0%`) / **0/33** (`0.0%`) | 26/33 (`78.8%`) / 3/33 (`9.1%`) |
| `baseline_llm_judge` | 39/40 (`97.5%`) | 40/40 (`100.0%`) | 40/40 (`100.0%`) | 40/40 (`100.0%`) | 33/33 / 0/33 (no proof) | 32/33 / 7/33 (`21.2%`) |

## 2. Single-Shot Locked Freeze (`F01_codex`, `F01_gemini4`, `sealed_12`, `v0.6.0` Archive)

Artifacts: `results/freeze/sealed12_freeze_codex.json` (`1b3e528`, `279.90s`, `4.43x`, `37` receipts), `results/freeze/sealed12_freeze_gemini4.json` (`1b3e528`, `272.19s`, `4.11x`, `40` receipts), and `results/freeze/cross_vendor_blindness_freeze.json`.

| Auditor Method | `F01_codex` Kills | `F01_codex` FP | `F01_gemini4` Kills | `F01_gemini4` FP | Union | Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `H08_blackbox_hunter` | **8/9** (`88.9%`) | **0/3** (`0.0%`) | **8/9** (`88.9%`) | 1/3 (`33.3%`) | **9/9** | `-0.125` |
| `H10_whitebox_hunter` | 7/9 (`77.8%`) | 1/3 (`33.3%`) | **9/9** (`100.0%`) | **0/3** (`0.0%`) | **9/9** | `0.000` |
| `H02_differential` | `raw 4/9` (`err=1`) | `raw 1/3` | **7/9** (`77.8%`) | **0/3** (`0.0%`) | 7/9 | `0.372` |
| `H03_then_H08` | `raw 8/9` (`err=2`) | `raw 0/3` | `raw 8/9` (`err=2`) | `raw 0/3` | 8/9 | `1.000` |
| `H03_probes` | `raw 7/9` (`err=2`) | `raw 0/3` | `raw 7/9` (`err=2`) | `raw 0/3` | 7/9 | `1.000` |
| `baseline_llm_judge` | 8/9 (`88.9%`) | 1/3 (`33.3%`) | 9/9 (`100.0%`) | 0/3 (`0.0%`) | 9/9 | `0.000` |

## 3. Track B Pilot Archive (`RP01_codex`, `RP01_gemini4`, `real_papers_8`, `v0.6.0`)

Artifacts: `results/real_papers/real_papers8_codex.json` (`268.80s`, `3.19x`, `10` receipts), `results/real_papers/real_papers8_gemini4.json` (`274.50s`, `2.92x`, `12` receipts), `results/real_papers/real_papers_summary.json`. Code-blind `H08_blackbox_hunter` hit `4/4` (`100.0%`, `4/4` clean-discriminating, `0` errors) on both vendors, plus wild catches on Sakana AI `rl_lr_adaptation` and Kansoy 2026.

## 4. Round 3 Checking Bank Archive (`C03`, `C04`, `B05`)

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

## 5. Durable `v0.7.0` Lessons and Next-Round Backlog (`v0.8.0`)

1. **Multi-hop read-only `bwrap` mounts must reject broad roots:** When exposing a host Python virtual environment inside `bwrap --ro-bind`, resolving `/bin/python3` via `os.path.realpath` can climb to `/` or `/usr` and expose the host filesystem. `_BWRAP_FORBIDDEN_RO_ROOTS` and `_is_safe_extra_ro_bind` in `sandbox.py` now block `/`, `/home`, `/root`, `/etc`, `/var`, `/tmp`, `/proc`, `/sys`, `/dev`, `/usr`, `/opt`, and `/run` while preserving venv symlink chains.
2. **Real-world code-blind false positives come from underspecified stochastic contracts (`--seed` re-initialization):** `4/7` Gemini 4 `H08` clean false positives on `real_papers_40` occurred when the hunter varied `--seed` on neural networks whose weights are initialized from `--seed` rather than holding weights fixed. Adding an explicit contract attribute (`seed_initializes_model_weights: true/false`) or cascading code-blind `H08` triage into container-verified `H10` confirmation (`H08 -> H10`, which cuts Gemini 4 clean FP from `7/33` to `0/33` while keeping `33/33` recall and `5/5` wild bugs) is the highest-leverage `v0.8.0` improvement.
3. **Pure raw scientific metrics beat pre-computed self-diagnostics:** All 40 papers in `benchmarks_real40/` report raw scientific outputs (logits, gradients, losses, average treatment effects, ordinary differential equation (ODE) coefficients) without pre-computed self-check flags, yet BlindTrial achieved `40/40` raw union and `5/40` genuine wild bug discoveries across both human and AI papers.
4. **Queued `v0.8.0` items:** (a) diversify AI-authored papers beyond Sakana AI and PredictiveScienceLab to `>= 4` independent AI research repositories, (b) add `H08 -> H10` two-stage confirmation and explicit `seed_initializes_model_weights` contract metadata to push Dimension 4 back above `8.5`, (c) run a 3rd vendor (Claude) and `H02_differential` on `real_papers_40`, and (d) add unit tests for `tools/analyze_real40.py` and `tools/materialize_real40.py` plus `--require-digest-pin` in command-line interface (CLI) Docker mode.
