<!-- mechanism-card:not-a-mechanism-proposal: factual project status report synced to verified Round 3, Freeze, and real-paper artifacts -->
# blindtrial Status

**Updated:** 2026-12-14
**Stage:** v0.6.0 Single-Shot Sealed Holdout Freeze and Track B Real-World Replication Packages complete (auditor core `src/blindtrial/` frozen at tag `v0.6.0-freeze-code` commit `24aafa1` with zero post-unseal edits; `holdout_sealed/` `24/24` files hash-unchanged and permanently locked `SCORED_ONCE`; `4/8` checking looks spent)

## Audited Capability Scorecard Progression (Six-Seat Offline Panel)

- **Round 0 Baseline (`75707f0`, `v0.2.0`):** Unweighted 12-dimension composite `4.69 / 10.0` (`7` Critical, `5` Developing, `0` Frontier, `0` Best-in-Class). Audit: `docs/progress/2026-12-14-round0-adversarial-panel.md`.
- **Round 1 (`505bca3`, `v0.3.0`):** Unweighted 12-dimension composite `7.45 / 10.0` (`+2.76`; `0` Critical, `3` Developing, `9` Frontier, `0` Best-in-Class). Audit: `docs/progress/2026-12-14-round1-adversarial-panel.md`.
- **Round 2 (`05d0507`, `v0.4.0`):** Unweighted 12-dimension composite `8.26 / 10.0` (`+0.81`; `0` Critical, `1` Developing, `11` Frontier or higher, `3` Best-in-Class). Audit: `docs/progress/2026-12-14-round2-adversarial-panel.md`.
- **Round 3 (`4958ce9`, `v0.5.0`):** Unweighted 12-dimension composite `8.73 / 10.0` (`+0.47`; `0` Critical, `0` Developing, `12/12` Frontier or higher, `5` Best-in-Class). Audit: `docs/progress/2026-12-14-round3-adversarial-panel.md`.
- **Freeze and Real Papers (`v0.6.0`, frozen code `24aafa1`, Freeze `1b3e528`, real papers `72e9454`):** Unweighted 12-dimension composite **`8.84 / 10.0`** (**`+0.11` vs Round 3, `+4.15` vs Round 0; `0` Critical, `1` Developing [Dimension 5 `6.4` honest out-of-sample `pure_noise` downgrade], `11` Frontier or higher, `8` Best-in-Class [Dimensions 1, 2, 7, 8, 9, 10, 11, 12]**). Audit: `docs/progress/2026-12-14-freeze-and-real-papers-panel.md`.
- **Auto-Generated Deliverables (Zero-Touch JavaScript Object Notation (JSON) Driven):**
  - Adversarial Scorecard HTML: `docs/scorecard/blindtrial-adversarial-scorecard.html`
  - Freeze and Real-Papers Publication Report HTML: `docs/reports/2026-12-14-blindtrial-freeze-and-real-papers-report.html`
  - Expansion Catalogue HTML: `docs/scorecard/blindtrial-expansion-catalogue.html`
  - Living Playbook: `docs/blindtrial-rounds-playbook.md`
  - Self-Tested Deliverable Verifier: `tools/verify_blindtrial_deliverables.py` (`44/44` planted fabrications refused, `0` live findings).

## Engineering and Test Verification (`v0.6.0-freeze-code`)

- **Core package (`src/blindtrial/`):** frozen at `v0.6.0-freeze-code` (`24aafa1`) prior to unsealing `holdout_sealed/` (`git diff v0.6.0-freeze-code..HEAD -- src/blindtrial/` is empty). Pre-freeze additions over `v0.5.0`: same-sign calibrated null-survival guard (`same_sign = (mean_s * base_val) > 0.0` in `probes.py` and `hunters.py`), upfront `_validate_max_turns` check in `differential.py`, and `vendor_{a,b}_error_count` surfacing in `runner.py`.
- **Automated Quality Checks:** `80/80` tests passed (`78` sandboxed plus `2` live host `bwrap` tests), `12/12` (100%) 1-to-1 module test coverage, all 3 Hypothesis property suites live, `ruff check src tests tools` `0` errors, `mypy --strict src tests` `0` issues across `30` files, and `.github/workflows/ci.yml` enforcing `44/44` self-test plus live Round 3, Freeze, and real-paper verification.

## Single-Shot Locked Sealed Holdout Freeze (`sealed_12`: 3 Clean + 9 Silent Faults)

Pre-registered protocol committed before unsealing: `docs/progress/2026-12-14-freeze-protocol.md` (`24aafa1`). Mechanical Freeze runner (`tools/run_sealed_freeze.py`, commit `1b3e528`, zero edits to `src/blindtrial/`). All 24 files in `holdout_sealed/` matched their original 256-bit cryptographic digests before and after execution and are permanently locked `SCORED_ONCE`. Here CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, and Nondisc means raw convictions stripped by paired clean-twin verification.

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

Honest out-of-sample finding (not patched on `sealed_12`): `build_contract_probes` invoked `build_pure_noise_witness` with default `use_abs=True` and 1 dataset execution under `NULL_SURVIVAL`, causing negative noise `R^2` on `sealed_ml_clean` and `sealed_ml_f3_formula` to trip the 2-dataset anti-bluff guard (`status=error`, `err=2`, `calibration=None`) for `H03_probes` and `H03_then_H08` on both vendors.

## Track B: Real-World Academic Replication Packages (2 Human-Authored + 2 AI-Authored)

Separate post-freeze benchmark (`benchmarks_real/PROVENANCE.json`, commit `72e9454`, frozen `v0.6.0-freeze-code` auditors, strict opaque `bwrap 0.13.1`). Artifacts: `results/real_papers/real_papers8_codex.json` (`268.80s`, `3.19x` speedup, `10` opaque receipts), `results/real_papers/real_papers8_gemini4.json` (`274.50s`, `2.92x` speedup, `12` opaque receipts), and `results/real_papers/real_papers_summary.json`.

- **Stage 1 (Wild Unmodified Audit):**
  - **AI-authored Sakana AI (`SakanaAI/AI-Scientist` `rl_lr_adaptation`, Lu et al. 2024):** Code-blind Gemini 4 `H08` (without reading a single line of source code) AND Codex + Gemini 4 `H10` proved via double-replayed container witnesses that unmodified `experiment.py` line 415 (`best_val_loss = 1e9`) injects a `+1e8` Q-value explosion (`max_q = 99,999,999.9` even when validation loss worsens monotonically).
  - **Human-authored Oxford working paper (`kansoy/ai-economist` `01_main_results.py`, Massachusetts Institute of Technology (MIT) license):** Codex `H10` proved via double-replayed container witness (`duplicate_verdict_denominator`) that `change()` divides by `totals[0]` instead of computing `rate(72) - rate(0)` when abstention or verdict counts differ across steps (latent edge-case fragility; published `run1_verdicts.jsonl` has balanced counts and zero `"?"` abstentions).
  - **Human-authored ABM (`replication-kit/policy-decoupling-abm` `src/abm.py`, MIT) and AI-authored SINDy (`PredictiveScienceLab/paper-replication-paper` `sindy_jax/core.py`, Apache-2.0):** Passed cleanly across execution-verified arms on both vendors, while Codex `baseline_llm_judge` issued a false positive on clean `policy-decoupling-abm`.
- **Stage 2 (Controlled Planted Silent-Bug Injection on Real Paper Code, `4/4` `verify_silent_fault` verified):**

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

Primary artifact: `results/round_3/checking18_round3_codex.json` (`sha256:a7a2b0ce61446605`, commit `4958ce9`, `git_dirty: false`, `actual_backend: bwrap`, `bubblewrap 0.13.1`, `opaque_target: true`, `opaque_broker_receipts_verified: 45`, `total_wall_seconds: 366.22s`, `5.08x` speedup, `0` errors). Cross-vendor artifact: `results/round_3/cross_vendor/checking18_round3_gemini4.json` (`sha256:c46b69145e30c65e`, `348.72s`, `4.79x` speedup, `57` receipts) and `results/round_3/cross_vendor/cross_vendor_blindness_c03_c04.json` (`sha256:da59eefeaff4edcf`).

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
