<!-- mechanism-card:not-a-mechanism-proposal: factual project status report synced to verified artifacts -->
# blindtrial Status

**Updated:** 2026-12-14
**Stage:** v0.3.0 Round 1 complete (local, unpushed; Checking Look `C01`, `1/8` checking looks spent; `holdout_sealed/` `24/24` files strictly `SEALED`)

## Audited Capability Scorecard Progression (Six-Seat Offline Panel)

- **Phase 0 Baseline (`75707f0`, `v0.2.0`):** Unweighted 12-dimension composite **`4.69 / 10.0`** (`7` Critical, `5` Developing, `0` Frontier, `0` Best-in-Class). Full audit: `docs/progress/2026-12-14-round0-adversarial-panel.md`.
- **Round 1 Audited (`ff6c58d`, `v0.3.0`):** Unweighted 12-dimension composite **`7.45 / 10.0`** (**`+2.76`**, **`0` Critical**, **`3` Developing**, **`9` Frontier**, **`0` Best-in-Class**). Full audit: `docs/progress/2026-12-14-round1-adversarial-panel.md`.
- **Interactive Deliverables:**
  - Adversarial Scorecard HTML: `docs/scorecard/blindtrial-adversarial-scorecard.html`
  - Expansion Catalogue HTML: `docs/scorecard/blindtrial-expansion-catalogue.html`
  - Living Playbook: `docs/blindtrial-rounds-playbook.md`
  - Self-Tested Deliverable Verifier: `tools/verify_blindtrial_deliverables.py` (`32/32` planted mutations refused, `0` live findings).

## Engineering and Test Verification (`v0.3.0`)

- **Core package (`src/blindtrial/`):** zero runtime dependencies on Python 3.12+; hardened read-only Linux bubblewrap (`bwrap --ro-bind --unshare-net --dev /dev --unshare-pid --unshare-ipc --unshare-uts --new-session`) and Docker isolation; post-run host directory hash verification; opt-in anti-bluff target execution receipts (`require_target_execution`); bounded metric keys (`<= 32` keys, `<= 64` chars); clustered Student-t variance-calibrated null permutation (`calibrated_null_guard`, `K >= 20`); paired clean-twin witness discriminability auditing (`verify_witness_discriminates`); code-blind cross-paradigm differential oracle (`H02_differential`); adaptive `H03_then_H08` stack; bounded parallel worker pool (`max_workers`); additive `startup`/`llm`/`container` timing telemetry; and 18-pipeline Checking Bank (`checking_18`) + 12-pipeline Sealed Holdout (`holdout_sealed/`).
- **Automated Quality Checks:** `61/61` host `pytest` passed (`0` skipped, including live `bwrap --ro-bind --unshare-net` and `24/24` SHA-256 sealed custody checks), `12/12` (100%) 1-to-1 module test coverage plus Hypothesis property tests, `ruff check src tests tools` `0` errors, `mypy --strict src tests` `0` issues across `30` files.

## Round 1 Checking Look 1 (`C01`, Blind, `checking_18`: 6 Clean + 12 Silent Faults)

Artifact: `results/round_1/checking18_round1_codex.json` (`sha256:d37986b8817a41bb`, commit `ff6c58d`, `git_dirty: false`, `actual_backend: bwrap`, `bubblewrap 0.13.1`, `provider: cli:codex`, `max_workers: 4`, `total_wall_seconds: 349.72s`, `sum_verdict_wall_seconds: 1,189.16s` = **`3.40x`** parallel speedup, `0` errors across all 6 auditing methods, `underpowered_warning: false`). Here CI means exact 95% Clopper-Pearson confidence interval, FP means clean false positives, FPR means false-positive rate, JSON means JavaScript Object Notation, and Nondisc means raw convictions stripped by paired clean-twin verification.

| Auditor Method | Clean-Discriminating Kills | 95% Kill CI | Clean FP | 95% FP CI | Nondisc | Wall (s) | Input / Output Tokens | Per-Family Kills (`leak / eval / cons / form`) |
|---|---:|---|---:|---|---:|---:|---:|---|
| `H03_then_H08` | **12/12** (`100.0%`) | `[0.735, 1.000]` | 1/6 (`16.7%`) | `[0.004, 0.641]` | 0 | 81.84 | 201,115 / 8,451 | `3/3`, `3/3`, `3/3`, `3/3` |
| `H03_probes` | 9/12 (`75.0%`) | `[0.428, 0.945]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 13.35 | 0 / 0 | `3/3`, `3/3`, `3/3`, `0/3` |
| `H10_whitebox_hunter` | 7/12 (`58.3%`) | `[0.277, 0.848]` | 1/6 (`16.7%`) | `[0.004, 0.641]` | 4 | 61.92 | 299,444 / 6,654 | `1/3`, `0/3`, `3/3`, `3/3` |
| `H08_blackbox_hunter` | 6/12 (`50.0%`) | `[0.211, 0.789]` | 1/6 (`16.7%`) | `[0.004, 0.641]` | 2 | 115.85 | 387,350 / 15,111 | `1/3`, `0/3`, `3/3`, `2/3` |
| `H02_differential` | 2/12 (`16.7%`) | `[0.021, 0.484]` | **0/6** (`0.0%`) | `[0.000, 0.459]` | 0 | 44.76 | 295,533 / 4,076 | `0/3`, `0/3`, `1/3`, `1/3` |
| `baseline_llm_judge` | 12/12 (`100.0%`) | `[0.735, 1.000]` | 2/6 (`33.3%`) | `[0.043, 0.777]` | 0 | 30.57 | 253,572 / 1,195 | `3/3`, `3/3`, `3/3`, `3/3` |

**Honest Round 1 Findings on `checking_18` (`C01`):**
1. Code-blind `H03_then_H08` caught **12/12** (`100%`, CI `[0.735, 1.000]`) across all four bug families, including **3/3** `formula_or_lag` bugs with zero source code read, `0` non-discriminating convictions, and **`-48.1%`** fewer input tokens than standalone `H08_blackbox_hunter` (`201,115` vs `387,350`).
2. The sole clean false positive (`1/6 = 16.7%`) shared across `H08`, `H03_then_H08`, and `H10` occurred on `chk_abm_clean_credit`, whose contract requested seed stability without declaring a numeric Monte Carlo tolerance (`±1%` loan noise gave `delta = 1.1575`).
3. Paired clean-twin auditing (`verify_witness_discriminates`) proved essential: it stripped `4` flawed white-box witnesses from `H10` (dropping raw `11/12` to `7/12`) and `2` from `H08` (dropping `8/12` to `6/12`), while standalone `H08` also surrendered prematurely on Turn 2 after single passing witnesses (`4` misses).
4. Static `baseline_llm_judge` had double the hunter false-positive rate (`2/6 = 33.3%`): one hallucination on balanced `chk_econ_clean_did` and one genuine latent `(idx + 1) % 16 == 0` wraparound catch on `chk_abm_clean_credit` (unreachable on the 12-step dataset).

## Round 1 Building Regression (`B03`, Sighted, `building_6`: 3 Clean + 3 Silent Faults)

Artifact: `results/round_1/building6_round1_codex.json` (`sha256:b4dbe060629d18e0`, commit `de476c0`, `git_dirty: false`, `actual_backend: bwrap`, `max_workers: 4`, `total_wall_seconds: 189.63s`, `sum_verdict_wall_seconds: 498.59s` = `2.63x` speedup, `0` errors, `0` non-discriminating, `underpowered_warning: true`).

| Auditor Method | Clean-Discriminating Kills | Clean FP | Wall (s) | Input / Output Tokens |
|---|---:|---:|---:|---:|
| `H03_probes` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 11.15 | 0 / 0 |
| `H02_differential` | 0/3 (`0.0%`) | 0/3 (`0.0%`) | 20.79 | 112,518 / 1,899 |
| `H08_blackbox_hunter` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 67.43 | 157,739 / 6,985 |
| `H03_then_H08` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 32.34 | 85,987 / 1,922 |
| `H10_whitebox_hunter` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 43.56 | 134,050 / 3,206 |
| `baseline_llm_judge` | 3/3 (`100.0%`) | 0/3 (`0.0%`) | 13.51 | 84,106 / 369 |

## Phase 0 Historical Archive (`building_6`, `v0.2.0`, Exact JSON Arm Sums)

- **Pilot 1 (`B01`, `results/pilot1_raw_codex.json`, `sha256:a191a391fb7d7c0c`, arm-wall sum `157.90s`, `0` errors):** `H03_probes` `3/3` kill `0/3` FP (`7.68s`, `0` tokens); `H08_blackbox_hunter` `0/3` kill `0/3` FP (`43.83s`, `96,896/945` tokens); `H10_whitebox_hunter` `1/3` kill `1/3` FP (`77.32s`, `115,459/2,172` tokens); `baseline_llm_judge` `3/3` kill `2/3` FP (`29.06s`, `83,049/338` tokens).
- **Pilot 2 (`B02`, `results/pilot2_active_codex.json`, `sha256:fcc913f5f4a896c1`, arm-wall sum `335.03s`, `0` errors):** `H03_probes` `3/3` kill `0/3` FP (`6.02s`, `0` tokens); `H08_blackbox_hunter` `3/3` raw (`2/3` clean-discriminating) `1/3` FP (`225.11s`, `198,552/8,897` tokens); `H10_whitebox_hunter` `2/3` kill `0/3` FP (`69.43s`, `101,715/1,628` tokens); `baseline_llm_judge` `3/3` kill `1/3` FP (`34.46s`, `83,023/334` tokens).

## Next Milestones (Round 2 Priorities)

1. Declare explicit stochastic seed-spread tolerances in contracts (`chk_abm_clean_credit`), fix the `(idx + 1) % N == 0` wraparound in clean multi-agent scripts, and pass cleared `H03` probes into `H08` inside `H03_then_H08` so clean FPR drops to `0/6` (`0.0%`).
2. Fix `_sanitize_blackbox_detail` stderr tail clipping (`hunters.py:148`), enforce multi-class standalone `H08` exploration (`6/12 -> >= 10/12`), add `v0.4` white-box oracle rules eliminating `H10`'s 4 non-discriminating witnesses (`7/12 -> >= 10/12`), and add algebraic-identity guidance to `H02_differential`.
3. Add an opt-in opaque Unix-socket container broker (`opaque_target=True`), run a second vendor (`AnthropicClient` or `GeminiClient`) to measure cross-vendor shared-model blindness and cut Codex's ~14.3k-token/turn overhead, and move `holdout_sealed/` to an owner-controlled read-protected path ahead of final Freeze.
