<!-- mechanism-card:not-a-mechanism-proposal: factual six-seat offline panel audit of the v0.6.0 Freeze and real-paper replication benchmark -->
# BlindTrial Six-Seat Offline Panel Audit: Single-Shot Freeze (`v0.6.0`) and Real-World Replication Packages

Date: 2026-12-14
Frozen auditor code tag: `v0.6.0-freeze-code` (`24aafa1`, `git diff v0.6.0-freeze-code..HEAD -- src/blindtrial/` is empty: zero post-unseal edits to `src/blindtrial/`)
Single-shot Freeze commit: `1b3e528` (`F01_codex`, `F01_gemini4`, `git_dirty=false`, `24/24` files in `protocol/sealed_holdout_manifest.tsv` unchanged and locked `SCORED_ONCE`)
Real-world replication benchmark commit: `72e9454` (`RP01_codex`, `RP01_gemini4`, `git_dirty=false`, archived at `1f32615`)

## Composite Summary

- **Unweighted 12-Dimension Composite:** **`8.84 / 10.0`** (`+0.11` vs Round 3 `8.73`, `+4.15` vs Round 0 `4.69`).
- **Band Counts:** `0` Critical (`< 5.0`), `1` Developing (`5.0` to `6.9`: Dimension 5 `6.4`), `11` Frontier or higher (`>= 7.0`), **`8` Best-in-Class (`>= 9.0`: Dimensions 1, 2, 7, 8, 9, 10, 11, 12)**.
- **Honest Out-of-Sample Finding (Why Dimension 5 Dropped from `8.1` to `6.4`):** On the single-shot unseen sealed holdout (`sealed_12`), `build_contract_probes` called `build_pure_noise_witness` with default `use_abs=True` and only 1 dataset execution under `NULL_SURVIVAL`. On `sealed_ml_clean` and `sealed_ml_f3_formula`, negative pure-noise coefficient of determination (`R^2`) triggered exit code `42`, tripped the two-dataset anti-bluff guard (`status=error`), and nulled calibration (`error_count=2`) for both `H03_probes` (raw `7/9`, `0/3` clean false positives) and `H03_then_H08` (raw `8/9`, `0/3` clean false positives) on both vendors. Preserving the single-shot freeze without patching `src/blindtrial/` upheld scientific custody (raising Dimension 10 to `9.3`), while Seat 3 honestly scored Dimension 5 at `6.4` (Developing).

## Six-Seat Audited Scores

| Dim | Owner | Round 3 | Freeze (`v0.6.0`) | Delta | Band | Key Verified Evidence |
|---:|---|---:|---:|---:|---|---|
| 1 | Seat 1 | 9.1 | **9.1** | +0.0 | Best-in-Class | `99/99` host-RAM opaque `bwrap 0.13.1` receipts (`F01`: `37` Codex, `40` Gemini 4; `RP01`: `10` Codex, `12` Gemini 4), `0` source leaks, `0` CLI tool breaches. |
| 2 | Seat 1 | 9.2 | **9.1** | -0.1 | Best-in-Class | Freeze `4.43x` (`279.90s`) Codex / `4.11x` (`272.19s`) Gemini 4; real papers `3.19x` (`268.80s`) / `2.92x` (`274.50s`); docked `-0.1` because `H03` `err=2` short-circuit inflated `-74.8%`/`-73.8%` token savings. |
| 3 | Seat 2 | 8.5 | **8.9** | +0.4 | Frontier | Standalone code-blind `H08` hit `8/9` (`88.9%`, 95% confidence interval `[0.518, 0.997]`, `0` errors) on both vendors (`9/9` cross-vendor union, `2/2` formula bugs) and `4/4` (`100%`) planted real-paper bugs on both vendors plus wild Sakana AI catch. |
| 4 | Seat 2 | 7.8 | **8.2** | +0.4 | Frontier | Same-sign null guard (`same_sign = (mean_s * base_val) > 0.0`) cleared `0` negative-`R^2` false alarms on `sealed_ml_clean` on both labs; `F01_codex` `H08` `0/3` clean false positives; `RP01` `H08` `0/3` clean-wild false positives on both labs (vs static judge `2/3` Codex, `1/3` Gemini 4). Held below `9.0` by `F01_gemini4` `H08` `1/3` false positive (`sealed_abm_clean` undocumented `velocity=0.0` clamp). |
| 5 | Seat 3 | 8.1 | **6.4** | -1.7 | Developing | `build_contract_probes` called `build_pure_noise_witness` with `use_abs=True` + 1-dataset execution, causing `err=2` (`calibration=null`) on `sealed_ml` across `H03` (raw `7/9`) and `H03_then_H08` (raw `8/9`). |
| 6 | Seat 3 | 8.3 | **8.1** | -0.2 | Frontier | `F01_gemini4` `H10` `9/9` (`100%`, `0/3` false positives) and `H02` `7/9` (`77.8%`, `0/3` false positives, `2/2` formula); `RP01` `H10` proved wild bugs in Sakana AI and Kansoy, and Gemini 4 `H02` caught `3/3` runnable real-paper bugs. Trimmed `-0.2` for `F01_codex` `H10` (`7/9`, `1/3` false positive) and `H02` (`4/9`, `err=1`) plus `RP01_gemini4` Kansoy `err=2`. |
| 7 | Seat 4 | 8.4 | **9.1** | +0.7 | Best-in-Class | Full 36-pipeline post-cutoff benchmark (`24` faults + `12` clean) plus `real_papers_8` (`44` total) now scored. Out-of-building (`checking_18 + sealed_12`, `n=21`) Gemini 4 `H08` hits `20/21` (`95.2%`, confidence interval `[0.762, 0.999]`, width `23.7` percentage points). |
| 8 | Seat 4 | 8.4 | **9.1** | +0.7 | Best-in-Class | Curated 4 real open-licensed replication packages (`2` human Massachusetts Institute of Technology (MIT) license: `kansoy/ai-economist`, `policy-decoupling-abm`; `2` artificial intelligence (AI): Sakana AI Q-learning, Apache-2.0 SINDy; `4/4` verified silent faults), proving real-world bug discovery and `4/4` planted detection. |
| 9 | Seat 5 | 9.1 | **9.5** | +0.4 | Best-in-Class | Cross-vendor blindness replicated out-of-sample on `sealed_12` (`H08` Cohen's kappa `-0.125`, union `9/9`; `H10` kappa `0.0`, union `9/9`) and on `real_papers_8` (Gemini 4 `H08` caught Sakana AI's `1e9` bug code-blind; Codex `H10` proved Kansoy's denominator flaw). Flagged post-freeze fix: key `compute_cross_vendor_blindness` on `(pair_name, repo_name)`. |
| 10 | Seat 4 | 8.9 | **9.3** | +0.4 | Best-in-Class | Pre-registered Freeze protocol committed at `24aafa1` before unsealing, zero post-unseal edits to `src/blindtrial/`, `24/24` unchanged cryptographic digests locked `SCORED_ONCE`, checking looks unchanged at `4/8`. Caveat: holdout authored internally rather than by an external third-party keeper. |
| 11 | Seat 5 | 9.4 | **9.5** | +0.1 | Best-in-Class | Upfront `max_turns` check in `differential.py`, `vendor_error_count` surfacing in `runner.py`, signed-null negative-`R^2` test in `test_probes.py`, `80/80` tests passing (`78` sandboxed + `2` live host `bwrap`), `ruff` `0`, `mypy --strict` `0`. |
| 12 | Seat 6 | 9.6 | **9.8** | +0.2 | Best-in-Class | Expanded `tools/verify_blindtrial_deliverables.py` to `44/44` planted fabrications refused (`m41`..`m44` enforcing `SCORED_ONCE` single-shot Freeze custody, Freeze/real-paper JSON additivity, and HTML sync) with `0` live findings. |

## Audited Six-Rival Matrix (7 Matrix Dimensions: 1, 2, 3, 4, 5, 6, 8)

- `blindtrial_stack` (`H03_then_H08`): `[9.1, 9.1, 8.6, 8.0, 6.4, 7.8, 9.0]` -> unweighted mean **`8.29`**
- `h08_blackbox` (`H08` standalone): `[8.9, 7.5, 8.9, 7.8, 2.5, 8.1, 9.1]` -> unweighted mean **`7.54`** (`+0.68` vs Round 3 `6.86`)
- `h10_whitebox` (`H10`): `[7.7, 7.7, 7.1, 7.2, 2.0, 8.2, 8.5]` -> unweighted mean **`6.91`**
- `h03_probes` (`H03`): `[9.3, 9.3, 6.2, 7.6, 6.4, 2.8, 6.4]` -> unweighted mean **`6.86`**
- `static_llm_judge`: `[3.4, 7.9, 4.5, 3.5, 0.5, 4.5, 5.7]` -> unweighted mean **`4.29`**
- `unit_tests_only`: `[2.5, 8.0, 0.5, 5.5, 1.0, 0.5, 1.0]` -> unweighted mean **`2.71`**
