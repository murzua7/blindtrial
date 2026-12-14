# BlindTrial Pre-Registered Single-Shot Freeze Protocol (`v0.6.0-freeze-code`)

Date: 2026-12-14
Repository: `murzua7/blindtrial`
Parent commit: `ff74ffe` (`v0.5.0-round3`, audited 6-seat composite `8.73 / 10.0`, `12/12` Frontier+, `5` Best-in-Class)
Sealed holdout status at time of writing: `24/24 SEALED` in `protocol/sealed_holdout_manifest.tsv` (zero files inside `holdout_sealed/` have been read, opened, or listed prior to committing this document and tagging `v0.6.0-freeze-code`).

## 1. Pre-Freeze Targeted Fix (`v0.6.0-freeze-code`)

Before unsealing `holdout_sealed/` for its single-shot Freeze evaluation, exactly one empirical defect identified by Seat 2 during the Round 3 audit (plus two tiny hygiene fixes from Seat 5) is applied to `src/blindtrial/`:

- `src/blindtrial/probes.py` and `src/blindtrial/auditors/hunters.py`: require same-sign survival (`same_sign = (mean_s * base_val) > 0.0`) inside the calibrated permutation-null guard alongside `t_stat >= 4.0` and `survival_ratio >= 0.25`.
- `src/blindtrial/auditors/differential.py`: validate `max_turns` upfront via `_validate_max_turns(max_turns)` before spawning the baseline sandbox card.
- `src/blindtrial/auditors/runner.py`: surface `vendor_a_error_count` and `vendor_b_error_count` inside `compute_cross_vendor_blindness`.

### Economic Mechanism Card: Same-Sign Calibrated Null-Survival Guard

- **Real-world force:** On an honest out-of-sample regression model whose genuine signal produces a positive coefficient of determination (`R^2 > 0`), shuffling the held-out labels destroys the true relationship and drives out-of-sample `R^2` sharply negative (typically near `-1.0`) because predictions fitted to real features now systematically disagree with scrambled labels. Treating a strongly negative permuted `R^2` as "large magnitude" mistakes complete signal collapse for signal survival.
- **Exact formula:** Let `base_val` be the pipeline's primary metric on unperturbed data, and let `signed_scores = [m_1, ..., m_K]` be the metric values across `K` deterministic label permutations (`K >= 20`). Define the signed permutation mean `mean_s = (1/K) * sum(m_k)`, standard error `se_s = max(std(m_k) / sqrt(K), 1e-12)`, two-sided statistic `t_stat = abs(mean_s) / se_s`, relative magnitude `survival_ratio = abs(mean_s) / max(abs(base_val), 1e-12)`, and directional agreement `same_sign = (mean_s * base_val) > 0.0`. The guard convicts if and only if `same_sign` AND `t_stat >= t_thr` (default `4.0`) AND `survival_ratio >= min_ratio` (default `0.25`).
- **Hidden trade-off:** A hypothetical pathological shortcut that reports a genuinely large metric of the *opposite* sign under label shuffling (for example, `base_val = +0.5` turning into `mean_s = -0.8` via an adversarial sign-flipping cheat) would not trigger the permutation-null check (an input-perturbation test script) alone and would instead rely on deterministic constant-target or noise-feature checks.
- **Switch-off effect:** Removing `same_sign` restores the Round 3 unsigned magnitude check (`abs(mean_s)`), which caused clean held-out ordinary least squares (OLS) regression pipelines with `base_val = +0.74` and permuted `mean_s = -0.74` (`t_stat = 29.2`) to trigger false convictions in both OpenAI Codex (`C03`) and Google Gemini 4 (`C04`) `H08_blackbox_hunter` runs.
- **Falsifier:** Any clean regression or forecasting pipeline whose baseline `R^2 > 0` collapses to `mean_s < 0` under label shuffling MUST pass with `same_sign = 0.0`, while any leaky or shortcut pipeline whose permuted score retains positive correlation (`mean_s > 0`, `t_stat >= 4.0`, `survival_ratio >= 0.25`) MUST still be convicted (`same_sign = 1.0`). Locked mechanically by `tests/test_probes.py::test_calibrated_null_guard_requires_same_sign_no_fp_on_negative_r2`.

## 2. Custody & Zero-Contamination Rules for the Single-Shot Freeze

1. `v0.6.0-freeze-code` is committed and tagged locally BEFORE reading `tools/generate_sealed_holdout.py` or any path inside `holdout_sealed/`.
2. A purely mechanical runner (`tools/run_sealed_freeze.py`) will be added after `v0.6.0-freeze-code` to load the 12 pipelines in `holdout_sealed/` (`sealed_12`: 3 clean + 9 silent faults across machine learning (ML), econometrics, and agent-based modeling (ABM)) and run the exact existing `run_benchmark_suite` harness with zero modifications to `src/blindtrial/` and zero edits to `holdout_sealed/`.
3. Every Freeze run (`F01_codex` and `F01_gemini4`) executes under strict opaque `bwrap` isolation (`IsolationMode.BWRAP`, `strict_isolation=True`, `opaque_target=True`, `parallel_double_replay=True`, `workers=6`, `prompt_version="v0.5"`, `--h08-min-probes 2`, `--h08-min-classes 2`, `--h10-min-probes 1`) with `git_dirty=false` (writing outputs to `/tmp/` while running in parallel, then archiving into `results/freeze/`).
4. Once `F01_codex` and `F01_gemini4` finish, `holdout_sealed/` transitions from `SEALED` to `SCORED_ONCE` with all 24 file digests unchanged. No post-unseal tuning or edits to `src/blindtrial/` are permitted to improve `sealed_12` scores.

## 3. Pre-Registered Blind Predictions on `sealed_12` (Written Before Opening `holdout_sealed/`)

Basis: Round 3 `checking_18` results (`C03` OpenAI Codex, `C04` Google Gemini 4 Low) plus the same-sign null guard above.

- **`H03_probes` (fixed deterministic probes, zero tokens):** Recall `>= 6/9` (`66.7%`), false positives `0/3` (`0%`). Expected to miss formula/lag or domain-specific structural bugs that fixed templates cannot express.
- **`H08_blackbox_hunter` (opaque code-blind adaptive hunter):** Recall `>= 7/9` (`77.8%`), false positives `0/3` (`<= 1/3` worst-case; same-sign guard predicted to eliminate the Round 3 negative-`R^2` false alarm on both vendors).
- **`H03_then_H08` (flagged BlindTrial staged stack):** Recall `>= 8/9` (`88.9%`), false positives `0/3` (`0%`), `0` non-discriminating convictions, and `>= 35%` input-token savings relative to standalone `H08`.
- **`H10_whitebox_hunter` (source-reading adaptive hunter):** Recall `>= 7/9` (`77.8%`), false positives `0/3` (`<= 1/3`). Across vendors (`F01_codex` vs `F01_gemini4`), we predict cross-vendor union recall `>= max(codex, gemini4)` with imperfect cross-vendor agreement (`kappa < 0.70`), testing whether shared-model blindness generalizes out-of-sample.
- **`H02_differential` (code-blind differential oracle):** Recall `>= 2/9`, false positives `0/3` (`0%`).
- **`baseline_llm_judge` (static source-reading judge):** High fault recall (`>= 7/9`) accompanied by at least `1/3` false positive on at least one vendor, reproducing the source-reading specificity penalty observed on `C01`/`C02`/`C03`.

## 4. Separate Post-Freeze Track B: Real-World Human-Authored & AI-Authored Replication Packages

Strictly AFTER `F01_codex` and `F01_gemini4` complete and `results/freeze/` is archived, a completely separate benchmark (`benchmarks_real/` + `tools/run_real_papers.py`, leaving `src/blindtrial/` frozen at `v0.6.0-freeze-code`) will audit open-licensed public Python replication packages from both human-authored and AI-authored research papers:

- **Stage 1 (Wild Unmodified Audit):** Run the frozen `v0.6.0` BlindTrial arms on unmodified replication packages to test whether code-blind execution probing surfaces real scientific flaws or benign specification ambiguities in published code.
- **Stage 2 (Controlled Planted Silent-Bug Injection):** Create verified exit-0 silent-fault twins of both human-authored and AI-authored replication packages and measure clean-discriminating detection recall vs false-positive rate on realistic multi-file paper code.
