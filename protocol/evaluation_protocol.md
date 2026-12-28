<!-- mechanism-card:not-a-mechanism-proposal: evaluation protocol and custody specification, proposes no model mechanism -->
# BlindTrial Recursive Model Improvement (RMI) Evaluation Protocol

**Created:** 2026-12-14
**Status:** Active for Round 0 through Freeze

## 1. Anti-Overfitting Split Architecture

To prevent prompt overfitting, cutoff tuning, or benchmark leakage across recursive engineering rounds, every pipeline in `blindtrial` belongs to exactly one of three disjoint data banks:

1. **Building Bank (`building_6`, 6 pipelines: 3 clean + 3 silently buggy):**
   - Contains the starter cross-domain twins (`ml_ridge_clean`/`ml_presplit_leak`, `econ_did_clean`/`econ_placebo_leak`, `abm_ledger_clean`/`abm_onesided_posting`).
   - Used freely for inner-loop debugging, prompt refinement, zero-nesting switch tests, and variance-calibration design.
   - Scores on `building_6` are **never** reported as generalization claims; they measure inner-loop regression control only.

2. **Checking Bank (`checking_18`, 18 pipelines: 6 clean + 12 silently buggy):**
   - Covers all three scientific domains (`machine_learning`, `econometrics`, `agent_based_model`) across all four silent-fault families (`data_leakage`, `evaluation_shortcut`, `formula_or_lag`, `conservation_or_scale`), with `2` clean pipelines and `4` non-equivalent exit-0 silent-fault pipelines per domain (`1` per fault family per domain).
   - Every checking look is logged in `protocol/look_ledger.tsv` with pre-registered directional predictions committed before running compute.
   - Rationed to at most `2` looks per round and `8` checking looks total before freeze.
   - Exact 95 percent Clopper-Pearson confidence interval at `12/12` kills narrows to `[0.735, 1.000]` (versus `[0.292, 1.000]` on `building_6`), giving real statistical separation while keeping runtime practical under strict network-isolated containers.

3. **Sealed Holdout Bank (`sealed_12`, 12 pipelines: 3 clean + 9 silently buggy):**
   - Freshly authored post-cutoff tasks stored outside `src/` under `holdout_sealed/` (1 clean + 3 silently buggy per domain, bringing the combined 36-pipeline suite to exactly 12 clean + 24 silently buggy) and fingerprinted with Secure Hash Algorithm 256 in `protocol/sealed_holdout_manifest.tsv`.
   - Remains strictly unopened and unscored across all recursive engineering rounds until the owner signs the Freeze Rule below.
   - Scored exactly once at Freeze with zero post-unseal prompt or code edits.

## 2. Custody and Contamination Rules

- Zero pretraining-contaminated public errata repositories are imported into benchmark suites; every pipeline is authored freshly after the model cutoff date.
- Zero external sealed holdouts, private truth archives, or licensed micro-data outside this repository are ever read or referenced.
- Zero licensed micro-data ever enters any benchmark comma-separated values (CSV) table, log, board post, or deliverable.
- Every buggy pipeline must pass `verify_silent_fault` (exit code 0, finite metrics, watched metric shift >= `min_metric_shift`) and contain zero giveaway comments (`silent bug`, `buggy`) or leaked directory names in prompts.

## 3. Freeze Rule

The project freezes for one-shot evaluation on `sealed_12` only when:
1. All 12 dimensions on `docs/scorecard/blindtrial-adversarial-scorecard.html` are audited by the independent 6-seat offline panel with 0 Critical dimensions and >= 10 of 12 in Frontier (`>= 7.0`).
2. `tools/verify_blindtrial_deliverables.py --self-test` refuses 100 percent of injected mutations (`>= 20`) and live verification exits `0` with `0` findings.
3. The owner explicitly authorizes unsealing `sealed_12`.
