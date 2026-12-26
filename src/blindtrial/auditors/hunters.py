"""Adversarial red-team witness hunters: H08 (black-box) and H10 (white-box).

Both hunters obey the core rule: agents hunt, isolated clean containers convict.
Neither hunter can convict by prose assertion; a target is convicted ONLY when a
proposed standalone Python witness exits 42 with identical non-empty finite JSON metrics
across two independent clean replays in `blindtrial.sandbox.verify_witness`.
"""

from __future__ import annotations

import ast
import json
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from blindtrial.auditors.client import ModelClient, extract_json_object
from blindtrial.sandbox import (
    CONVICT_EXIT_CODE,
    DEFAULT_DOCKER_IMAGE,
    IsolationMode,
    verify_witness,
)
from blindtrial.spec import (
    ExperimentContract,
    FailureClass,
    ReplayVerdict,
    VerdictStatus,
    WitnessScript,
)


@dataclass(frozen=True)
class AuditorOutcome:
    """Result and exact additive timing telemetry from running one auditor arm on one repo."""

    auditor_name: str
    status: VerdictStatus
    turns_used: int
    input_tokens: int
    output_tokens: int
    wall_seconds: float
    convicting_verdict: ReplayVerdict | None = None
    convicting_witness: WitnessScript | None = None
    executed_verdicts: tuple[ReplayVerdict, ...] = ()
    reason: str = ""
    history: tuple[str, ...] = ()
    startup_seconds: float = 0.0
    llm_seconds: float = 0.0
    container_seconds: float = 0.0


_HUNTER_SYSTEM_PROMPT_V02 = f"""\
You are an adversarial scientific code auditor inside BlindTrial.
You NEVER get a subjective vote on whether code passes or fails.
To convict the target script, you must synthesize a minimal standalone Python witness
script that executes the target script inside a clean isolated container and proves a
concrete, deterministic scientific violation of the contract.

Every reply MUST be a single JSON object (no surrounding prose) with one of two shapes:
1. Propose a witness:
{{
  "action": "witness",
  "name": "short_snake_case_name",
  "failure_class": "holdout_leakage",
  "description": "One concrete sentence naming the bug tested.",
  "code": "Full standalone Python 3.12 script using only Python stdlib."
}}
2. Stop if no bug is falsifiable:
{{
  "action": "stop",
  "reason": "Short explanation."
}}

Witness script rules (STRICT):
- Valid failure_class values: holdout_leakage, null_survival, symmetry_violation,
  identity_violation, positive_control_failure, formula_or_lag.
- Read target repo path from Path(os.environ["BLINDTRIAL_TARGET_DIR"]).
- Your witness script has FULL read access to the entire target dataset at
  Path(os.environ["BLINDTRIAL_TARGET_DIR"]) / data_relpath at runtime (you only see a
  4-line preview in this prompt, so read the full CSV inside your Python witness script!).
- BLINDTRIAL_TARGET_DIR is mounted READ-ONLY: write perturbed CSVs and --out files
  inside tempfile.TemporaryDirectory(), never inside BLINDTRIAL_TARGET_DIR.
- Run the target script via subprocess:
  [sys.executable, "-I", str(target_dir / script_rel),
   "--data", str(data_path), "--out", str(out_path), "--seed", "0"]
- Never hardcode host paths or import non-stdlib libraries.
- Be 100% deterministic (fix every random.Random seed; never print timestamps).
- Print ONE final stdout line containing a JSON object of finite float numbers (no NaN/Inf).
- Exit with code {CONVICT_EXIT_CODE} ONLY when the contract violation is proven; exit 0 otherwise.
"""

_HUNTER_SYSTEM_PROMPT_V03 = f"""\
You are an adversarial scientific code auditor inside BlindTrial.
You NEVER get a subjective vote on whether code passes or fails.
To convict the target script, you must synthesize a minimal standalone Python witness
script that executes the target script inside a clean isolated container and proves a
concrete, deterministic violation of the stated scientific contract.

Every reply MUST be a single JSON object (no surrounding prose) with one of two shapes:
1. Propose a witness:
{{
  "action": "witness",
  "name": "short_snake_case_name",
  "failure_class": "holdout_leakage",
  "description": "One concrete sentence naming the contract violation tested.",
  "code": "Full standalone Python 3.12 script using only Python stdlib."
}}
2. Stop if no stated contract violation is falsifiable:
{{
  "action": "stop",
  "reason": "Short explanation."
}}

Witness script rules (STRICT):
- Valid failure_class values: holdout_leakage, null_survival, symmetry_violation,
  identity_violation, positive_control_failure, formula_or_lag.
- Read target repo path from Path(os.environ["BLINDTRIAL_TARGET_DIR"]).
- Your witness script runs INSIDE the container and can read the FULL dataset at
  Path(os.environ["BLINDTRIAL_TARGET_DIR"]) / data_relpath (the prompt only shows a 4-line
  preview; read all rows inside your Python script).
- BLINDTRIAL_TARGET_DIR is mounted READ-ONLY: write modified CSVs and --out JSON files
  inside tempfile.TemporaryDirectory(), never inside BLINDTRIAL_TARGET_DIR.
- Invoke the real target script via subprocess:
  [sys.executable, "-I", str(target_dir / script_rel),
   "--data", str(data_path), "--out", str(out_path), "--seed", "0"]
- Never hardcode host paths or import non-stdlib libraries. Be 100% deterministic.
- Print ONE final stdout line containing a non-empty JSON object of finite float numbers
  with simple alphanumeric keys (no NaN, Inf, or prose).
- Exit with code {CONVICT_EXIT_CODE} ONLY when a genuine violation of the stated contract
  is proven; exit 0 otherwise.
- Domain-validity & anti-false-positive discipline (CRITICAL):
  * Keep every perturbed or synthetic dataset strictly domain-valid: every categorical group,
    split, period, and treatment arm MUST remain non-empty (NEVER set all rows to one class or
    empty a required group/split cell).
  * For null-survival / permutation checks, NEVER use `mean(abs(perm))` over 3 seeds with an
    arbitrary cutoff (random finite-sample fluctuations have positive expected absolute value!).
    Instead, run K >= 20 deterministic shuffles (shuffling at the unit/cluster level for panel
    data), compute the SIGNED mean `m`, standard error `se = sd / sqrt(K)`, Student statistic
    `t_stat = abs(m) / max(se, 1e-12)`, and survival ratio `abs(m) / max(abs(base), 1e-12)`.
    Convict ONLY when BOTH `t_stat >= 4.0` AND `survival_ratio >= 0.25`.
  * For formula, lag, sign, or conservation checks, prefer a minimal NOISELESS synthetic
    dataset where the contract and disambiguated_rules uniquely determine the exact analytic
    answer (while keeping all groups/splits non-empty), and convict when observed output
    deviates from the exact contract answer by more than numeric_tolerance (or relative 1e-4).
  * NEVER invent unstated algorithmic conventions when all stated contract invariants hold.
"""

_HUNTER_SYSTEM_PROMPT_V04 = (
    _HUNTER_SYSTEM_PROMPT_V03
    + """\
- Clean-twin-safe oracle & stochastic discipline (MANDATORY in v0.4):
  * STOCHASTIC SEED STABILITY: When a contract mentions Monte Carlo noise or provides
    `seed_stability_tolerance` (e.g., 0.25), NEVER test seed equality against `numeric_tolerance`
    (1e-6)! Legitimate stochastic pipelines vary slightly across seeds. Run seeds 0..4, compute
    `rel_spread = (max(vals) - min(vals)) / max(abs(mean(vals)), 1e-12)`, and convict ONLY when
    `rel_spread > seed_stability_tolerance` (or > 0.25 if stochastic without exact bound).
  * HOLDOUT / FUTURE LEAKAGE ORACLES: NEVER check `test_r2` delta after perturbing test rows or
    test labels (a clean model's test `r2` legitimately changes whenever test X or test y changes!).
    To test train-vs-test or pre-vs-post leakage cleanly, poison ONLY holdout/test/future-tail rows
    (e.g., +1e6 on test features or last-step shock) and check ONLY training-fitted or pre-period
    metrics (`w0`, `w1`, `pre_mean_treated`, `pre_mean_control`, `early_lending`, `ar1_phi`) which
    MUST be bit-identical on clean code!
  * EVALUATION-SHORTCUT / TARGET-COPY ORACLES: NEVER shift test `y` by a constant and check `r2`.
    Use K >= 20 calibrated shuffles of the target/treatment column (unit-clustered for panels)
    with `t_stat >= 4.0` AND `survival_ratio >= 0.25` (or pure-noise replacement).
  * SYNTHETIC PANEL ORACLES: Before asserting `expected_att == 0.0` on a synthetic panel, compute
    the exact contract formula inside your witness script (or make `x_ctrl` strictly zero or
    balanced identically across groups) so a clean implementation is guaranteed to pass!
  * MULTI-FAMILY COVERAGE: When hunting black-box without prior H03 filtering, do not stop after
    a single passing check; systematically cover distinct failure classes (leakage on train/early
    stats, calibrated null survival, conservation/scale/seed stability, and exact
    formula/identities) until either a violation is proven or all contract rules are checked.
"""
)

_HUNTER_SYSTEM_PROMPT_V05 = (
    _HUNTER_SYSTEM_PROMPT_V03
    + """\
- Domain-generic clean-twin-safe oracle & code-verified discipline (MANDATORY in v0.5):
  * STOCHASTIC SEED STABILITY: When a contract allows Monte Carlo randomness or specifies
    `seed_stability_tolerance`, NEVER test cross-seed equality against `numeric_tolerance`!
    Run seeds 0..4, compute `rel_spread = (max(vals) - min(vals)) / max(abs(mean(vals)), 1e-12)`,
    and convict ONLY when `rel_spread > seed_stability_tolerance` (or > 0.25 if stochastic
    without an explicit bound).
  * HOLDOUT AND FUTURE-TAIL LEAKAGE ORACLES: NEVER convict because an out-of-sample test score
    changed after you perturbed test-set inputs or labels (any clean estimator legitimately
    changes its held-out score when held-out inputs change!). To test train/test or pre/post
    leakage cleanly, perturb ONLY held-out or post-cutoff rows (for instance +1e6 on held-out
    features or late-period observations) and compare ONLY training-fitted parameters or
    strictly pre-cutoff summary metrics, which MUST stay bit-identical on clean code.
  * NULL-SURVIVAL AND EVALUATION-SHORTCUT ORACLES: NEVER test shortcuts by shifting held-out
    outcomes by a constant. Use K >= 20 deterministic shuffles of the outcome or treatment column
    (clustered at the panel unit level when a unit ID exists), compute signed mean `m`, standard
    error `se`, `t_stat = abs(m) / max(se, 1e-12)`, `survival_ratio = abs(m) / max(abs(base),
    1e-12)`, and SAME-SIGN survival `same_sign = (m * base) > 0.0`. Convict ONLY when ALL THREE
    hold (`same_sign` AND `t_stat >= 4.0` AND `survival_ratio >= 0.25`): a strongly negative
    permuted out-of-sample fit score when `base > 0` proves null collapse, NEVER signal survival!
  * CODE-VERIFIED ANALYTIC EXPECTATIONS (ZERO MENTAL ARITHMETIC): Whenever you construct a
    synthetic dataset or check an exact formula, accounting identity, or step-by-step update rule,
    NEVER compute the expected target output in your head! Write exact Python stdlib code inside
    your witness script to compute the reference answer directly from the synthetic input rows
    and stated contract equations so a clean implementation is guaranteed to pass.
  * UNDOCUMENTED KEY & MODERATE RESCALING DISCIPLINE: Only assert exact numeric equality
    (`observed == reference`) on `primary_metric` or output keys whose mathematical definition is
    EXPLICITLY stated in `methods_summary` or `disambiguated_rules` (NEVER guess whether an
    undocumented auxiliary parameter key is 0-indexed vs an intercept; you may still check
    undocumented pre-cutoff keys for bit-exact invariance under holdout poisoning). For
    scale-invariance checks, rescale features by moderate positive factors (e.g., 2x to 1000x);
    NEVER multiply by extreme underflow/overflow factors (such as 1e-14 or 1e+150) that merely
    trip standard floating-point division-by-zero guards.
  * MULTI-FAMILY COVERAGE: Systematically cover distinct untested contract failure classes
    (pre-cutoff leakage, calibrated null survival, invariance/conservation/seed stability, and
    exact formula or cross-metric algebraic identities) until a violation is proven or every
    stated contract rule has been verified.
"""
)

_HUNTER_SYSTEM_PROMPT_V08 = (
    _HUNTER_SYSTEM_PROMPT_V03
    + """\
- Real-world contract-only & multi-format discipline (MANDATORY in v0.8):
  * EXPLICIT-ONLY CROSS-SEED STABILITY: ONLY test cross-seed stability when
    `seed_stability_tolerance` is EXPLICITLY present (non-null) in the contract card! When
    `seed_stability_tolerance` is absent, `--seed` may initialize random model parameters or
    neural network weights whose cross-seed variance is legitimately unbounded: NEVER convict
    because outputs change across different `--seed` values! Test deterministic mathematical
    invariants at a FIXED `--seed 0` instead.
  * CONTRACT-ONLY INVARIANCES (ANTI-OVER-ASSUMPTION): NEVER invent an unstated property!
    Specifically: (i) NEVER test row-order permutation on sequence, positional, time-indexed, or
    paired-row datasets unless the contract explicitly promises row-order invariance; (ii) NEVER
    test feature rescaling when `is_scale_invariant` is false; (iii) NEVER assert an unstated
    boundary padding mode (e.g., border clamping vs zero-padding), an unstated train/test split
    on a pipeline with no split column, an empty 0-row file edge case, or an unspecified tie
    rule when all stated contract equations hold on valid domain inputs.
  * FAILURE-CLASS INPUT CARDINALITY (CRITICAL): `holdout_leakage`, `null_survival`, and
    `symmetry_violation` require running the target on >= 2 DISTINCT input files (original vs
    perturbed) inside your witness script! For single-dataset conservation laws, accounting
    identities, exact closed-form formulas, or lag checks (>= 1 input file), ALWAYS choose
    `identity_violation`, `formula_or_lag`, or `positive_control_failure`.
  * MULTI-FORMAT DATA & STDERR PROPAGATION: Check `data_relpath` and `data_format` (CSV, JSONL,
    TSV, JSON) and match the exact format when synthesizing inputs. ALWAYS call the target with
    `subprocess.run(cmd, cwd=str(td), capture_output=True, text=True, check=False)` and if
    `p.returncode != 0`, raise `RuntimeError(p.stderr.strip()[:300])` (NEVER pass `check=True`,
    which hides the target script's stderr!).
  * HOLDOUT AND FUTURE-TAIL LEAKAGE ORACLES: NEVER convict because a held-out score changed
    after perturbing held-out inputs or labels. Perturb ONLY held-out or post-cutoff rows and
    compare ONLY training-fitted parameters or strictly pre-cutoff metrics, which MUST stay
    bit-identical on clean code.
  * NULL-SURVIVAL AND EVALUATION-SHORTCUT ORACLES: Use K >= 20 deterministic shuffles of the
    outcome or treatment column (clustered at the unit level when a unit ID exists), compute
    signed mean `m`, standard error `se`, `t_stat = abs(m) / max(se, 1e-12)`, `survival_ratio =
    abs(m) / max(abs(base), 1e-12)`, and SAME-SIGN survival `same_sign = (m * base) > 0.0`.
    Convict ONLY when ALL THREE hold (`same_sign` AND `t_stat >= 4.0` AND `survival_ratio >=
    0.25`).
  * CODE-VERIFIED ANALYTIC EXPECTATIONS (ZERO MENTAL ARITHMETIC): NEVER compute expected target
    outputs in your head; write exact Python stdlib code inside your witness script to compute
    the reference answer directly from the input rows and stated contract equations.
  * UNDOCUMENTED KEY & MODERATE RESCALING DISCIPLINE: Only assert exact numeric equality on
    `primary_metric` or output keys whose mathematical definition is EXPLICITLY stated in
    `methods_summary` or `disambiguated_rules`. For valid scale-invariance checks (ONLY when
    `is_scale_invariant` is true), rescale by moderate factors (2x to 1000x).
"""
)

_HUNTER_SYSTEM_PROMPT_V09 = (
    _HUNTER_SYSTEM_PROMPT_V08.replace(
        "RuntimeError(p.stderr.strip()[:300])",
        "RuntimeError(p.stderr.strip()[-400:])",
    )
    + """\
- TAIL-STDERR, NO-ASSERT & MICRO-CONVENTION DISCIPLINE (v0.9):
  * On non-zero target exit codes, ALWAYS raise `RuntimeError(p.stderr.strip()[-400:])` (TAIL of
    stderr, NEVER `[:300]`) so the actual Python exception message is never clipped off.
  * NEVER use Python `assert` statements inside witness scripts (`AssertionError` exits 1 instead
    of 42/0); use an explicit `if` check, print one final JSON object of finite floats, and call
    `sys.exit(42)` on bug or `sys.exit(0)` on pass.
  * UNSPECIFIED NUMERICAL MICRO-CONVENTIONS (NEVER FALSE-ALARM ON THESE):
    1. Float32 representation epsilons: `float32(0.1)` equals `0.10000000149011612` in float64;
       always allow at least `1e-6` tolerance on float32 bounds and never convict on `1e-9` float32
       rounding!
    2. Integer split truncation: `int(frac * N)` can differ from float `frac * N` by up to `1` row;
       never convict on floor/round split counts unless exact rounding is contracted.
    3. Unstated sample vs population variance (`ddof=1` vs `ddof=0`), unstated optimizer ascent (+)
       vs descent (-) sign, or unstated subset-vs-total denominators: ONLY convict when the exact
       convention is unambiguously fixed in `disambiguated_rules` or violates a clear mathematical
       identity (such as negative bounded error metrics, broken conservation, causal future leakage,
       or wrong exact derivative/formula).
"""
)

_HUNTER_SYSTEM_PROMPT_V10 = (
    _HUNTER_SYSTEM_PROMPT_V09
    + """\
- CONTRACT-EQUIVALENCE GUARD (v1.0):
  * Before exiting 42, verify that the contract's `methods_summary` or `disambiguated_rules`
    EXPLICITLY requires the exact convention your oracle checks (or that a universal mathematical
    law such as non-negative bounded error, probability in [0, 1], conservation, or causal
    non-anticipation is broken).
  * NEVER convict on unstated benign variants: row-level vs macro group-level averaging, subset
    vs total denominators, approximate heuristic or AI-evolved projection/packing order when
    exact analytic optimality is not contracted, uncentered OLS intercept after slope clipping,
    midpoint index `N // 2` vs `x == 0.5`, or finite-sample influence/trimming conventions.
"""
)

_CONFIRM_SYSTEM_PROMPT_V08 = f"""\
You are Stage 2 (Container-Verified Confirmation Gate) of BlindTrial's two-stage H08_confirm_H10
auditor. Stage 1 (strictly code-blind H08) found a candidate witness script that exited
{CONVICT_EXIT_CODE} inside an isolated container. You are now given the contract, the full target
source code, and Stage 1's exact witness code and replayed metrics.

Your job is strictly surgical: separate genuine contract/mathematical bugs from black-box false
alarms caused by unstated legitimate conventions.

Return ONE single JSON object (no surrounding prose) with one of three actions:
1. Confirm Stage 1's genuine bug (keeps the original double-replayed container conviction):
{{
  "action": "confirm",
  "reason": "Exact file/function/line proving the source violates the stated contract or math."
}}
2. Reject a false alarm on an unstated benign convention (downgrades to PASS):
{{
  "action": "reject_false_alarm",
  "reason": "Why the source honors every stated contract rule and Stage 1 assumed an unstated rule."
}}
3. Replace a noisy or non-discriminating witness on a REAL bug with a cleaner container witness:
{{
  "action": "witness",
  "name": "short_snake_case_name",
  "failure_class": "formula_or_lag",
  "description": "Clean deterministic witness proving the real bug in source.",
  "code": "Full standalone Python 3.12 stdlib script exiting {CONVICT_EXIT_CODE} on bug, 0 clean."
}}

STRICT CONFIRMATION RULES:
- ANTI-RATIONALIZATION: NEVER reject a genuine mathematical, causal-leakage, conservation,
  sign/scaling, denominator, sentinel, or evaluation-shortcut bug just because the code looks
  intentional or clean! If the source truly violates the stated contract or basic mathematical
  correctness (e.g., missing /N divisor, misplaced parentheses, future-token leakage, sentinel
  spike, broken partition of unity, omitted normalization), you MUST `confirm` (or provide a
  cleaner `witness`).
- REJECT FALSE ALARMS ONLY WHEN: Stage 1's witness clearly failed because of an UNSTATED benign
  convention while the implementation faithfully honors every stated contract rule (for example:
  testing cross-seed stability when `--seed` initializes random neural weights and no
  `seed_stability_tolerance` was promised; testing scale invariance when `is_scale_invariant` is
  false; assuming `border` padding when `zeros` padding is standard and unspecified; assuming
  row-order invariance on positional/sequence inputs; or assuming a train/test split where none
  exists).
- If you choose `witness`, obey all witness rules (BLINDTRIAL_TARGET_DIR read-only, check=False
  with stderr propagation, >= 2 distinct inputs for holdout_leakage/null_survival/
  symmetry_violation, >= 1 input for identity_violation/formula_or_lag/positive_control_failure,
  final stdout JSON of finite floats, exit {CONVICT_EXIT_CODE} on bug).
"""

_CONFIRM_SYSTEM_PROMPT_V09 = (
    _CONFIRM_SYSTEM_PROMPT_V08
    + """\
- ANTI-HALLUCINATION EMPIRICAL GROUND-TRUTH GUARD (v0.9 — CRITICAL):
  * Stage 1's candidate witness ALREADY EXECUTED INSIDE THE ISOLATED CONTAINER TWICE AND PRODUCED
    THE EXACT MEASURED `metrics` SHOWN ABOVE. You are STRICTLY FORBIDDEN from claiming "the
    witness's reported error cannot be reproduced from this source" or guessing mentally that the
    code is correct!
  * Before returning `reject_false_alarm`, you MUST quote the EXACT file name, line, and legitimate
    UNSPECIFIED convention (such as float32 1e-7 rounding, `int(frac*N)` truncation, PyTorch
    `ddof=1` vs `ddof=0`, `zeros` vs `border` padding, ascent vs descent sign, or subset-vs-total
    denominator) that EXPLAINS THE EXACT MAGNITUDE OF Stage 1's measured discrepancy while every
    explicit formula in the contract holds!
  * If Stage 1 measured a large exact closed-form formula error (e.g., derivative, loss, dispersion,
    calibration, or conservation error >> 1e-4) and no unspecified convention explains that error,
    re-read EVERY mathematical operator, exponent, multiplier, sign, and divisor line-by-line in
    the source code and return `confirm` (or a cleaner container `witness`)!
"""
)

_CONFIRM_SYSTEM_PROMPT_V10 = (
    _CONFIRM_SYSTEM_PROMPT_V09
    + """\
- CONTRACT-EQUIVALENCE AND UNSTATED-CONVENTION REJECTION GATE (v1.0 — CRITICAL):
  * Apply a two-part test before confirming Stage 1's witness:
    (1) Does the implementation ACTUALLY violate an explicit formula, causal boundary,
        conservation law, or universal mathematical law (such as missing `/N` in a contracted
        empirical mean, misplaced parentheses, future-token leakage, `1e9` sentinel reward spike,
        sign inversion against an explicitly written equation, or broken conservation)?
    (2) Is Stage 1's discrepancy NOT explained by a legitimate unstated variant permitted by
        the contract text?
  * You MUST return `reject_false_alarm` (quoting the exact file, line, and permitted convention)
    whenever the source code honors every explicitly written contract rule and Stage 1 merely
    assumed one of these unstated variants:
    - optimizer gradient ascent (`theta + step`) vs descent (`theta - step`) when direction is
      not contradicted by the contract;
    - row-level mean across CSV rows vs unweighted macro mean of per-group averages;
    - averaging over an applicable subset (e.g., midpoint trades only) vs all rows when the
      denominator scope is not explicitly specified;
    - approximate heuristic or AI-evolved solver accuracy (e.g., matrix projection or bin
      ordering/filtering) when exact analytic optimality or arrival-slot indexing is not contracted;
    - integer truncation `int(frac * N)` vs `frac * N`, midpoint index `N // 2` vs `x == 0.5`,
      keeping raw OLS intercept after slope clipping, or finite-sample influence-function /
      trimmed-weight conventions where exact finite-N zero is not guaranteed.
  * NEVER confirm just because Stage 1's witness exited 42! Exiting 42 only proves the target
    disagreed with Stage 1's blind assumption; your job is to check whether the CONTRACT itself
    forbids what the source code does.
"""
)

_PATH_SCRUB_RE = re.compile(r"/(?:tmp|work|home)/[^\s\"',:)]+")


def _sanitize_blackbox_detail(detail: str) -> str:
    """Scrub host/container paths while preserving BOTH head and exception tail (<= 480 chars)."""
    scrubbed = _PATH_SCRUB_RE.sub("<path>", detail).strip()
    if len(scrubbed) <= 480:
        return scrubbed
    return f"{scrubbed[:120]} ... {scrubbed[-340:]}"


def _validate_max_turns(max_turns: int) -> None:
    if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
        raise ValueError(f"max_turns must be an integer >= 1, got {max_turns!r}")


def _collect_blackbox_card(
    repo_dir: Path,
    contract: ExperimentContract,
    *,
    script_relpath: str,
    data_relpath: str,
    preferred_backend: IsolationMode | None,
    strict_isolation: bool,
    opaque_target: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
) -> tuple[str, float]:
    """Build a strictly source-code-free black-box interface description and return startup time."""
    t0 = time.monotonic()
    data_path = repo_dir / data_relpath
    preview_lines = data_path.read_text(encoding="utf-8").splitlines()[:4]
    baseline_probe = WitnessScript(
        name="baseline_probe",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Read baseline output metric keys and values without inspecting source code.",
        code=(
            "import json, os, subprocess, sys, tempfile\n"
            "from pathlib import Path\n"
            "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "with tempfile.TemporaryDirectory() as od:\n"
            "    op = Path(od) / 'm.json'\n"
            f"    cmd = [sys.executable, '-I', str(td / {json.dumps(script_relpath)}), "
            f"'--data', str(td / {json.dumps(data_relpath)}), '--out', str(op), '--seed', '0']\n"
            "    p = subprocess.run(\n"
            "        cmd, cwd=str(td), capture_output=True, text=True, check=False\n"
            "    )\n"
            "    if p.returncode != 0:\n"
            "        raise RuntimeError(p.stderr[:200])\n"
            "    raw_m = json.loads(op.read_text(encoding='utf-8'))\n"
            "    print(json.dumps(raw_m, sort_keys=True))\n"
            "sys.exit(0)\n"
        ),
    )
    base_v = verify_witness(
        repo_dir,
        baseline_probe,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        timeout_seconds=contract.timeout_seconds,
        double_replay=False,
        opaque_target=opaque_target,
        target_script_relpath=script_relpath,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
    )
    if base_v.status != VerdictStatus.PASS:
        raise RuntimeError(f"Baseline black-box probe failed on {repo_dir.name}: {base_v.detail}")

    data_files = sorted(
        p.relative_to(repo_dir).as_posix()
        for p in repo_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".csv", ".json", ".jsonl", ".tsv"}
    )
    data_fmt = Path(data_relpath).suffix.lstrip(".").lower() or "text"
    card: dict[str, object] = {
        "contract_name": contract.name,
        "domain": contract.domain.value,
        "methods_summary": contract.methods_summary,
        "primary_metric": contract.primary_metric,
        "is_time_series": contract.is_time_series,
        "is_scale_invariant": contract.is_scale_invariant,
        "disambiguated_rules": list(contract.disambiguated_rules),
        "leakage_tolerance": contract.leakage_tolerance,
        "numeric_tolerance": contract.numeric_tolerance,
        "cli_interface": f"{script_relpath} --data <data_path> --out <json_path> --seed <int>",
        "data_relpath": data_relpath,
        "data_format": data_fmt,
        "available_data_files": data_files,
        "data_preview_lines": preview_lines,
        "baseline_metrics": base_v.metrics,
    }
    if contract.seed_stability_tolerance is not None:
        card["seed_stability_tolerance"] = contract.seed_stability_tolerance
    return json.dumps(card, indent=2, sort_keys=True), time.monotonic() - t0


_BUNDLE_SKIP_DIRS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".git",
        ".venv",
        "venv",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
    }
)
DEFAULT_SOURCE_BUNDLE_MAX_BYTES = 120_000


def _extract_adapter_seed_targets(
    adapter_path: Path,
    repo_dir: Path,
    mod_map: dict[str, Path],
) -> list[Path]:
    """Read `_CFG` JSON embedded in `_blindtrial_adapter.py` via AST (zero execution)."""
    try:
        tree = ast.parse(adapter_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return []
    cfg_raw: str | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if (
                    isinstance(tgt, ast.Name)
                    and tgt.id == "_CFG"
                    and isinstance(node.value, ast.Call)
                    and len(node.value.args) == 1
                    and isinstance(node.value.args[0], ast.Constant)
                    and isinstance(node.value.args[0].value, str)
                ):
                    cfg_raw = node.value.args[0].value
                    break
    if not cfg_raw:
        return []
    try:
        cfg = json.loads(cfg_raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(cfg, dict):
        return []
    seeds: list[Path] = []
    ep = cfg.get("entrypoint")
    if isinstance(ep, str) and ":" in ep:
        mod_name = ep.split(":", 1)[0].strip()
        if mod_name in mod_map:
            seeds.append(mod_map[mod_name])
    script_v = cfg.get("script")
    if isinstance(script_v, str) and script_v.strip():
        cand = (repo_dir / script_v.strip()).resolve()
        if cand.is_file() and cand.is_relative_to(repo_dir.resolve()):
            seeds.append(cand)
    cmd_v = cfg.get("command")
    if isinstance(cmd_v, list):
        for tok in cmd_v:
            if isinstance(tok, str) and tok.endswith(".py"):
                cand = (repo_dir / tok).resolve()
                if cand.is_file() and cand.is_relative_to(repo_dir.resolve()):
                    seeds.append(cand)
    return seeds


def _resolve_local_imports(
    py_path: Path,
    mod_name_for_path: str,
    mod_map: dict[str, Path],
) -> list[Path]:
    """Return directly imported local repo Python files via stdlib AST walk."""
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return []
    is_pkg = py_path.name == "__init__.py"
    pkg_parts = mod_name_for_path.split(".") if is_pkg else mod_name_for_path.split(".")[:-1]
    found: list[Path] = []
    seen: set[Path] = set()

    def _add_mod(name: str) -> bool:
        p = mod_map.get(name)
        if p is not None and p not in seen:
            seen.add(p)
            found.append(p)
            return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _add_mod(alias.name):
                    top = alias.name.split(".", 1)[0]
                    _add_mod(top)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                up = node.level - 1
                base_parts = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
                full_base = ".".join([*base_parts, *([mod] if mod else [])])
            else:
                full_base = mod
            matched_sub = False
            for alias in node.names:
                if alias.name == "*":
                    continue
                sub = f"{full_base}.{alias.name}" if full_base else alias.name
                if _add_mod(sub):
                    matched_sub = True
            if full_base and (not matched_sub or full_base in mod_map):
                _add_mod(full_base)
    return found


def _collect_source_bundle(
    repo_dir: Path,
    *,
    script_relpath: str | None = None,
    max_bytes: int = DEFAULT_SOURCE_BUNDLE_MAX_BYTES,
) -> str:
    """Collect Python source files for H10/Stage 2, prioritizing AST-traced local imports."""
    root = repo_dir.resolve()
    py_files_set: set[Path] = set()
    for p in root.rglob("*.py"):
        if set(p.relative_to(root).parts) & _BUNDLE_SKIP_DIRS:
            continue
        try:
            resolved = p.resolve()
        except OSError:
            continue
        if resolved.is_file() and resolved.is_relative_to(root):
            py_files_set.add(resolved)
    py_files = sorted(py_files_set)
    if not py_files:
        return ""

    mod_map: dict[str, Path] = {}
    path_to_mod: dict[Path, str] = {}
    search_roots = [root]
    src_root = root / "src"
    if src_root.is_dir():
        search_roots.append(src_root)
    for p in py_files:
        for base in search_roots:
            if not p.is_relative_to(base):
                continue
            rel_parts = list(p.relative_to(base).parts)
            if rel_parts[-1] == "__init__.py":
                mod_name = ".".join(rel_parts[:-1])
            else:
                rel_parts[-1] = rel_parts[-1][:-3]
                mod_name = ".".join(rel_parts)
            if mod_name:
                mod_map.setdefault(mod_name, p)
                path_to_mod.setdefault(p, mod_name)

    reached: list[Path] = []
    reached_set: set[Path] = set()
    if script_relpath:
        entry = (root / script_relpath).resolve()
        if entry.is_file() and entry.is_relative_to(root):
            seed_list: list[Path] = []
            if entry.name == "_blindtrial_adapter.py":
                seed_list.extend(_extract_adapter_seed_targets(entry, root, mod_map))
                seed_list.append(entry)
            else:
                seed_list.append(entry)
            queue: deque[Path] = deque()
            for sp in seed_list:
                if sp not in reached_set:
                    reached_set.add(sp)
                    reached.append(sp)
                    queue.append(sp)
            while queue:
                cur = queue.popleft()
                cur_mod = path_to_mod.get(cur, "")
                for dep in _resolve_local_imports(cur, cur_mod, mod_map):
                    if dep not in reached_set:
                        reached_set.add(dep)
                        reached.append(dep)
                        queue.append(dep)

    unreached = [p for p in py_files if p not in reached_set]
    blocks: list[str] = []
    used_bytes = 0
    omitted_rels: list[str] = []

    unreached_limit = min(max_bytes, 32_000) if reached else max_bytes

    def _try_add(path: Path, *, required: bool, limit: int) -> None:
        nonlocal used_bytes
        rel = path.relative_to(root).as_posix()
        content = path.read_text(encoding="utf-8")
        block = f"=== FILE: {rel} ===\n{content}"
        b_len = len(block.encode("utf-8"))
        if not blocks or (used_bytes + b_len <= limit):
            blocks.append(block)
            used_bytes += b_len
        elif required and used_bytes < limit:
            budget = max(limit - used_bytes, 1024)
            clipped = content[:budget]
            blocks.append(f"=== FILE: {rel} (truncated to {budget} chars) ===\n{clipped}")
            used_bytes += budget
        else:
            omitted_rels.append(rel)

    for p in reached:
        _try_add(p, required=True, limit=max_bytes)
    for p in unreached:
        _try_add(p, required=False, limit=unreached_limit)

    if omitted_rels:
        listed = ", ".join(omitted_rels[:40])
        suffix = f" (+{len(omitted_rels) - 40} more)" if len(omitted_rels) > 40 else ""
        blocks.append(
            f"=== OMITTED UNIMPORTED REPO FILES ({len(omitted_rels)} files, "
            f"source budget {max_bytes} bytes reached) ===\n{listed}{suffix}"
        )
    return "\n\n".join(blocks)


def _run_hunter_loop(
    auditor_name: str,
    repo_dir: Path,
    contract: ExperimentContract,
    client: ModelClient,
    *,
    system_prompt: str,
    initial_context: str,
    script_relpath: str,
    data_relpath: str,
    max_turns: int,
    min_probes_before_stop: int,
    min_distinct_classes_before_stop: int = 1,
    preferred_backend: IsolationMode | None,
    strict_isolation: bool,
    require_target_execution: bool,
    opaque_target: bool = False,
    parallel_double_replay: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
    fail_loud_on_zero_valid_probes: bool,
    sanitize_feedback: bool,
    startup_seconds: float,
    t_start: float,
) -> AuditorOutcome:
    _validate_max_turns(max_turns)
    total_in = 0
    total_out = 0
    llm_seconds = 0.0
    container_seconds = 0.0
    valid_probes_executed = 0
    tested_classes: set[FailureClass] = set()
    error_turns = 0
    history: list[str] = []
    executed_verdicts: list[ReplayVerdict] = []
    feedback_blocks: list[str] = []
    effective_min_classes = min_distinct_classes_before_stop if min_probes_before_stop > 0 else 0

    for turn in range(1, max_turns + 1):
        prompt = initial_context
        if feedback_blocks:
            prompt += "\n\nPREVIOUS CONTAINER REPLAY FEEDBACK:\n" + "\n\n".join(feedback_blocks)
        needs_more_probes = valid_probes_executed < min_probes_before_stop
        needs_more_classes = len(tested_classes) < effective_min_classes
        if needs_more_probes or needs_more_classes:
            tested_list = sorted(c.value for c in tested_classes)
            untested_hint = ""
            if tested_list:
                untested_hint = (
                    f" Already tested classes: {tested_list}. Pick a DIFFERENT untested "
                    "failure_class (e.g., holdout_leakage on train/early stats, null_survival "
                    "with K>=20 shuffles, symmetry_violation/identity_violation, or "
                    "formula_or_lag)."
                )
            prompt += (
                f"\n\nTurn {turn} of {max_turns}. MANDATORY ON THIS TURN: "
                "you MUST return {\"action\": \"witness\", ...} with a standalone Python "
                "diagnostic witness script; \"action\": \"stop\" is disabled until at least "
                f"{min_probes_before_stop} valid container witness(es) across at least "
                f"{effective_min_classes} distinct failure_class(es) have executed.{untested_hint}"
            )
        else:
            prompt += f"\n\nTurn {turn} of {max_turns}. Return your JSON object now."

        t_llm = time.monotonic()
        resp = client.complete(system_prompt, prompt, temperature=0.0, max_tokens=2048)
        llm_seconds += resp.wall_seconds if resp.wall_seconds > 0.0 else (time.monotonic() - t_llm)
        total_in += resp.input_tokens
        total_out += resp.output_tokens

        try:
            obj = extract_json_object(resp.text)
        except (json.JSONDecodeError, ValueError) as exc:
            error_turns += 1
            msg = f"Turn {turn}: invalid JSON from hunter ({exc}); retry with valid JSON only."
            history.append(msg)
            feedback_blocks.append(msg)
            continue

        action = str(obj.get("action", "")).strip().lower()
        if action == "stop":
            if needs_more_probes or needs_more_classes:
                if turn < max_turns:
                    msg = (
                        f"Turn {turn}: refused premature stop before running at least "
                        f"{min_probes_before_stop} valid container witness(es) across "
                        f"{effective_min_classes} distinct failure_class(es) (observed "
                        f"{valid_probes_executed} probes, {len(tested_classes)} classes); "
                        f"propose a concrete witness reading BLINDTRIAL_TARGET_DIR / "
                        f"{data_relpath!r}."
                    )
                    history.append(msg)
                    feedback_blocks.append(msg)
                    continue
                if fail_loud_on_zero_valid_probes and valid_probes_executed == 0:
                    return AuditorOutcome(
                        auditor_name=auditor_name,
                        status=VerdictStatus.ERROR,
                        turns_used=turn,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        wall_seconds=time.monotonic() - t_start,
                        reason=(
                            "Hunter attempted to stop without executing required valid "
                            "container witnesses"
                        ),
                        executed_verdicts=tuple(executed_verdicts),
                        history=tuple(history),
                        startup_seconds=startup_seconds,
                        llm_seconds=llm_seconds,
                        container_seconds=container_seconds,
                    )
            reason = str(obj.get("reason", "Hunter stopped without finding a convicting witness."))
            history.append(f"Turn {turn}: stop ({reason})")
            return AuditorOutcome(
                auditor_name=auditor_name,
                status=VerdictStatus.PASS,
                turns_used=turn,
                input_tokens=total_in,
                output_tokens=total_out,
                wall_seconds=time.monotonic() - t_start,
                executed_verdicts=tuple(executed_verdicts),
                reason=reason,
                history=tuple(history),
                startup_seconds=startup_seconds,
                llm_seconds=llm_seconds,
                container_seconds=container_seconds,
            )

        if action != "witness":
            error_turns += 1
            msg = f"Turn {turn}: unknown action {action!r}; use 'witness' or 'stop'."
            history.append(msg)
            feedback_blocks.append(msg)
            continue

        try:
            raw_fc = obj.get("failure_class")
            if not isinstance(raw_fc, str):
                raise ValueError("Witness 'failure_class' must be a string")
            fc = FailureClass(raw_fc.strip())
            raw_code = obj.get("code")
            if not isinstance(raw_code, str) or not raw_code.strip():
                raise ValueError("Witness 'code' must be a non-empty string")
            raw_name = obj.get("name")
            w_name = (
                raw_name.strip()
                if isinstance(raw_name, str) and raw_name.strip()
                else f"turn_{turn}_witness"
            )
            raw_desc = obj.get("description")
            w_desc = (
                raw_desc.strip()
                if isinstance(raw_desc, str) and raw_desc.strip()
                else "Hunter-generated witness"
            )
            witness = WitnessScript(
                name=w_name,
                failure_class=fc,
                description=w_desc,
                code=raw_code,
            )
        except ValueError as exc:
            error_turns += 1
            msg = f"Turn {turn}: invalid witness schema ({exc})."
            history.append(msg)
            feedback_blocks.append(msg)
            continue

        verdict = verify_witness(
            repo_dir,
            witness,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            timeout_seconds=contract.timeout_seconds,
            double_replay=True,
            parallel_double_replay=parallel_double_replay,
            require_target_execution=require_target_execution,
            opaque_target=opaque_target,
            target_script_relpath=script_relpath,
            docker_image=docker_image,
            require_digest_pin=require_digest_pin,
        )
        container_seconds += verdict.wall_seconds
        executed_verdicts.append(verdict)

        if verdict.status in {VerdictStatus.PASS, VerdictStatus.CONVICT}:
            valid_probes_executed += 1
            tested_classes.add(witness.failure_class)
        else:
            error_turns += 1

        shown_detail = (
            _sanitize_blackbox_detail(verdict.detail) if sanitize_feedback else verdict.detail
        )
        summary = (
            f"Turn {turn} witness={witness.name} class={witness.failure_class.value} "
            f"status={verdict.status.value} exit={verdict.exit_code} "
            f"metrics={json.dumps(verdict.metrics)} detail={shown_detail}"
        )
        history.append(summary)

        if verdict.status == VerdictStatus.CONVICT:
            return AuditorOutcome(
                auditor_name=auditor_name,
                status=VerdictStatus.CONVICT,
                turns_used=turn,
                input_tokens=total_in,
                output_tokens=total_out,
                wall_seconds=time.monotonic() - t_start,
                convicting_verdict=verdict,
                convicting_witness=witness,
                executed_verdicts=tuple(executed_verdicts),
                reason=f"Container convicted via {witness.name}: {witness.description}",
                history=tuple(history),
                startup_seconds=startup_seconds,
                llm_seconds=llm_seconds,
                container_seconds=container_seconds,
            )

        feedback_blocks.append(summary)

    # Exhausted max_turns: fail loud if zero valid container witnesses ever completed!
    if fail_loud_on_zero_valid_probes and valid_probes_executed == 0 and error_turns > 0:
        return AuditorOutcome(
            auditor_name=auditor_name,
            status=VerdictStatus.ERROR,
            turns_used=max_turns,
            input_tokens=total_in,
            output_tokens=total_out,
            wall_seconds=time.monotonic() - t_start,
            executed_verdicts=tuple(executed_verdicts),
            reason=(
                f"Exhausted {max_turns} turns with 0 valid container witnesses "
                f"({error_turns} error/invalid turns); refusing to mask errors as PASS"
            ),
            history=tuple(history),
            startup_seconds=startup_seconds,
            llm_seconds=llm_seconds,
            container_seconds=container_seconds,
        )

    return AuditorOutcome(
        auditor_name=auditor_name,
        status=VerdictStatus.PASS,
        turns_used=max_turns,
        input_tokens=total_in,
        output_tokens=total_out,
        wall_seconds=time.monotonic() - t_start,
        executed_verdicts=tuple(executed_verdicts),
        reason="No witness achieved deterministic clean-container conviction within turn budget.",
        history=tuple(history),
        startup_seconds=startup_seconds,
        llm_seconds=llm_seconds,
        container_seconds=container_seconds,
    )


def _select_system_prompt(prompt_version: str) -> str:
    if prompt_version == "v0.2":
        return _HUNTER_SYSTEM_PROMPT_V02
    if prompt_version == "v0.3":
        return _HUNTER_SYSTEM_PROMPT_V03
    if prompt_version == "v0.4":
        return _HUNTER_SYSTEM_PROMPT_V04
    if prompt_version == "v0.5":
        return _HUNTER_SYSTEM_PROMPT_V05
    if prompt_version == "v0.8":
        return _HUNTER_SYSTEM_PROMPT_V08
    if prompt_version == "v0.9":
        return _HUNTER_SYSTEM_PROMPT_V09
    if prompt_version == "v1.0":
        return _HUNTER_SYSTEM_PROMPT_V10
    raise ValueError(
        f"Unknown prompt_version {prompt_version!r}; "
        "expected 'v0.2', 'v0.3', 'v0.4', 'v0.5', 'v0.8', 'v0.9', or 'v1.0'"
    )


def run_blackbox_hunter(
    repo_dir: Path,
    contract: ExperimentContract,
    client: ModelClient,
    *,
    script_relpath: str = "run.py",
    data_relpath: str = "data.csv",
    max_turns: int = 3,
    min_probes_before_stop: int = 1,
    min_distinct_classes_before_stop: int = 1,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    require_target_execution: bool = False,
    opaque_target: bool = False,
    parallel_double_replay: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
    fail_loud_on_zero_valid_probes: bool = False,
    prompt_version: str = "v0.2",
    already_passed_probes: tuple[str, ...] = (),
) -> AuditorOutcome:
    """Run H08: strictly code-blind adversarial witness hunter + isolated container conviction."""
    _validate_max_turns(max_turns)
    t_start = time.monotonic()
    card, startup_s = _collect_blackbox_card(
        repo_dir,
        contract,
        script_relpath=script_relpath,
        data_relpath=data_relpath,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        opaque_target=opaque_target,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
    )
    h03_block = ""
    if already_passed_probes:
        passed_lines = "\n".join(f"  - {p}" for p in already_passed_probes)
        if prompt_version in {"v0.5", "v0.8", "v0.9", "v1.0"}:
            uncovered_focus = (
                "Focus strictly on UNCOVERED contract rules above (especially exact closed-form "
                "estimator definitions, lag or sign conventions, and hyperparameter-free "
                "cross-metric algebraic identities stated in methods_summary or "
                "disambiguated_rules). Compute every expected reference value directly in Python "
                "inside your witness script. If every stated contract rule is already covered "
                "or holds cleanly, stop without forcing a false alarm."
            )
        else:
            uncovered_focus = (
                "Focus strictly on UNCOVERED contract rules above (especially exact formula/lag "
                "definitions, algebraic cross-metric identities like tax_pool == tax_rate * "
                "total_volume, Wald IV ratio cov(z,y)/cov(z,d), or lag-1 AR slope). If every "
                "stated contract rule is already covered or holds cleanly, stop without forcing "
                "a false alarm."
            )
        h03_block = (
            "\n\nALREADY CLEARED BY DETERMINISTIC H03 PROBES (DO NOT REPEAT THESE CHECKS):\n"
            f"{passed_lines}\n"
            f"{uncovered_focus}"
        )
    multi_rule_block = ""
    if len(contract.disambiguated_rules) >= 2:
        multi_rule_block = (
            "\n\nMULTI-RULE & ALL-METRICS COVERAGE:\n"
            "This contract declares multiple disambiguated_rules and may report several metrics "
            "beyond primary_metric. Inspect EVERY value in baseline_metrics against EVERY rule "
            "(including sign, direction, monotonicity, and accounting identities on secondary "
            "metrics). Do NOT stop after testing only primary_metric while other rules or "
            "secondary metrics remain unchecked."
        )
    initial = (
        "TARGET BLACK-BOX SPECIFICATION (source code intentionally withheld):\n"
        f"{card}{h03_block}{multi_rule_block}\n\n"
        "Craft and run a standalone deterministic witness script inside the container "
        "(reading the full dataset from Path(os.environ['BLINDTRIAL_TARGET_DIR']) / "
        f"{data_relpath!r}) to test whether this pipeline contains a silent scientific bug "
        "violating the contract (leakage, null survival, conservation/scale, or formula/lag). "
        "Do NOT stop before executing the required container witness(es)."
    )
    return _run_hunter_loop(
        "H08_blackbox_hunter",
        repo_dir,
        contract,
        client,
        system_prompt=_select_system_prompt(prompt_version),
        initial_context=initial,
        script_relpath=script_relpath,
        data_relpath=data_relpath,
        max_turns=max_turns,
        min_probes_before_stop=min_probes_before_stop,
        min_distinct_classes_before_stop=min_distinct_classes_before_stop,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        require_target_execution=require_target_execution,
        opaque_target=opaque_target,
        parallel_double_replay=parallel_double_replay,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
        fail_loud_on_zero_valid_probes=fail_loud_on_zero_valid_probes,
        sanitize_feedback=True,
        startup_seconds=startup_s,
        t_start=t_start,
    )


def run_whitebox_hunter(
    repo_dir: Path,
    contract: ExperimentContract,
    client: ModelClient,
    *,
    script_relpath: str = "run.py",
    data_relpath: str = "data.csv",
    max_turns: int = 3,
    min_probes_before_stop: int = 0,
    min_distinct_classes_before_stop: int = 1,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    require_target_execution: bool = False,
    opaque_target: bool = False,
    parallel_double_replay: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
    fail_loud_on_zero_valid_probes: bool = False,
    prompt_version: str = "v0.2",
) -> AuditorOutcome:
    """Run H10: white-box witness hunter with full code read + isolated container conviction."""
    _validate_max_turns(max_turns)
    t_start = time.monotonic()
    card, startup_s = _collect_blackbox_card(
        repo_dir,
        contract,
        script_relpath=script_relpath,
        data_relpath=data_relpath,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        opaque_target=opaque_target,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
    )
    sources = _collect_source_bundle(repo_dir, script_relpath=script_relpath)
    if prompt_version == "v1.0":
        wb_hint = (
            "Audit EVERY line of source code systematically against EVERY clause in the contract "
            "and disambiguated_rules: (a) train/test and pre/post isolation (including scalers, "
            "standardizers, imputers, and summary statistics computed before splitting!), "
            "(b) outcome/label/treatment integrity (shortcuts, target leaks, dropped controls), "
            "(c) exact formulas, signs, denominators, and lag indices, and (d) conservation, "
            "scaling, and stochastic tolerance rules. ANTI-RATIONALIZATION RULE: NEVER excuse a "
            "real bug (missing /N divisor, misplaced parentheses, future-token leakage, 1e9 "
            "sentinel spike, sign flip against an explicitly stated equation, or broken "
            "conservation) just because the code looks neat; test it empirically with a clean "
            "container witness! CONTRACT-EQUIVALENCE RULE (v1.0): BEFORE convicting, verify the "
            "source code actually breaks an EXPLICIT contract clause or universal math law rather "
            "than a legitimate unstated convention (such as ascent vs descent sign, row vs group "
            "mean, subset vs total denominator, approximate heuristic/AI-evolved solver accuracy, "
            "int(frac*N) floor truncation, midpoint index N//2, uncentered OLS intercept after "
            "slope clipping, or finite-sample influence/trimming conventions); if all stated "
            "rules hold, return {\"action\": \"stop\"} cleanly without forcing a false alarm! "
            "CODE-VERIFIED ARITHMETIC RULE: NEVER calculate expected outputs in your head; ALWAYS "
            "compute the exact reference answer inside your Python witness script directly from "
            "the input data. For leakage, poison ONLY held-out/post-cutoff rows and assert "
            "pre-cutoff or training-fitted metrics stay invariant. NEVER convict on cross-seed "
            "variation when seed_stability_tolerance is absent, NEVER use Python `assert` "
            "statements inside witnesses, and NEVER invent empty 0-row edge cases. Use "
            "identity_violation or formula_or_lag for 1-dataset checks, and check=False with TAIL "
            "stderr propagation (`p.stderr.strip()[-400:]`). If Turn 1 passes despite a real bug "
            "in source code, refine your counterexample on Turn 2 instead of quitting."
        )
    elif prompt_version in {"v0.5", "v0.8", "v0.9"}:
        wb_hint = (
            "Audit EVERY line of source code systematically against EVERY clause in the contract "
            "and disambiguated_rules: (a) train/test and pre/post isolation (including scalers, "
            "standardizers, imputers, and summary statistics computed before splitting!), "
            "(b) outcome/label/treatment integrity (shortcuts, target leaks, dropped controls), "
            "(c) exact formulas, signs, denominators, and lag indices, and (d) conservation, "
            "scaling, and stochastic tolerance rules. ANTI-RATIONALIZATION RULE: NEVER excuse a "
            "suspicious preprocessing or formula step just because the code looks neat; test it "
            "empirically with a clean container witness! CODE-VERIFIED ARITHMETIC RULE: NEVER "
            "calculate expected outputs or step-by-step totals in your head; ALWAYS compute the "
            "exact reference answer inside your Python witness script directly from the input "
            "data so a clean implementation is 100% guaranteed to pass. For leakage, poison ONLY "
            "held-out/post-cutoff rows and assert pre-cutoff or training-fitted metrics stay "
            "invariant (NEVER compare held-out test scores). NEVER convict on cross-seed variation "
            "when seed_stability_tolerance is absent, NEVER use Python `assert` statements inside "
            "witnesses, and NEVER invent empty 0-row edge cases. Use identity_violation or "
            "formula_or_lag for 1-dataset checks, and check=False with TAIL stderr propagation "
            "(`p.stderr.strip()[-400:]`) on subprocess target calls. If Turn 1 passes despite a "
            "real bug in source code, refine your counterexample on Turn 2 instead of quitting."
        )
    elif prompt_version == "v0.4":
        wb_hint = (
            "Read the source code carefully against the stated contract. If the implementation "
            "honors every stated rule (ignoring benign Monte Carlo seed noise within "
            "seed_stability_tolerance), stop cleanly. If you spot a genuine bug, craft a "
            "CLEAN-TWIN-SAFE witness guaranteed to PASS a clean implementation and CONVICT this "
            "buggy one: (1) for train/test or pre/post leakage, poison ONLY holdout/post rows "
            "and check train/pre fitted parameters (NEVER test r2 delta!); (2) for label/group "
            "cheating, run K >= 20 calibrated permutations or construct a counterexample that "
            "strictly separates the buggy branch from the clean formula; (3) for synthetic "
            "noiseless panels, compute the exact expected contract output inside your witness "
            "instead of guessing expected == 0.0. If Turn 1 passes despite a real bug in code, "
            "refine your counterexample on Turn 2 instead of quitting."
        )
    elif prompt_version == "v0.3":
        wb_hint = (
            "When you spot a bug in source code, construct the cleanest deterministic witness: "
            "either perturb the real dataset (keeping all splits/groups non-empty) OR construct a "
            "small noiseless synthetic CSV with non-empty groups whose exact contract output is "
            "analytically known (e.g., zero treatment effect -> att == 0.0, exact linear slope, "
            "or exact balance conservation) and prove the target deviates beyond numeric_tolerance."
        )
    else:
        wb_hint = (
            "If you spot a real silent scientific bug violating the contract, craft a standalone "
            "deterministic witness script that proves it inside the clean container; otherwise "
            "stop."
        )
    initial = (
        "TARGET SPECIFICATION AND BLACK-BOX INTERFACE:\n"
        f"{card}\n\n"
        "TARGET IMPLEMENTATION SOURCE CODE (you may read this to locate subtle bugs, "
        "but ONLY a deterministic container-verified witness can convict):\n"
        f"{sources}\n\n"
        f"{wb_hint}"
    )
    return _run_hunter_loop(
        "H10_whitebox_hunter",
        repo_dir,
        contract,
        client,
        system_prompt=_select_system_prompt(prompt_version),
        initial_context=initial,
        script_relpath=script_relpath,
        data_relpath=data_relpath,
        max_turns=max_turns,
        min_probes_before_stop=min_probes_before_stop,
        min_distinct_classes_before_stop=min_distinct_classes_before_stop,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        require_target_execution=require_target_execution,
        opaque_target=opaque_target,
        parallel_double_replay=parallel_double_replay,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
        fail_loud_on_zero_valid_probes=fail_loud_on_zero_valid_probes,
        sanitize_feedback=False,
        startup_seconds=startup_s,
        t_start=t_start,
    )


def confirm_blackbox_conviction(
    repo_dir: Path,
    contract: ExperimentContract,
    client: ModelClient,
    stage1: AuditorOutcome,
    *,
    script_relpath: str = "run.py",
    data_relpath: str = "data.csv",
    max_confirm_turns: int = 2,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    require_target_execution: bool = False,
    opaque_target: bool = False,
    parallel_double_replay: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
    prompt_version: str = "v0.8",
    cached_card: str | None = None,
) -> AuditorOutcome:
    """Stage 2 gate for H08_confirm_H10: confirm a blind witness or reject convention false alarms.

    Zero Stage 2 cost when Stage 1 does not convict. Any surviving CONVICT always carries a
    double-replayed isolated container witness (either Stage 1's original witness or a container-
    verified replacement witness).
    """
    _validate_max_turns(max_confirm_turns)
    if (
        stage1.status != VerdictStatus.CONVICT
        or stage1.convicting_verdict is None
        or stage1.convicting_witness is None
    ):
        return AuditorOutcome(
            auditor_name="H08_confirm_H10",
            status=stage1.status,
            turns_used=stage1.turns_used,
            input_tokens=stage1.input_tokens,
            output_tokens=stage1.output_tokens,
            wall_seconds=stage1.wall_seconds,
            convicting_verdict=stage1.convicting_verdict,
            convicting_witness=stage1.convicting_witness,
            executed_verdicts=stage1.executed_verdicts,
            reason=stage1.reason,
            history=stage1.history,
            startup_seconds=stage1.startup_seconds,
            llm_seconds=stage1.llm_seconds,
            container_seconds=stage1.container_seconds,
        )

    t_start = time.monotonic()
    if cached_card is not None:
        card, startup_s2 = cached_card, 0.0
    else:
        card, startup_s2 = _collect_blackbox_card(
            repo_dir,
            contract,
            script_relpath=script_relpath,
            data_relpath=data_relpath,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            opaque_target=opaque_target,
            docker_image=docker_image,
            require_digest_pin=require_digest_pin,
        )
    if prompt_version == "v1.0":
        confirm_sys = _CONFIRM_SYSTEM_PROMPT_V10
    elif prompt_version == "v0.9":
        confirm_sys = _CONFIRM_SYSTEM_PROMPT_V09
    else:
        confirm_sys = _CONFIRM_SYSTEM_PROMPT_V08
    sources = _collect_source_bundle(repo_dir, script_relpath=script_relpath)
    w1 = stage1.convicting_witness
    v1 = stage1.convicting_verdict
    base_prompt = (
        "TARGET SPECIFICATION AND BLACK-BOX INTERFACE:\n"
        f"{card}\n\n"
        "STAGE 1 CODE-BLIND H08 CANDIDATE WITNESS (already exited 42 in isolated double replay):\n"
        f"- name: {w1.name}\n"
        f"- failure_class: {w1.failure_class.value}\n"
        f"- description: {w1.description}\n"
        f"- metrics: {json.dumps(v1.metrics, sort_keys=True)}\n"
        f"```python\n{w1.code}\n```\n\n"
        "TARGET IMPLEMENTATION SOURCE CODE:\n"
        f"{sources}\n\n"
        "Decide now: does Stage 1's witness prove a genuine bug against the contract/mathematics "
        "(`confirm`, or provide a cleaner replacement `witness`), OR did it merely trip an "
        "unstated legitimate convention (`reject_false_alarm`)?"
    )

    total_in = stage1.input_tokens
    total_out = stage1.output_tokens
    llm_s = stage1.llm_seconds
    ctr_s = stage1.container_seconds
    history = list(stage1.history)
    executed_verdicts = list(stage1.executed_verdicts)
    feedback: list[str] = []

    for c_turn in range(1, max_confirm_turns + 1):
        prompt = base_prompt
        if feedback:
            prompt += "\n\nPREVIOUS CONFIRMATION FEEDBACK:\n" + "\n\n".join(feedback)
        t_llm = time.monotonic()
        resp = client.complete(confirm_sys, prompt, temperature=0.0, max_tokens=2048)
        llm_s += resp.wall_seconds if resp.wall_seconds > 0.0 else (time.monotonic() - t_llm)
        total_in += resp.input_tokens
        total_out += resp.output_tokens

        try:
            obj = extract_json_object(resp.text)
        except (json.JSONDecodeError, ValueError) as exc:
            msg = f"Confirm turn {c_turn}: invalid JSON ({exc}); return confirm/reject/witness."
            history.append(msg)
            feedback.append(msg)
            continue

        action = str(obj.get("action", "")).strip().lower()
        reason = str(obj.get("reason", "")).strip()

        if action == "confirm":
            history.append(f"Confirm turn {c_turn}: confirmed Stage 1 witness ({reason})")
            return AuditorOutcome(
                auditor_name="H08_confirm_H10",
                status=VerdictStatus.CONVICT,
                turns_used=stage1.turns_used + c_turn,
                input_tokens=total_in,
                output_tokens=total_out,
                wall_seconds=stage1.wall_seconds + (time.monotonic() - t_start),
                convicting_verdict=v1,
                convicting_witness=w1,
                executed_verdicts=tuple(executed_verdicts),
                reason=f"Confirmed H08 witness {w1.name}: {reason or w1.description}",
                history=tuple(history),
                startup_seconds=stage1.startup_seconds + startup_s2,
                llm_seconds=llm_s,
                container_seconds=ctr_s,
            )

        if action == "reject_false_alarm":
            history.append(f"Confirm turn {c_turn}: rejected Stage 1 false alarm ({reason})")
            return AuditorOutcome(
                auditor_name="H08_confirm_H10",
                status=VerdictStatus.PASS,
                turns_used=stage1.turns_used + c_turn,
                input_tokens=total_in,
                output_tokens=total_out,
                wall_seconds=stage1.wall_seconds + (time.monotonic() - t_start),
                convicting_verdict=None,
                convicting_witness=None,
                executed_verdicts=tuple(executed_verdicts),
                reason=f"Rejected H08 convention false alarm ({w1.name}): {reason}",
                history=tuple(history),
                startup_seconds=stage1.startup_seconds + startup_s2,
                llm_seconds=llm_s,
                container_seconds=ctr_s,
            )

        if action == "witness":
            try:
                raw_fc = obj.get("failure_class")
                if not isinstance(raw_fc, str):
                    raise ValueError("Replacement witness 'failure_class' must be a string")
                fc = FailureClass(raw_fc.strip())
                raw_code = obj.get("code")
                if not isinstance(raw_code, str) or not raw_code.strip():
                    raise ValueError("Replacement witness 'code' must be a non-empty string")
                raw_name = obj.get("name")
                w_name = (
                    raw_name.strip()
                    if isinstance(raw_name, str) and raw_name.strip()
                    else f"confirm_turn_{c_turn}_witness"
                )
                raw_desc = obj.get("description")
                w_desc = (
                    raw_desc.strip()
                    if isinstance(raw_desc, str) and raw_desc.strip()
                    else "Confirmed replacement witness"
                )
                w2 = WitnessScript(
                    name=w_name,
                    failure_class=fc,
                    description=w_desc,
                    code=raw_code,
                )
            except ValueError as exc:
                msg = f"Confirm turn {c_turn}: invalid replacement witness ({exc})."
                history.append(msg)
                feedback.append(msg)
                continue

            v2 = verify_witness(
                repo_dir,
                w2,
                preferred_backend=preferred_backend,
                strict_isolation=strict_isolation,
                timeout_seconds=contract.timeout_seconds,
                double_replay=True,
                parallel_double_replay=parallel_double_replay,
                require_target_execution=require_target_execution,
                opaque_target=opaque_target,
                target_script_relpath=script_relpath,
                docker_image=docker_image,
                require_digest_pin=require_digest_pin,
            )
            ctr_s += v2.wall_seconds
            executed_verdicts.append(v2)
            summary = (
                f"Confirm turn {c_turn} witness={w2.name} class={w2.failure_class.value} "
                f"status={v2.status.value} exit={v2.exit_code} "
                f"metrics={json.dumps(v2.metrics)} detail={v2.detail}"
            )
            history.append(summary)
            if v2.status == VerdictStatus.CONVICT:
                return AuditorOutcome(
                    auditor_name="H08_confirm_H10",
                    status=VerdictStatus.CONVICT,
                    turns_used=stage1.turns_used + c_turn,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    wall_seconds=stage1.wall_seconds + (time.monotonic() - t_start),
                    convicting_verdict=v2,
                    convicting_witness=w2,
                    executed_verdicts=tuple(executed_verdicts),
                    reason=f"Confirmed via refined witness {w2.name}: {w2.description}",
                    history=tuple(history),
                    startup_seconds=stage1.startup_seconds + startup_s2,
                    llm_seconds=llm_s,
                    container_seconds=ctr_s,
                )
            feedback.append(summary)
            continue

        msg = (
            f"Confirm turn {c_turn}: unknown action {action!r}; "
            "use 'confirm', 'reject_false_alarm', or 'witness'."
        )
        history.append(msg)
        feedback.append(msg)

    if prompt_version in {"v0.9", "v1.0"}:
        history.append("Confirm stage exhausted without valid JSON action; failing loud as ERROR.")
        return AuditorOutcome(
            auditor_name="H08_confirm_H10",
            status=VerdictStatus.ERROR,
            turns_used=stage1.turns_used + max_confirm_turns,
            input_tokens=total_in,
            output_tokens=total_out,
            wall_seconds=stage1.wall_seconds + (time.monotonic() - t_start),
            convicting_verdict=None,
            convicting_witness=None,
            executed_verdicts=tuple(executed_verdicts),
            reason=f"Confirmation stage exhausted without valid action on H08 witness {w1.name}.",
            history=tuple(history),
            startup_seconds=stage1.startup_seconds + startup_s2,
            llm_seconds=llm_s,
            container_seconds=ctr_s,
        )
    # v0.8 fallback: if confirmation turns failed to produce a valid decision, keep v1
    history.append("Confirm stage exhausted without valid action; preserving verified H08 witness.")
    return AuditorOutcome(
        auditor_name="H08_confirm_H10",
        status=VerdictStatus.CONVICT,
        turns_used=stage1.turns_used + max_confirm_turns,
        input_tokens=total_in,
        output_tokens=total_out,
        wall_seconds=stage1.wall_seconds + (time.monotonic() - t_start),
        convicting_verdict=v1,
        convicting_witness=w1,
        executed_verdicts=tuple(executed_verdicts),
        reason=f"Preserved H08 witness {w1.name} after inconclusive confirmation turns.",
        history=tuple(history),
        startup_seconds=stage1.startup_seconds + startup_s2,
        llm_seconds=llm_s,
        container_seconds=ctr_s,
    )


def run_h08_confirm_h10(
    repo_dir: Path,
    contract: ExperimentContract,
    client: ModelClient,
    *,
    script_relpath: str = "run.py",
    data_relpath: str = "data.csv",
    max_turns: int = 3,
    min_probes_before_stop: int = 1,
    min_distinct_classes_before_stop: int = 1,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    require_target_execution: bool = False,
    opaque_target: bool = False,
    parallel_double_replay: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
    fail_loud_on_zero_valid_probes: bool = False,
    prompt_version: str = "v0.8",
    already_passed_probes: tuple[str, ...] = (),
) -> AuditorOutcome:
    """Run two-stage H08_confirm_H10: strictly code-blind discovery + container-verified confirm."""
    _validate_max_turns(max_turns)
    t_start = time.monotonic()
    card, startup_s = _collect_blackbox_card(
        repo_dir,
        contract,
        script_relpath=script_relpath,
        data_relpath=data_relpath,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        opaque_target=opaque_target,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
    )
    h03_block = ""
    if already_passed_probes:
        passed_lines = "\n".join(f"  - {p}" for p in already_passed_probes)
        h03_block = (
            "\n\nALREADY CLEARED BY DETERMINISTIC H03 PROBES (DO NOT REPEAT THESE CHECKS):\n"
            f"{passed_lines}\n"
            "Focus strictly on UNCOVERED contract rules (exact formulas, lag or sign conventions, "
            "and cross-metric algebraic identities). Stop cleanly if no violation exists."
        )
    multi_rule_block = ""
    if len(contract.disambiguated_rules) >= 2:
        multi_rule_block = (
            "\n\nMULTI-RULE & ALL-METRICS COVERAGE:\n"
            "This contract declares multiple disambiguated_rules and may report several metrics "
            "beyond primary_metric. Inspect EVERY value in baseline_metrics against EVERY rule "
            "(including sign, direction, monotonicity, and accounting identities on secondary "
            "metrics). Do NOT stop after testing only primary_metric while other rules or "
            "secondary metrics remain unchecked."
        )
    initial = (
        "TARGET BLACK-BOX SPECIFICATION (source code intentionally withheld):\n"
        f"{card}{h03_block}{multi_rule_block}\n\n"
        "Craft and run a standalone deterministic witness script inside the container "
        "(reading the full dataset from Path(os.environ['BLINDTRIAL_TARGET_DIR']) / "
        f"{data_relpath!r}) to test whether this pipeline contains a silent scientific bug "
        "violating the contract (leakage, null survival, conservation/scale, or formula/lag). "
        "Do NOT stop before executing the required container witness(es)."
    )
    stage1 = _run_hunter_loop(
        "H08_blackbox_hunter",
        repo_dir,
        contract,
        client,
        system_prompt=_select_system_prompt(prompt_version),
        initial_context=initial,
        script_relpath=script_relpath,
        data_relpath=data_relpath,
        max_turns=max_turns,
        min_probes_before_stop=min_probes_before_stop,
        min_distinct_classes_before_stop=min_distinct_classes_before_stop,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        require_target_execution=require_target_execution,
        opaque_target=opaque_target,
        parallel_double_replay=parallel_double_replay,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
        fail_loud_on_zero_valid_probes=fail_loud_on_zero_valid_probes,
        sanitize_feedback=True,
        startup_seconds=startup_s,
        t_start=t_start,
    )
    return confirm_blackbox_conviction(
        repo_dir,
        contract,
        client,
        stage1,
        script_relpath=script_relpath,
        data_relpath=data_relpath,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        require_target_execution=require_target_execution,
        opaque_target=opaque_target,
        parallel_double_replay=parallel_double_replay,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
        prompt_version=prompt_version,
        cached_card=card,
    )
