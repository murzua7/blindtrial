"""H02: Code-blind cross-paradigm differential execution oracle.

Consumes strictly the source-code-free black-box contract card (never target source code),
synthesizes a minimal noiseless synthetic dataset with non-empty groups plus an independent
analytic reference calculation, runs the target script inside the isolated container across
two clean replays, and convicts with `FailureClass.FORMULA_OR_LAG` only when the target
deviates beyond tolerance on an unambiguously specified quantity.
"""

from __future__ import annotations

import time
from pathlib import Path

from blindtrial.auditors.client import ModelClient
from blindtrial.auditors.hunters import (
    AuditorOutcome,
    _collect_blackbox_card,
    _run_hunter_loop,
    _validate_max_turns,
)
from blindtrial.sandbox import CONVICT_EXIT_CODE, DEFAULT_DOCKER_IMAGE, IsolationMode
from blindtrial.spec import ExperimentContract

_DIFFERENTIAL_SYSTEM_PROMPT = f"""\
You are a code-blind cross-paradigm differential auditor (H02) inside BlindTrial.
You NEVER see the target source code and NEVER get a subjective vote.
Your sole job is to test whether the black-box target script matches the exact mathematical
definition stated in the contract and disambiguated_rules on a minimal, NOISELESS synthetic
dataset where the exact answer is known analytically (and all splits/groups are non-empty).

Every reply MUST be a single JSON object (no surrounding prose) with one of two shapes:
1. Propose a differential witness:
{{
  "action": "witness",
  "name": "diff_short_name",
  "failure_class": "formula_or_lag",
  "description": "Exact analytic quantity compared against the black-box target.",
  "code": "Full standalone Python 3.12 stdlib script."
}}
2. Stop if the contract is consistent or leaves the exact formula under-specified:
{{
  "action": "stop",
  "reason": "Short explanation."
}}

STRICT DIFFERENTIAL RULES:
- Read target repo path from Path(os.environ["BLINDTRIAL_TARGET_DIR"]) (mounted READ-ONLY).
- Write synthetic CSVs and --out files ONLY inside tempfile.TemporaryDirectory().
- Run the target via subprocess:
  [sys.executable, "-I", str(target_dir / script_rel),
   "--data", str(syn_csv), "--out", str(out_json), "--seed", "0"]
- Construct a NOISELESS synthetic CSV with the EXACT column header from `data_preview_lines`,
  keeping EVERY split/period/treatment/group non-empty and realistic.
- Compute the independent reference value `ref_val` in Python stdlib directly from the
  contract's mathematical definition, assert any analytic self-check, then compare against
  the target's reported metric.
- ONLY exit {CONVICT_EXIT_CODE} when `abs(target_val - ref_val) > max(1e-4, 1e-3 * abs(ref_val))`
  on a quantity UNAMBIGUOUSLY determined by `methods_summary` and `disambiguated_rules`.
- If the contract omits a free hyperparameter (like an unspecified ridge penalty lambda or
  unstated learning rate) so the exact value cannot be pinned down without guessing, test
  ONLY an invariant quantity that is independent of that hyperparameter (such as exact zero
  treatment effect, exact double-entry deposit conservation, or exact zero-noise scaling),
  or return {{"action": "stop", "reason": "..."}} rather than guessing!
- Print ONE final stdout line containing a non-empty JSON object of finite float numbers
  with simple alphanumeric keys (e.g. {{"target_val": ..., "ref_val": ..., "abs_diff": ...}}).
"""

_DIFFERENTIAL_SYSTEM_PROMPT_V04 = (
    _DIFFERENTIAL_SYSTEM_PROMPT
    + """\
- HYPERPARAMETER-FREE ALGEBRAIC IDENTITIES (v0.4 — HIGH PRIORITY):
  Even when an algorithm's internal trading or matching step is unspecified, ALWAYS check any
  explicit algebraic identity or exact estimator stated in `disambiguated_rules` or
  `methods_summary` BEFORE stopping:
  1. Cross-metric accounting identities: e.g., when a contract states `tax_pool == tax_rate *
     total_volume` for constant `tax_rate` or `final_total_system_cash == 1000.0`, run on the
     real dataset or a constant-rate synthetic CSV and compare `tax_pool` vs `tax_rate *
     total_volume` directly!
  2. Exact closed-form estimators: e.g., Wald IV `beta_iv = cov(z, y) / cov(z, d)` (choose a
     strong synthetic instrument `z` with `var(z) >= 1.0`, `d = 2.0 * z + 1.0`, `y = 3.0 * d`
     so `cov(z, d)` is large and non-degenerate, giving exact `beta_iv = 3.0`!) or geometric
     AR(1) `y[t] = 0.5 * y[t-1]` (exact `ar1_phi = 0.5`!).
  3. Exact scale invariance: when `is_scale_invariant` is true, verify `f(10 * X) == f(X)` on
     the real dataset!
  4. Never guess unstated conventions on stochastic models (if `seed_stability_tolerance` is
     present, respect it); stop cleanly only when all explicit exact formulas and algebraic
     identities hold!
"""
)

_DIFFERENTIAL_SYSTEM_PROMPT_V05 = (
    _DIFFERENTIAL_SYSTEM_PROMPT
    + """\
- DOMAIN-GENERIC HYPERPARAMETER-FREE IDENTITIES & ANALYTIC ORACLES (v0.5, HIGH PRIORITY):
  Even when an algorithm omits an internal solver detail, ALWAYS check every explicit exact
  estimator or cross-metric algebraic identity stated in `methods_summary` or
  `disambiguated_rules` BEFORE stopping:
  1. Cross-metric algebraic identities: whenever the contract states an exact equation linking
     two or more reported outputs (such as a conserved stock total, a constant-rate ratio, or a
     zero-residual balance), test it directly on the real dataset or a minimal constant-parameter
     synthetic CSV and compute the expected relation in Python (never by mental arithmetic).
  2. Exact closed-form estimators on non-degenerate noiseless inputs: whenever the contract
     uniquely specifies a deterministic estimator (regression slope, ratio estimator, temporal
     lag coefficient, or difference estimator), construct a small NOISELESS synthetic CSV with
     strong non-degenerate signal and all required groups/splits non-empty, compute `ref_val`
     explicitly in Python from the synthetic rows, and check `abs(target_val - ref_val)`.
  3. Exact invariance laws: when `is_scale_invariant` is true, verify invariance under moderate
     uniform positive feature rescaling (e.g., 2x to 1000x, avoiding extreme underflow/overflow
     factors like 1e-14) on the real dataset.
  4. Partial-contract testing & undocumented keys: you do NOT need EVERY reported output metric to
     be analytically determined in order to test ONE unambiguously stated exact quantity or
     algebraic identity! If ANY single quantity (such as `primary_metric` or an explicit conserved
     stock total or cross-metric equation) is uniquely specified by the contract, test THAT
     quantity directly instead of stopping on Turn 1. Conversely, NEVER assert an exact guessed
     numeric value on an undocumented auxiliary output key whose indexing or definition is not
     stated in the contract!
  5. Respect `seed_stability_tolerance` on stochastic contracts and NEVER invent unstated
     conventions; stop cleanly once every unambiguous formula and algebraic identity holds.
"""
)


_DIFFERENTIAL_SYSTEM_PROMPT_V08 = (
    _DIFFERENTIAL_SYSTEM_PROMPT_V05
    + """\
- REAL-WORLD MULTI-FORMAT & EXPLICIT-SEED DISCIPLINE (v0.8):
  * Check `data_relpath` and `data_format` (CSV, JSONL, TSV, JSON) and match that exact format
    when synthesizing test inputs; always call the target with `check=False` and raise
    `RuntimeError(p.stderr.strip()[:300])` on non-zero return codes so errors are visible.
  * ONLY test cross-seed stability when `seed_stability_tolerance` is explicitly set in the
    contract card (when absent, fix `--seed 0` and test deterministic formulas or algebraic
    identities only).
  * NEVER invent unstated boundary padding modes, unstated scale invariance when
    `is_scale_invariant` is false, or empty 0-row edge cases.
  * NEVER use Python `assert` statements inside witness scripts: an `AssertionError` exits with
    code 1 and aborts the witness as an error instead of returning exit 42 or exit 0. Compare
    `target_val` against `ref_val` using an explicit `if` check, print one final JSON metrics line
    to stdout, and call `sys.exit(42)` on violation or `sys.exit(0)` on pass.
"""
)


_DIFFERENTIAL_SYSTEM_PROMPT_V09 = (
    _DIFFERENTIAL_SYSTEM_PROMPT_V08.replace(
        "RuntimeError(p.stderr.strip()[:300])",
        "RuntimeError(p.stderr.strip()[-400:])",
    )
    + """\
- TAIL-STDERR & NUMERICAL MICRO-CONVENTION DISCIPLINE (v0.9):
  * On non-zero target exit codes, ALWAYS propagate the TAIL of stderr (`p.stderr.strip()[-400:]`)
    so the actual Python exception message at the bottom of the traceback is never clipped off.
  * NEVER convict on tiny float32 representation epsilons (<= 1e-6, such as 0.10000000149 vs 0.1),
    integer floor/round split counts (int(frac * N) vs frac * N), unstated sample-vs-population
    variance ddof (N-1 vs N), unstated ascent (+) vs descent (-) optimizer sign, or unstated
    subset-vs-total denominators unless explicitly fixed by `disambiguated_rules`.
"""
)

_DIFFERENTIAL_SYSTEM_PROMPT_V10 = (
    _DIFFERENTIAL_SYSTEM_PROMPT_V09
    + """\
- CONTRACT-EQUIVALENCE DISCIPLINE (v1.0):
  * Convict ONLY when an EXPLICIT mathematical equation, bound, causality guarantee, or
    conservation law stated in `methods_summary` or `disambiguated_rules` is violated.
  * NEVER convict on legitimate unstated variants permitted by the contract text: optimizer
    ascent (+) vs descent (-) sign, row-level vs macro group-level averaging, subset vs full
    denominator, approximate heuristic or AI-evolved solver error when exact analytic optimality
    is not promised, uncentered ordinary-least-squares intercept after slope clipping, midpoint
    index rounding (`N // 2` vs `x == 0.5`), or finite-sample influence/trimming conventions.
"""
)

_ACTIVE_PROMPT_VERSIONS: frozenset[str] = frozenset({"v0.5", "v0.8", "v0.9", "v1.0"})


def _is_active_prompt_version(prompt_version: str) -> bool:
    """Return True for v0.5+ active differential prompt versions (never drops on v1.x)."""
    if prompt_version in _ACTIVE_PROMPT_VERSIONS:
        return True
    if prompt_version.startswith("v"):
        head = prompt_version[1:].split(".", 1)[0]
        if head.isdigit() and int(head) >= 1:
            return True
    return False


def run_differential_auditor(
    repo_dir: Path,
    contract: ExperimentContract,
    client: ModelClient,
    *,
    script_relpath: str = "run.py",
    data_relpath: str = "data.csv",
    max_turns: int = 2,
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
    """Run H02: strictly code-blind differential execution oracle on noiseless synthetic inputs."""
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
    prompt_map = {
        "v0.2": _DIFFERENTIAL_SYSTEM_PROMPT,
        "v0.3": _DIFFERENTIAL_SYSTEM_PROMPT,
        "v0.4": _DIFFERENTIAL_SYSTEM_PROMPT_V04,
        "v0.5": _DIFFERENTIAL_SYSTEM_PROMPT_V05,
        "v0.8": _DIFFERENTIAL_SYSTEM_PROMPT_V08,
        "v0.9": _DIFFERENTIAL_SYSTEM_PROMPT_V09,
        "v1.0": _DIFFERENTIAL_SYSTEM_PROMPT_V10,
    }
    if prompt_version not in prompt_map:
        raise ValueError(
            f"Unsupported differential prompt_version={prompt_version!r}; "
            f"expected one of {sorted(prompt_map)}"
        )
    sys_prompt = prompt_map[prompt_version]
    initial = (
        "TARGET BLACK-BOX CONTRACT (source code intentionally withheld for H02):\n"
        f"{card}\n\n"
        "Construct a minimal noiseless synthetic dataset (matching the exact `data_format` and "
        "schema with all splits/groups non-empty) OR a constant-parameter test where the contract "
        "and disambiguated_rules uniquely determine either an exact numeric output OR an exact "
        "hyperparameter-free algebraic identity across output metrics. Run the target inside "
        "the container and convict ONLY on a clear deterministic mismatch; otherwise stop cleanly."
    )
    return _run_hunter_loop(
        "H02_differential",
        repo_dir,
        contract,
        client,
        system_prompt=sys_prompt,
        initial_context=initial,
        script_relpath=script_relpath,
        data_relpath=data_relpath,
        max_turns=max_turns,
        min_probes_before_stop=1 if _is_active_prompt_version(prompt_version) else 0,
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
