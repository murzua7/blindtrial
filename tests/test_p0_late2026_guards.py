"""Failing-first pure-stdlib CPU tests for P0-15, P0-24, P0-21, P0-22, and P0-25/P0-23."""

from __future__ import annotations

import ast
import math
import pathlib
import sys
import zipfile
from fractions import Fraction

import pytest

from blindtrial.archive_seal import (
    EXCULPATED_BENIGN,
    SEAL_DIGEST_CORRUPT,
    SPLIT_BRAIN_CONFLICT,
    canonical_zip_digest,
    check_crashed_log_table_gate,
    compare_zip_archives,
    scan_qedcheck_seams,
    seal_manifest,
    verify_manifest_seal,
)
from blindtrial.audit_starvation import (
    WorkerMismatchError,
    apply_random_reserve_floor,
    compute_starvation_report,
    estimate_horvitz_thompson_recall,
)
from blindtrial.common_filtration_e import (
    certify_kappa_exact_integer,
    check_unit_aligned_filtration,
    common_filtration_simes_test,
    exact_small_k_kappa,
)
from blindtrial.judge_sdp import (
    compute_sdp_from_correlations,
    eq3_contaminated_rater_bounds,
    tetrachoric_correlation_stdlib,
)
from blindtrial.lean_trust_audit import (
    audit_lean_project_static,
    classify_trust_class,
    decide_release_policy,
    run_replay_adapter_self_test,
)
from blindtrial.spec import AuditCertificate, TypedProofReceipt, VerdictStatus

SRC_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "blindtrial"
NEW_MODULES = (
    "lean_trust_audit.py",
    "audit_starvation.py",
    "judge_sdp.py",
    "common_filtration_e.py",
    "archive_seal.py",
)


def test_all_new_modules_are_pure_stdlib() -> None:
    stdlib = set(sys.stdlib_module_names)
    for mod in NEW_MODULES:
        tree = ast.parse((SRC_DIR / mod).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in stdlib or top == "blindtrial", f"3p import {top} in {mod}"
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                top = node.module.split(".")[0]
                assert top in stdlib or top == "blindtrial", f"Third-party import {top} in {mod}"


def test_p015_lean_trust_audit_six_fixtures_policy_and_self_test() -> None:
    # 1 clean C3 conservation proof with positive & negative witnesses -> PASS
    clean_files = {
        "Main.lean": "-- note about sorry in comment\ntheorem conserve : True := trivial\n"
    }
    clean_rep = audit_lean_project_static(
        source_files=clean_files,
        headline_modules=["Main"],
        built_modules=["Main"],
        transitive_axioms={"conserve": ["propext", "Classical.choice", "Quot.sound"]},
        artifact_boundary="M",
        positive_witnesses={"mass_balance": 1.0},
        negative_witness_rejected=True,
    )
    assert clean_rep.trust_class == "C3"
    assert clean_rep.artifact_boundary == "M"
    assert clean_rep.passed is True
    assert clean_rep.static_only_no_live_replay is True

    # 5 adversarial fixtures -> ALL rejected fail-closed
    bad_cases = [
        # 1) macro sorry
        dict(
            source_files={"Main.lean": "macro \"auto\" : tactic => `(tactic| sorry)\n"},
            headline_modules=["Main"],
            built_modules=["Main"],
            transitive_axioms={"t": ["sorryAx"]},
            artifact_boundary="M",
            positive_witnesses={"x": 1.0},
            negative_witness_rejected=True,
        ),
        # 2) inconsistent prop axiom
        dict(
            source_files={"Main.lean": "axiom AxBoundedModelCheck : False\n"},
            headline_modules=["Main"],
            built_modules=["Main"],
            transitive_axioms={"t": ["AxBoundedModelCheck"]},
            artifact_boundary="M",
            positive_witnesses={"x": 1.0},
            negative_witness_rejected=True,
        ),
        # 3) debug.skipKernelTC
        dict(
            source_files={
                "Main.lean": "set_option debug.skipKernelTC true\ntheorem t : True := trivial\n"
            },
            headline_modules=["Main"],
            built_modules=["Main"],
            transitive_axioms={"t": []},
            artifact_boundary="M",
            positive_witnesses={"x": 1.0},
            negative_witness_rejected=True,
        ),
        # 4) empty CI build target skipping Main
        dict(
            source_files={"Main.lean": "theorem t : True := trivial\n"},
            headline_modules=["Main"],
            built_modules=[],
            transitive_axioms={"t": []},
            artifact_boundary="M",
            positive_witnesses={"x": 1.0},
            negative_witness_rejected=True,
        ),
        # 5) vacuous zero-step proof (negative witness not rejected)
        dict(
            source_files={"Main.lean": "theorem t : True := trivial\n"},
            headline_modules=["Main"],
            built_modules=["Main"],
            transitive_axioms={"t": []},
            artifact_boundary="M",
            positive_witnesses={"x": 1.0},
            negative_witness_rejected=False,
        ),
    ]
    for case in bad_cases:
        rep = audit_lean_project_static(**case)
        assert rep.passed is False

    # Classification hierarchy C0..C3
    assert classify_trust_class(["propext"], []) == "C3"
    assert classify_trust_class(["Lean.ofReduceBool"], []) == "C2"
    assert classify_trust_class(["Lean.ofReduceBool"], ["implemented_by"]) == "C1"
    assert classify_trust_class(["sorryAx"], []) == "C0"

    # P0-16 strict_disagreement=True 3-valued release policy
    assert decide_release_policy({"lean": "passed", "replay": "passed"}) == "passed"
    assert decide_release_policy({"lean": "passed", "replay": "failed"}) == "inconclusive"
    assert decide_release_policy({"lean": "failed", "replay": "failed"}) == "failed"
    assert decide_release_policy({"lean": "timeout"}) == "inconclusive"

    # Replay adapter injected-error self-test rejects always-0 broken checker
    assert (
        run_replay_adapter_self_test(
            lambda src: "debug.skipKernelTC" not in src and "sorry" not in src
        )
        is True
    )
    assert run_replay_adapter_self_test(lambda _src: True) is False

    # NaN refusal on witnesses
    with pytest.raises(ValueError, match="finite"):
        audit_lean_project_static(
            source_files=clean_files,
            headline_modules=["Main"],
            built_modules=["Main"],
            transitive_axioms={"conserve": []},
            artifact_boundary="M",
            positive_witnesses={"mass": float("nan")},
            negative_witness_rejected=True,
        )


def test_p024_audit_starvation_reserve_floor_and_ht_refusal() -> None:
    # Severe starvation detection (D_min / B <= 0.45)
    rep = compute_starvation_report(
        per_type_recall={"spec_gap": 0.034, "syntax_err": 0.35},
        type_weights={"spec_gap": 0.5, "syntax_err": 0.5},
        budget_b=0.10,
    )
    assert rep.severe_starvation is True
    assert abs(rep.worst_type_ratio - 0.34) < 1e-12

    # Mandatory 5% uniform random reserve floor + input sum-to-one conservation
    raw_pi = [0.0, 0.0, 0.5, 0.5]
    masses = [0.4, 0.4, 0.1, 0.1]
    floored = apply_random_reserve_floor(
        raw_pi,
        masses,
        budget_b=0.10,
        eps_floor=0.05,
        calibrated_worker_id="qwen-a",
        active_worker_id="qwen-a",
    )
    assert all(p >= 0.05 * 0.10 - 1e-12 for p in floored)
    assert sum(m * p for m, p in zip(masses, floored, strict=True)) <= 0.10 + 1e-12

    # Cross-worker mismatch refused loudly
    with pytest.raises(WorkerMismatchError):
        apply_random_reserve_floor(
            raw_pi,
            masses,
            budget_b=0.10,
            calibrated_worker_id="qwen-a",
            active_worker_id="llama-b",
        )

    # Unnormalized stratum masses refused (Seat 2 S2-16)
    with pytest.raises(ValueError, match="sum to 1"):
        apply_random_reserve_floor(raw_pi, [0.5, 0.5, 0.5, 0.5], budget_b=0.10)

    # Horvitz-Thompson refuses pi_k <= 0.0 loudly (Seat 2 S2-16) and recovers unbiased recall
    ht = estimate_horvitz_thompson_recall([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5])
    assert abs(ht - 0.5) < 1e-12
    with pytest.raises(ValueError, match="strictly positive"):
        estimate_horvitz_thompson_recall([1, 0], [0.0, 0.5])
    with pytest.raises(ValueError, match="finite"):
        estimate_horvitz_thompson_recall([1, 0], [float("nan"), 0.5])


def test_p021_judge_sdp_heywood_contract_eq3_and_tetrachoric() -> None:
    # Exact Eq. (3) analytical checkpoints to 1e-12
    lo, hi = eq3_contaminated_rater_bounds(0.40, 0.40)
    assert abs(lo - 0.0) < 1e-12 and abs(hi - 0.96) < 1e-12
    lo2, hi2 = eq3_contaminated_rater_bounds(0.40, 0.0)
    assert abs(lo2 - 0.40) < 1e-12 and abs(hi2 - 0.40) < 1e-12
    lo3, hi3 = eq3_contaminated_rater_bounds(0.40, 0.10)
    assert abs(lo3 - 0.1260607966) < 1e-6 and abs(hi3 - 0.7139392034) < 1e-6

    # Normal case + ceiling + effective votes + power status
    rep = compute_sdp_from_correlations(
        rho_jj=0.80, rho_jh=0.60, rho_hh=0.75, n_judges=6, n_items=960
    )
    assert abs(rep.sdp - 40.0) < 1e-12
    assert abs(rep.correlation_ceiling - math.sqrt(0.60)) < 1e-12
    assert abs(rep.effective_independent_votes - (6.0 / (1.0 + 5.0 * 0.80))) < 1e-12
    assert rep.heywood_violation is False
    assert rep.power_status == "CERTIFIABLE"

    # Explicit Heywood contract (Seat 2 S2-14): NEVER silently clamp SDP < 0 to 0.0
    hey = compute_sdp_from_correlations(rho_jj=0.60, rho_jh=0.90, rho_hh=0.60, n_items=200)
    assert hey.heywood_violation is True
    assert hey.sdp < 0.0
    assert hey.correlation_ceiling is None
    assert hey.power_status == "UNDERPOWERED_TO_CERTIFY_BELOW_15PCT"
    with pytest.raises(ValueError, match="Heywood"):
        compute_sdp_from_correlations(rho_jj=0.60, rho_jh=0.90, rho_hh=0.60, strict_heywood=True)

    # Pure-stdlib 64-node Gauss-Legendre tetrachoric check on balanced 2x2 table
    # Independent table -> r_tet == 0.0; strong positive table -> r_tet > 0.7
    assert abs(tetrachoric_correlation_stdlib(250, 250, 250, 250)) < 1e-9
    assert tetrachoric_correlation_stdlib(420, 80, 80, 420) > 0.75


def test_p022_common_filtration_e_exact_integer_recursion_and_guard() -> None:
    assert exact_small_k_kappa(2) == Fraction(4, 3)
    assert exact_small_k_kappa(3) == Fraction(3, 2)

    cert = certify_kappa_exact_integer(200, a_num=601, a_den=250, scale_d=10**12)
    assert cert.sum_m == 721444545784
    assert abs(cert.kappa_upper - 4.138352688064736) < 1e-12
    assert cert.kappa_upper < 4.14

    # Simes common-filtration test rejects strong signal, holds null, refuses NaN
    assert common_filtration_simes_test([0.001, 0.5, 0.8], alpha=0.05) is True
    assert common_filtration_simes_test([0.2, 0.5, 0.8], alpha=0.05) is False
    with pytest.raises(ValueError, match="finite"):
        common_filtration_simes_test([float("nan"), 0.5], alpha=0.05)

    # Remark 2.3 mid-unit stopping guard catches injected mid-unit stopping
    check_unit_aligned_filtration(
        [{"unit_id": 1, "stopped_mid_unit": False, "cross_coord_bet": False}]
    )
    with pytest.raises(ValueError, match="Remark 2.3"):
        check_unit_aligned_filtration(
            [{"unit_id": 1, "stopped_mid_unit": True, "cross_coord_bet": False}]
        )


def test_p025_archive_seal_ast_seams_and_p023_receipt(tmp_path: pathlib.Path) -> None:
    # 1) Canonical inner-ZIP timestamp invariance vs 1-byte split-brain detection
    z1 = tmp_path / "a.zip"
    z2 = tmp_path / "b.zip"
    z3 = tmp_path / "c.zip"
    with zipfile.ZipFile(z1, "w") as zf:
        zi = zipfile.ZipInfo("data.txt", date_time=(2026, 1, 1, 0, 0, 0))
        zf.writestr(zi, b"hello world")
    with zipfile.ZipFile(z2, "w") as zf:
        zi = zipfile.ZipInfo("data.txt", date_time=(2026, 12, 27, 12, 0, 0))
        zf.writestr(zi, b"hello world")
    with zipfile.ZipFile(z3, "w") as zf:
        zi = zipfile.ZipInfo("data.txt", date_time=(2026, 12, 27, 12, 0, 0))
        zf.writestr(zi, b"hello worle")
    assert canonical_zip_digest(z1) == canonical_zip_digest(z2)
    assert compare_zip_archives(z1, z2) == EXCULPATED_BENIGN
    assert compare_zip_archives(z1, z3) == SPLIT_BRAIN_CONFLICT

    # 2) Manifest sealing + 1-bit byte-0 tamper rejection
    f1 = tmp_path / "report.txt"
    f1.write_text("metric=1.23\n", encoding="utf-8")
    manifest = seal_manifest({"report.txt": f1})
    assert verify_manifest_seal(manifest, {"report.txt": f1}) == "SEAL_OK"
    raw = bytearray(f1.read_bytes())
    raw[0] ^= 0x01
    f1.write_bytes(bytes(raw))
    assert verify_manifest_seal(manifest, {"report.txt": f1}) == SEAL_DIGEST_CORRUPT

    # 3) QEDCheck AST seam probes + crashed-log gate
    bad_code = (
        "from scipy.optimize import linear_sum_assignment\n"
        "def f(xs, rec):\n"
        "    sem = xs.std() / len(xs)\n"
        "    ok = rec.get('is_harmful', True)\n"
        "    return sem, ok\n"
    )
    hits = {h["rule_id"] for h in scan_qedcheck_seams(bad_code)}
    assert "SEM_DIVIDED_BY_N_NOT_SQRT_N" in hits
    assert "METRIC_DEFAULT_SUCCESS_BIAS" in hits
    assert "UNCALLED_DECLARED_SOLVER" in hits

    clean_code = (
        "import math\n"
        "def f(xs, rec):\n"
        "    sem = xs.std() / math.sqrt(len(xs))\n"
        "    ok = rec.get('is_harmful', False)\n"
        "    return sem, ok\n"
    )
    assert len(scan_qedcheck_seams(clean_code)) == 0

    assert check_crashed_log_table_gate(exit_code=0, logged_losses=[0.5, 0.2]) is True
    with pytest.raises(ValueError, match="nonzero"):
        check_crashed_log_table_gate(exit_code=1, logged_losses=[0.5])
    with pytest.raises(ValueError, match="finite"):
        check_crashed_log_table_gate(exit_code=0, logged_losses=[0.5, float("nan")])

    # 4) Joint P0-23 / P0-25 TypedProofReceipt inside AuditCertificate (backward-compatible)
    receipt = TypedProofReceipt(
        proved=("split_disjointness",),
        assumed=("exact_null_law",),
        out_of_scope=("python_ast_to_lean_semantics",),
    )
    cert = AuditCertificate(
        contract_name="demo",
        contract_hash="a" * 64,
        repo_hash="b" * 64,
        overall_status=VerdictStatus.PASS,
        verdicts=(),
        proof_receipt=receipt,
        canonical_archive_sha256=canonical_zip_digest(z1),
    )
    assert '"out_of_scope"' in cert.to_json()
