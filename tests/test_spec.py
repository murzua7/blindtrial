"""Unit tests for spec.py contracts, hashing, key bounds, and fail-loud numeric guards."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from blindtrial import __version__
from blindtrial.spec import (
    MAX_METRIC_KEY_LENGTH,
    MAX_METRIC_KEYS,
    AuditCertificate,
    DomainKind,
    ExperimentContract,
    FailureClass,
    ReplayVerdict,
    VerdictStatus,
    WitnessScript,
    assert_finite_mapping,
    hash_directory,
    hash_file,
    hash_text,
)


def test_version_and_contract_validation() -> None:
    assert __version__ == "0.9.0"
    with pytest.raises(ValueError, match="name"):
        ExperimentContract("  ", DomainKind.MACHINE_LEARNING, "ridge", "r2")
    with pytest.raises(ValueError, match="methods_summary"):
        ExperimentContract("ok", DomainKind.MACHINE_LEARNING, "   ", "r2")
    with pytest.raises(ValueError, match="primary_metric"):
        ExperimentContract("ok", DomainKind.MACHINE_LEARNING, "ridge", "")
    with pytest.raises(ValueError, match="leakage_tolerance"):
        ExperimentContract(
            "ok", DomainKind.MACHINE_LEARNING, "ridge", "r2", leakage_tolerance=True
        )
    with pytest.raises(ValueError, match="numeric_tolerance"):
        ExperimentContract(
            "ok", DomainKind.MACHINE_LEARNING, "ridge", "r2", numeric_tolerance=False
        )
    with pytest.raises(ValueError, match="timeout_seconds"):
        ExperimentContract(
            "ok", DomainKind.MACHINE_LEARNING, "ridge", "r2", timeout_seconds=True
        )
    with pytest.raises(ValueError, match="timeout_seconds"):
        ExperimentContract("ok", DomainKind.MACHINE_LEARNING, "ridge", "r2", timeout_seconds=0.0)


def test_assert_finite_mapping_bounds_keys_and_rejects_overflow_and_collisions() -> None:
    with pytest.raises(ValueError, match="safe identifier"):
        assert_finite_mapping({"x" * (MAX_METRIC_KEY_LENGTH + 1): 1.0})
    with pytest.raises(ValueError, match="safe identifier"):
        assert_finite_mapping({"bad key with spaces": 1.0})
    with pytest.raises(ValueError, match="maximum allowed"):
        assert_finite_mapping({f"k{i}": float(i) for i in range(MAX_METRIC_KEYS + 1)})
    with pytest.raises(ValueError, match="duplicate normalized key"):
        assert_finite_mapping({1: 0.5, "1": 0.9})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="overflows float64"):
        assert_finite_mapping({"huge": 10**400})
    with pytest.raises(ValueError, match="non-finite"):
        assert_finite_mapping({"v": -math.inf})


def test_hash_directory_ignores_only_relative_cache_dirs_not_ancestors(tmp_path: Path) -> None:
    # Regression test for Seat 5 finding: ancestor directory named .pytest_cache must NOT blank hash
    repo_a = tmp_path / ".pytest_cache" / "repo_a"
    repo_b = tmp_path / ".pytest_cache" / "repo_b"
    repo_a.mkdir(parents=True)
    repo_b.mkdir(parents=True)
    (repo_a / "run.py").write_text("x = 1\n", encoding="utf-8")
    (repo_b / "run.py").write_text("x = 2\n", encoding="utf-8")
    (repo_a / "__pycache__").mkdir()
    (repo_a / "__pycache__" / "junk.pyc").write_bytes(b"ignored")

    h_a = hash_directory(repo_a)
    h_b = hash_directory(repo_b)
    assert h_a != h_b
    assert h_a != hash_text("")
    assert hash_file(repo_a / "run.py") == hash_text("x = 1\n")

    with pytest.raises(FileNotFoundError):
        hash_directory(tmp_path / "does_not_exist")


def test_witness_script_and_audit_certificate_serialization() -> None:
    with pytest.raises(ValueError, match="name"):
        WitnessScript("", FailureClass.FORMULA_OR_LAG, "print(1)", "desc")
    with pytest.raises(ValueError, match="code"):
        WitnessScript("w", FailureClass.FORMULA_OR_LAG, "   ", "desc")

    w = WitnessScript("w", FailureClass.FORMULA_OR_LAG, "print(1)", "desc")
    assert len(w.content_hash()) == 64

    c = ExperimentContract("demo", DomainKind.ECONOMETRICS, "DiD", "att")
    v = ReplayVerdict(
        witness_name="w",
        failure_class=FailureClass.FORMULA_OR_LAG,
        status=VerdictStatus.PASS,
        backend="subprocess_clean",
        network_isolated=False,
        reproducible_double_replay=True,
        exit_code=0,
        repo_hash="abc",
        witness_hash=w.content_hash(),
        metrics={"att": 1.5},
    )
    cert = AuditCertificate(
        contract_name=c.name,
        contract_hash=c.content_hash(),
        repo_hash="abc",
        overall_status=VerdictStatus.PASS,
        verdicts=(v,),
    )
    loaded = json.loads(cert.to_json())
    assert loaded["contract_name"] == "demo"
    assert loaded["verdicts"][0]["failure_class"] == "formula_or_lag"

    nan_cert = AuditCertificate(
        contract_name=c.name,
        contract_hash=c.content_hash(),
        repo_hash="abc",
        overall_status=VerdictStatus.PASS,
        verdicts=(v,),
        calibration_kill_rate=math.nan,
    )
    with pytest.raises(ValueError):
        nan_cert.to_json()


def test_seed_stability_tolerance_and_replay_verdict_finiteness_validation() -> None:
    c_ok = ExperimentContract(
        "stoch",
        DomainKind.AGENT_BASED_MODEL,
        "Stochastic model",
        "vol",
        seed_stability_tolerance=0.25,
    )
    assert c_ok.seed_stability_tolerance == 0.25
    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="seed_stability_tolerance"):
            ExperimentContract(
                "bad",
                DomainKind.AGENT_BASED_MODEL,
                "Stochastic model",
                "vol",
                seed_stability_tolerance=bad,
            )

    with pytest.raises(ValueError, match="wall_seconds"):
        ReplayVerdict(
            witness_name="w",
            failure_class=FailureClass.FORMULA_OR_LAG,
            status=VerdictStatus.PASS,
            backend="bwrap",
            network_isolated=True,
            reproducible_double_replay=True,
            exit_code=0,
            repo_hash="h",
            witness_hash="wh",
            wall_seconds=math.nan,
        )
    with pytest.raises(ValueError, match="non-finite"):
        ReplayVerdict(
            witness_name="w",
            failure_class=FailureClass.FORMULA_OR_LAG,
            status=VerdictStatus.PASS,
            backend="bwrap",
            network_isolated=True,
            reproducible_double_replay=True,
            exit_code=0,
            repo_hash="h",
            witness_hash="wh",
            metrics={"bad": math.nan},
        )


def test_v09_contract_neutral_invariant_fields_validation() -> None:
    c_ok = ExperimentContract(
        "inv_ok",
        DomainKind.MACHINE_LEARNING,
        "Bounded causal model.",
        "ece",
        is_row_order_invariant=True,
        prefix_invariant_metrics=("early_y", "step0_x"),
        metric_bounds=(("ece", 0.0, 1.0), ("min_eig", -1e-6, None)),
    )
    assert c_ok.is_row_order_invariant is True
    assert c_ok.prefix_invariant_metrics == ("early_y", "step0_x")
    assert len(c_ok.metric_bounds) == 2

    with pytest.raises(ValueError, match="metric_bounds"):
        ExperimentContract(
            "bad_nan",
            DomainKind.MACHINE_LEARNING,
            "Bad bound.",
            "ece",
            metric_bounds=(("ece", math.nan, 1.0),),
        )
    with pytest.raises(ValueError, match="metric_bounds"):
        ExperimentContract(
            "bad_order",
            DomainKind.MACHINE_LEARNING,
            "Inverted bound.",
            "ece",
            metric_bounds=(("ece", 1.0, 0.5),),
        )
    with pytest.raises(ValueError, match="metric_bounds"):
        ExperimentContract(
            "bad_both_none",
            DomainKind.MACHINE_LEARNING,
            "No bound.",
            "ece",
            metric_bounds=(("ece", None, None),),
        )
    with pytest.raises(ValueError, match="metric_bounds"):
        ExperimentContract(
            "bad_bool",
            DomainKind.MACHINE_LEARNING,
            "Bool bound.",
            "ece",
            metric_bounds=(("ece", True, 1.0),),
        )
    with pytest.raises(ValueError, match="metric_bounds"):
        ExperimentContract(
            "bad_inf",
            DomainKind.MACHINE_LEARNING,
            "Inf bound.",
            "ece",
            metric_bounds=(("ece", 0.0, math.inf),),
        )
    with pytest.raises(ValueError, match="prefix_invariant_metrics"):
        ExperimentContract(
            "bad_prefix",
            DomainKind.MACHINE_LEARNING,
            "Blank prefix.",
            "ece",
            prefix_invariant_metrics=("  ",),
        )
