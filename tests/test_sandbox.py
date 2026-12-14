"""Tests for pure domain contracts, fail-loud numeric guards, and clean witness replay."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from blindtrial.sandbox import (
    CONVICT_EXIT_CODE,
    IsolationMode,
    IsolationUnavailableError,
    select_backend,
    verify_witness,
)
from blindtrial.spec import (
    DomainKind,
    ExperimentContract,
    FailureClass,
    VerdictStatus,
    WitnessScript,
    assert_finite_mapping,
    hash_directory,
)


def test_contract_caps_disambiguated_rules_and_rejects_bad_tolerances() -> None:
    with pytest.raises(ValueError, match="capped at 5"):
        ExperimentContract(
            name="too_many_rules",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary="ridge",
            primary_metric="rmse",
            disambiguated_rules=("r1", "r2", "r3", "r4", "r5", "r6"),
        )
    with pytest.raises(ValueError, match="leakage_tolerance"):
        ExperimentContract(
            name="neg_tol",
            domain=DomainKind.ECONOMETRICS,
            methods_summary="did",
            primary_metric="ate",
            leakage_tolerance=-1e-3,
        )


def test_assert_finite_mapping_rejects_nan_inf_and_bool() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        assert_finite_mapping({"score": math.nan})
    with pytest.raises(ValueError, match="non-finite"):
        assert_finite_mapping({"score": math.inf})
    with pytest.raises(ValueError, match="finite number"):
        assert_finite_mapping({"flag": True})
    assert assert_finite_mapping({"rmse": 0.25, "count": 10}) == {"rmse": 0.25, "count": 10.0}


def test_strict_isolation_refuses_subprocess_clean() -> None:
    with pytest.raises(IsolationUnavailableError, match="strict_isolation=True"):
        select_backend(IsolationMode.SUBPROCESS_CLEAN, strict_isolation=True)


def test_deterministic_conviction_and_host_immutability(tmp_path: Path) -> None:
    target = tmp_path / "repo"
    target.mkdir()
    (target / "pipeline.py").write_text("VALUE = 1.5\n", encoding="utf-8")
    before_hash = hash_directory(target)

    witness = WitnessScript(
        name="prove_violation",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Checks target value and writes a stray temp file inside staged copy.",
        code=(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "target = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "(target / 'stray.txt').write_text('mutated', encoding='utf-8')\n"
            "ns = {}\n"
            "exec((target / 'pipeline.py').read_text(encoding='utf-8'), ns)\n"
            "print(json.dumps({'gap': float(ns['VALUE'])}))\n"
            f"sys.exit({CONVICT_EXIT_CODE})\n"
        ),
    )

    verdict = verify_witness(
        target,
        witness,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        double_replay=True,
    )

    assert verdict.status == VerdictStatus.CONVICT
    assert verdict.reproducible_double_replay is True
    assert verdict.network_isolated is False
    assert verdict.metrics == {"gap": 1.5}
    assert hash_directory(target) == before_hash
    assert not (target / "stray.txt").exists()


def test_flaky_nondeterministic_witness_is_refused_as_inconclusive(tmp_path: Path) -> None:
    target = tmp_path / "repo"
    target.mkdir()
    (target / "stub.py").write_text("x = 1\n", encoding="utf-8")

    witness = WitnessScript(
        name="flaky_time_witness",
        failure_class=FailureClass.NULL_SURVIVAL,
        description="Emits time-dependent metric so two replays disagree.",
        code=(
            "import json, sys, time\n"
            "print(json.dumps({'metric': float(time.time_ns())}))\n"
            f"sys.exit({CONVICT_EXIT_CODE})\n"
        ),
    )

    verdict = verify_witness(
        target,
        witness,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        double_replay=True,
    )
    assert verdict.status == VerdictStatus.INCONCLUSIVE
    assert verdict.reproducible_double_replay is False


def test_witness_emitting_nan_evidence_fails_loud_as_error(tmp_path: Path) -> None:
    target = tmp_path / "repo"
    target.mkdir()
    (target / "stub.py").write_text("x = 1\n", encoding="utf-8")

    witness = WitnessScript(
        name="nan_witness",
        failure_class=FailureClass.HOLDOUT_LEAKAGE,
        description="Attempts to convict with NaN metric.",
        code=(
            "import sys\n"
            "print('{\"delta\": NaN}')\n"
            f"sys.exit({CONVICT_EXIT_CODE})\n"
        ),
    )
    verdict = verify_witness(
        target,
        witness,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        double_replay=True,
    )
    assert verdict.status == VerdictStatus.ERROR
    assert "non-finite" in verdict.detail


def test_clean_pass_witness_returns_pass(tmp_path: Path) -> None:
    target = tmp_path / "repo"
    target.mkdir()
    (target / "stub.py").write_text("x = 0.0\n", encoding="utf-8")

    witness = WitnessScript(
        name="clean_check",
        failure_class=FailureClass.HOLDOUT_LEAKAGE,
        description="Verifies zero leakage.",
        code="import json, sys\nprint(json.dumps({'leak_delta': 0.0}))\nsys.exit(0)\n",
    )
    verdict = verify_witness(
        target,
        witness,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        double_replay=True,
    )
    assert verdict.status == VerdictStatus.PASS
    assert json.loads(json.dumps(verdict.metrics)) == {"leak_delta": 0.0}
