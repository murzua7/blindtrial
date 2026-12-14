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
    clear_backend_probe_cache,
    get_backend_version,
    probe_backend,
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


def test_empty_stdout_exit42_is_refused_and_double_replay_false_sets_flag_false(
    tmp_path: Path,
) -> None:
    target = tmp_path / "repo"
    target.mkdir()
    (target / "run.py").write_text("x = 1\n", encoding="utf-8")

    empty_convict = WitnessScript(
        name="empty_convict",
        failure_class=FailureClass.HOLDOUT_LEAKAGE,
        description="Tries to convict with exit 42 and empty stdout.",
        code=f"import sys\nsys.exit({CONVICT_EXIT_CODE})\n",
    )
    v_empty = verify_witness(
        target,
        empty_convict,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert v_empty.status == VerdictStatus.ERROR
    assert "without emitting non-empty finite JSON" in v_empty.detail

    pass_w = WitnessScript(
        name="single_run",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Single replay check.",
        code="import json, sys\nprint(json.dumps({'ok': 1.0}))\nsys.exit(0)\n",
    )
    v_single = verify_witness(
        target,
        pass_w,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        double_replay=False,
    )
    assert v_single.status == VerdictStatus.PASS
    assert v_single.reproducible_double_replay is False


def test_require_target_execution_blocks_exit42_bluff_and_preserves_zero_nesting(
    tmp_path: Path,
) -> None:
    target = tmp_path / "repo"
    target.mkdir()
    (target / "data.csv").write_text("x\n1\n", encoding="utf-8")
    (target / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "p = argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a = p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'v': 1.0}), encoding='utf-8')\n",
        encoding="utf-8",
    )

    pure_bluff = WitnessScript(
        name="pure_bluff",
        failure_class=FailureClass.HOLDOUT_LEAKAGE,
        description="Claims leakage without ever running run.py.",
        code=(
            "import json, sys\nprint(json.dumps({'delta': 9.0}))\n"
            f"sys.exit({CONVICT_EXIT_CODE})\n"
        ),
    )
    # Zero-nesting: switch OFF (default) reproduces Round 0 behavior
    v_off = verify_witness(
        target,
        pure_bluff,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=False,
    )
    assert v_off.status == VerdictStatus.CONVICT

    # Switch ON: pure exit-42 bluff refused as ERROR (bluff_detected)
    v_on = verify_witness(
        target,
        pure_bluff,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert v_on.status == VerdictStatus.ERROR
    assert "bluff_detected" in v_on.detail
    assert v_on.target_invocations == 0

    # Single-input perturbation bluff (invokes run.py only on unmodified data.csv) is also refused
    single_input_bluff = WitnessScript(
        name="single_input_bluff",
        failure_class=FailureClass.HOLDOUT_LEAKAGE,
        description="Runs target once on unmodified data then exits 42.",
        code=(
            "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
            "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "with tempfile.TemporaryDirectory() as od:\n"
            "    op = Path(od) / 'o.json'\n"
            "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), "
            "'--data', str(td / 'data.csv'), '--out', str(op), '--seed', '0'], check=True)\n"
            "print(json.dumps({'delta': 1.0}))\n"
            f"sys.exit({CONVICT_EXIT_CODE})\n"
        ),
    )
    v_one = verify_witness(
        target,
        single_input_bluff,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert v_one.status == VerdictStatus.ERROR
    assert "distinct input datasets" in v_one.detail
    assert v_one.target_invocations == 1
    assert v_one.distinct_input_hashes == 1

    # Genuine 2-input perturbation succeeds under require_target_execution=True
    real_two_input = WitnessScript(
        name="real_two_input",
        failure_class=FailureClass.HOLDOUT_LEAKAGE,
        description="Runs target on original and perturbed CSV then exits 42.",
        code=(
            "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
            "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "with tempfile.TemporaryDirectory() as od:\n"
            "    p2 = Path(od) / 'd2.csv'\n"
            "    p2.write_text('x\\n999999\\n', encoding='utf-8')\n"
            "    for idx, dp in enumerate((td / 'data.csv', p2)):\n"
            "        op = Path(od) / f'o{idx}.json'\n"
            "        subprocess.run([sys.executable, '-I', str(td / 'run.py'), "
            "'--data', str(dp), '--out', str(op), '--seed', '0'], check=True)\n"
            "print(json.dumps({'delta': 1.0}))\n"
            f"sys.exit({CONVICT_EXIT_CODE})\n"
        ),
    )
    v_real = verify_witness(
        target,
        real_two_input,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert v_real.status == VerdictStatus.CONVICT
    assert v_real.target_invocations == 2
    assert v_real.distinct_input_hashes == 2


def test_stderr_tail_preserved_and_timeout_and_cache(tmp_path: Path) -> None:
    target = tmp_path / "repo"
    target.mkdir()
    (target / "run.py").write_text("x = 1\n", encoding="utf-8")

    deep_err = WitnessScript(
        name="deep_err",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Raises deep traceback.",
        code=(
            "def f(n):\n    if n == 0: raise KeyError('UNIQUE_TAIL_SENTINEL')\n"
            "    f(n-1)\nf(12)\n"
        ),
    )
    v_err = verify_witness(
        target,
        deep_err,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert v_err.status == VerdictStatus.ERROR
    assert "UNIQUE_TAIL_SENTINEL" in v_err.detail

    slow = WitnessScript(
        name="slow",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Sleeps beyond timeout.",
        code="import time\ntime.sleep(2.0)\n",
    )
    v_to = verify_witness(
        target,
        slow,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        timeout_seconds=0.2,
    )
    assert v_to.status == VerdictStatus.ERROR
    assert "timed out" in v_to.detail

    clear_backend_probe_cache()
    assert probe_backend(IsolationMode.SUBPROCESS_CLEAN) is True
    assert "subprocess_clean" in get_backend_version(IsolationMode.SUBPROCESS_CLEAN)


@pytest.mark.skipif(
    not probe_backend(IsolationMode.BWRAP),
    reason="bwrap --unshare-net unavailable inside nested sandbox",
)
def test_live_bwrap_readonly_target_network_blocked_and_devnull_works(tmp_path: Path) -> None:
    target = tmp_path / "repo"
    target.mkdir()
    (target / "run.py").write_text("x = 1\n", encoding="utf-8")

    check_w = WitnessScript(
        name="bwrap_hardening_check",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Verifies RO target mount, /dev/null support, and blocked network.",
        code=(
            "import json, os, socket, subprocess, sys\nfrom pathlib import Path\n"
            "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "ro_ok = 0.0\n"
            "try:\n"
            "    (td / 'mutated.txt').write_text('bad')\n"
            "except OSError:\n"
            "    ro_ok = 1.0\n"
            "subprocess.run([sys.executable, '-c', 'pass'], stdin=subprocess.DEVNULL, check=True)\n"
            "net_blocked = 0.0\n"
            "try:\n"
            "    socket.create_connection(('1.1.1.1', 80), timeout=0.5)\n"
            "except OSError:\n"
            "    net_blocked = 1.0\n"
            "print(json.dumps({'ro_ok': ro_ok, 'net_blocked': net_blocked}))\n"
            "sys.exit(0 if (ro_ok == 1.0 and net_blocked == 1.0) else 1)\n"
        ),
    )
    v = verify_witness(
        target, check_w, preferred_backend=IsolationMode.BWRAP, strict_isolation=True
    )
    assert v.status == VerdictStatus.PASS
    assert v.network_isolated is True
    assert v.metrics == {"ro_ok": 1.0, "net_blocked": 1.0}
