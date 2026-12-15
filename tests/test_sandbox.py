"""Tests for pure domain contracts, fail-loud numeric guards, and clean witness replay."""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from blindtrial.sandbox import (
    CONVICT_EXIT_CODE,
    IsolationMode,
    IsolationUnavailableError,
    _read_receipts,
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


def test_opaque_broker_blocks_source_reads_records_host_receipts_and_runs_multifile(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "multi_repo"
    repo.mkdir()
    (repo / "helpers.py").write_text(
        "SECRET_HELPER_TOKEN = 'NEVER_VISIBLE_TO_WITNESS'\n"
        "def compute(vals):\n"
        "    return sum(vals) * 2.0\n",
        encoding="utf-8",
    )
    (repo / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\nimport helpers\n"
        "SECRET_RUN_TOKEN = 'ALSO_HIDDEN'\n"
        "p = argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a = p.parse_args()\n"
        "rows = [float(r['x']) for r in csv.DictReader(Path(a.data).open())]\n"
        "Path(a.out).write_text(json.dumps({'val': helpers.compute(rows)}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (repo / "data.csv").write_text("x\n1.0\n2.0\n", encoding="utf-8")

    spy_witness = WitnessScript(
        name="opaque_spy",
        failure_class=FailureClass.FORMULA_OR_LAG,
        description="Attempts to read target source and executes target via CLI.",
        code=(
            "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
            "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "run_txt = (td / 'run.py').read_text(encoding='utf-8')\n"
            "leaked_run = 1.0 if 'ALSO_HIDDEN' in run_txt else 0.0\n"
            "leaked_helper = 1.0 if (td / 'helpers.py').exists() else 0.0\n"
            "with tempfile.TemporaryDirectory() as od:\n"
            "    op = Path(od) / 'out.json'\n"
            "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), "
            "'--data', str(td / 'data.csv'), '--out', str(op), '--seed', '0'], check=True)\n"
            "    m = json.loads(op.read_text(encoding='utf-8'))\n"
            "print(json.dumps({'leaked_run': leaked_run, 'leaked_helper': leaked_helper, "
            "'val': float(m['val'])}))\n"
            "sys.exit(42)\n"
        ),
    )
    v = verify_witness(
        repo,
        spy_witness,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        opaque_target=True,
        require_target_execution=True,
    )
    assert v.status == VerdictStatus.CONVICT
    assert v.metrics == {"leaked_run": 0.0, "leaked_helper": 0.0, "val": 6.0}
    assert v.target_invocations == 1
    assert v.distinct_input_hashes == 1

    bluff = WitnessScript(
        name="opaque_bluff",
        failure_class=FailureClass.FORMULA_OR_LAG,
        description="Bluffs without invoking target.",
        code="import json, sys\nprint(json.dumps({'x': 1.0}))\nsys.exit(42)\n",
    )
    v_bluff = verify_witness(
        repo,
        bluff,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        opaque_target=True,
    )
    assert v_bluff.status == VerdictStatus.ERROR
    assert "bluff_detected" in v_bluff.detail


def test_parallel_double_replay_speedup_and_timeout_receipt_validation(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "run.py").write_text("x = 1\n", encoding="utf-8")

    ok_w = WitnessScript(
        name="ok",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Quick pass.",
        code="import json, sys\nprint(json.dumps({'ok': 1.0}))\nsys.exit(0)\n",
    )
    for bad_t in (float("nan"), float("inf"), 0.0, -5.0, True):
        with pytest.raises(ValueError, match="timeout_seconds"):
            verify_witness(
                repo,
                ok_w,
                preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
                strict_isolation=False,
                timeout_seconds=bad_t,
            )

    bad_rcpt = tmp_path / "bad.jsonl"
    bad_rcpt.write_text('{"data_sha256": "abc"}\nnot-json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted receipt JSONL"):
        _read_receipts(bad_rcpt)

    slow_conv = WitnessScript(
        name="slow_conv",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Sleeps 0.25s then convicts.",
        code=(
            "import json, sys, time\ntime.sleep(0.25)\n"
            "print(json.dumps({'v': 3.5}))\nsys.exit(42)\n"
        ),
    )
    t_ser = time.monotonic()
    v_ser = verify_witness(
        repo,
        slow_conv,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        double_replay=True,
        parallel_double_replay=False,
    )
    dt_ser = time.monotonic() - t_ser

    t_par = time.monotonic()
    v_par = verify_witness(
        repo,
        slow_conv,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        double_replay=True,
        parallel_double_replay=True,
    )
    dt_par = time.monotonic() - t_par

    assert v_ser.status == VerdictStatus.CONVICT
    assert v_par.status == VerdictStatus.CONVICT
    assert v_par.reproducible_double_replay is True
    assert v_par.metrics == v_ser.metrics == {"v": 3.5}
    assert dt_ser / max(dt_par, 1e-6) >= 1.4


@pytest.mark.skipif(
    not probe_backend(IsolationMode.BWRAP),
    reason="bwrap --unshare-net unavailable inside nested sandbox",
)
def test_live_bwrap_opaque_broker_and_parallel_double_replay(tmp_path: Path) -> None:
    repo = tmp_path / "bwrap_opaque"
    repo.mkdir()
    (repo / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "SECRET_BWRAP = 'HIDDEN_INSIDE_HOST_BROKER'\n"
        "p = argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a = p.parse_args()\n"
        "s = sum(float(r['v']) for r in csv.DictReader(Path(a.data).open()))\n"
        "Path(a.out).write_text(json.dumps({'sum': s}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (repo / "data.csv").write_text("v\n2.5\n7.5\n", encoding="utf-8")
    w = WitnessScript(
        name="bwrap_opaque_test",
        failure_class=FailureClass.FORMULA_OR_LAG,
        description="Checks opaque bwrap socket broker.",
        code=(
            "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
            "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "leaked = 1.0 if 'HIDDEN_INSIDE_HOST_BROKER' in (td / 'run.py').read_text() else 0.0\n"
            "with tempfile.TemporaryDirectory() as od:\n"
            "    op = Path(od) / 'o.json'\n"
            "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), '--data', "
            "str(td / 'data.csv'), '--out', str(op), '--seed', '0'], check=True)\n"
            "    val = float(json.loads(op.read_text())['sum'])\n"
            "print(json.dumps({'leaked': leaked, 'val': val}))\n"
            "sys.exit(42)\n"
        ),
    )
    v = verify_witness(
        repo,
        w,
        preferred_backend=IsolationMode.BWRAP,
        strict_isolation=True,
        opaque_target=True,
        parallel_double_replay=True,
    )
    assert v.status == VerdictStatus.CONVICT
    assert v.network_isolated is True
    assert v.reproducible_double_replay is True
    assert v.metrics == {"leaked": 0.0, "val": 10.0}
    assert v.target_invocations == 1


@settings(max_examples=12, deadline=None)
@given(
    x=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    y=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    convict=st.booleans(),
)
def test_hypothesis_container_determinism_and_host_immutability(
    tmp_path_factory: pytest.TempPathFactory, x: float, y: float, convict: bool
) -> None:
    repo = tmp_path_factory.mktemp("hyp_repo")
    (repo / "run.py").write_text("z = 1\n", encoding="utf-8")
    exit_c = 42 if convict else 0
    w = WitnessScript(
        name="hyp_det",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Property test for deterministic replay.",
        code=(
            f"import json, sys\n"
            f"print(json.dumps({{'x': {x!r}, 'y': {y!r}}}))\n"
            f"sys.exit({exit_c})\n"
        ),
    )
    v = verify_witness(
        repo,
        w,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        double_replay=True,
        parallel_double_replay=True,
    )
    assert v.reproducible_double_replay is True
    assert v.status == (VerdictStatus.CONVICT if convict else VerdictStatus.PASS)
    assert math.isfinite(v.metrics["x"]) and math.isfinite(v.metrics["y"])
    assert v.metrics["x"] == float(x) and v.metrics["y"] == float(y)


def test_docker_digest_pin_validation_and_zero_nesting(tmp_path: Path) -> None:
    from blindtrial.sandbox import validate_docker_digest_pin

    pinned = f"python:3.12-slim@sha256:{'a' * 64}"
    assert validate_docker_digest_pin(pinned) == pinned
    with pytest.raises(ValueError, match="sha256"):
        validate_docker_digest_pin("python:3.12-slim")
    with pytest.raises(ValueError, match="sha256"):
        validate_docker_digest_pin("python@sha256:short")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "run.py").write_text("x = 1\n", encoding="utf-8")
    w = WitnessScript(
        name="noop",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Noop.",
        code='import json, sys\nprint(json.dumps({"ok": 1.0}))\nsys.exit(0)\n',
    )
    with pytest.raises(ValueError, match="sha256"):
        verify_witness(
            repo,
            w,
            preferred_backend=IsolationMode.DOCKER,
            strict_isolation=True,
            docker_image="python:3.12-slim",
            require_digest_pin=True,
        )
    # Zero-nesting: require_digest_pin=False on subprocess_clean succeeds with unpinned default
    v = verify_witness(
        repo,
        w,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_digest_pin=False,
    )
    assert v.status == VerdictStatus.PASS


def test_bwrap_extra_ro_binds_rejects_broad_roots_and_preserves_venv_symlink(
    tmp_path: Path,
) -> None:
    """Seat 1 P0 regression: /bin/python3 or ~/bin/python must never mount / or $HOME RO."""
    import sys

    from blindtrial.sandbox import _bwrap_extra_ro_binds, _bwrap_python_exec

    binds_bin = _bwrap_extra_ro_binds("/bin/python3")
    mounted_paths = [binds_bin[i + 1] for i in range(0, len(binds_bin), 3)]
    for forbidden in ("/", "/bin", "/usr", "/home", str(Path.home().resolve()), "/tmp"):
        assert forbidden not in mounted_paths

    # Fake ~/bin symlink pointing to /usr/bin/python3 must never mount $HOME
    home_bin_py = Path.home() / "bin" / "python"
    binds_home = _bwrap_extra_ro_binds(str(home_bin_py))
    mounted_home = [binds_home[i + 1] for i in range(0, len(binds_home), 3)]
    assert str(Path.home().resolve()) not in mounted_home
    assert "/" not in mounted_home

    # Genuine deep venv preserves symlink path in _bwrap_python_exec and mounts venv root cleanly
    venv_root = tmp_path / "deep" / "myvenv"
    (venv_root / "bin").mkdir(parents=True)
    (venv_root / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    py_link = venv_root / "bin" / "python"
    py_link.symlink_to(sys.executable)
    assert _bwrap_python_exec(str(py_link)) == str(py_link)
    binds_venv = _bwrap_extra_ro_binds(str(py_link))
    mounted_venv = [binds_venv[i + 1] for i in range(0, len(binds_venv), 3)]
    assert str(venv_root) in mounted_venv
    assert "/" not in mounted_venv


def test_v09_bwrap_blocks_home_local_root_allows_deep_uv_and_broker_receipt_zero_rc_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v0.9.0 Seat 1 hardening: ~/.local blocked as mount root, broker strips <frozen runpy>
    and refuses to count failed target runs as valid execution receipts."""
    from blindtrial.sandbox import _is_safe_extra_ro_bind, run_target_script_isolated

    fake_home = (tmp_path / "fake_home").resolve()
    for rel_sub in (".local/share/uv/python", ".config", ".cache", ".ssh"):
        (fake_home / rel_sub).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    assert _is_safe_extra_ro_bind(fake_home / ".local") is False
    assert _is_safe_extra_ro_bind(fake_home / ".config") is False
    assert _is_safe_extra_ro_bind(fake_home / ".cache") is False
    assert _is_safe_extra_ro_bind(fake_home / ".ssh") is False
    assert _is_safe_extra_ro_bind(fake_home / ".local" / "share" / "uv" / "python") is True

    # Broker receipt only increments on rc==0, and strips <frozen runpy> boilerplate from stderr
    fail_repo = tmp_path / "fail_repo"
    fail_repo.mkdir()
    (fail_repo / "data.csv").write_text("x\n1.0\n", encoding="utf-8")
    (fail_repo / "run.py").write_text(
        "import sys\nraise ValueError('REAL_TARGET_EXCEPTION_MESSAGE')\n",
        encoding="utf-8",
    )
    probe_fail = WitnessScript(
        name="probe_fail_target",
        failure_class=FailureClass.FORMULA_OR_LAG,
        description="Invokes crashing target and captures stderr.",
        code=(
            "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
            "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "with tempfile.TemporaryDirectory() as od:\n"
            "    p = subprocess.run([sys.executable, '-I', str(td / 'run.py'), '--data', "
            "str(td / 'data.csv'), '--out', str(Path(od)/'o.json'), '--seed', '0'], "
            "capture_output=True, text=True, check=False)\n"
            "    has_frozen = 1.0 if '<frozen runpy>' in p.stderr else 0.0\n"
            "    has_real = 1.0 if 'REAL_TARGET_EXCEPTION_MESSAGE' in p.stderr else 0.0\n"
            "print(json.dumps({'has_frozen': has_frozen, 'has_real': has_real, "
            "'rc': float(p.returncode)}))\n"
            "sys.exit(42)\n"
        ),
    )
    v_fail = verify_witness(
        fail_repo,
        probe_fail,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        opaque_target=True,
        require_target_execution=True,
    )
    # Because target failed (rc != 0), broker receipt stays 0 -> bluff_detected!
    assert v_fail.status == VerdictStatus.ERROR
    assert v_fail.target_invocations == 0

    # When witness exits 0 (PASS), verify stderr stripped <frozen runpy> and kept real message
    probe_inspect = WitnessScript(
        name="probe_inspect_stderr",
        failure_class=FailureClass.FORMULA_OR_LAG,
        description="Inspects broker stderr cleanliness.",
        code=probe_fail.code.replace("sys.exit(42)", "sys.exit(0)"),
    )
    v_insp = verify_witness(
        fail_repo,
        probe_inspect,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        opaque_target=True,
        require_target_execution=False,
    )
    assert v_insp.status == VerdictStatus.PASS
    assert v_insp.metrics["has_frozen"] == 0.0
    assert v_insp.metrics["has_real"] == 1.0
    assert v_insp.target_invocations == 0

    # run_target_script_isolated executes target cleanly inside isolated workspace
    ok_repo = tmp_path / "ok_iso"
    ok_repo.mkdir()
    (ok_repo / "data.csv").write_text("x\n2.5\n", encoding="utf-8")
    (ok_repo / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser(); ap.add_argument('--data'); ap.add_argument('--out');"
        "ap.add_argument('--seed', default='0'); a = ap.parse_args()\n"
        "s = sum(float(r['x']) for r in csv.DictReader(Path(a.data).open()))\n"
        "Path(a.out).write_text(json.dumps({'score': s * 2.0}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    m_sub = run_target_script_isolated(
        ok_repo,
        "run.py",
        "data.csv",
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert m_sub == {"score": 5.0}


@pytest.mark.skipif(
    not probe_backend(IsolationMode.BWRAP),
    reason="bwrap --unshare-net unavailable inside nested sandbox",
)
def test_live_bwrap_run_target_script_isolated_blocks_network(tmp_path: Path) -> None:
    from blindtrial.sandbox import run_target_script_isolated

    repo = tmp_path / "iso_net"
    repo.mkdir()
    (repo / "data.csv").write_text("x\n3.0\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json, socket\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser(); ap.add_argument('--data'); ap.add_argument('--out');"
        "ap.add_argument('--seed', default='0'); a = ap.parse_args()\n"
        "blocked = 0.0\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 80), timeout=0.5)\n"
        "except OSError:\n"
        "    blocked = 1.0\n"
        "Path(a.out).write_text(json.dumps({'net_blocked': blocked}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    m = run_target_script_isolated(
        repo, "run.py", "data.csv", preferred_backend=IsolationMode.BWRAP, strict_isolation=True
    )
    assert m == {"net_blocked": 1.0}


def test_v09_post_audit_sandbox_depth4_block_clean_copy_and_docker_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from blindtrial.sandbox import _is_safe_extra_ro_bind, run_target_script_isolated

    # 1. Depth-4+ paths under ~/.local/share/<non-uv>/... MUST be rejected
    fake_home = tmp_path / "home"
    bad_deep = fake_home / ".local" / "share" / "keyrings" / "default"
    bad_deep.mkdir(parents=True)
    good_uv = fake_home / ".local" / "share" / "uv" / "python" / "cpython-3.12"
    good_uv.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    assert _is_safe_extra_ro_bind(bad_deep) is False
    assert _is_safe_extra_ro_bind(good_uv) is True

    # 2. run_target_script_isolated excludes .git / __pycache__ via _copy_repo_clean
    repo = tmp_path / "dirty_meta_repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "junk.pyc").write_bytes(b"00")
    (repo / "data.csv").write_text("x\n1.0\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser(); ap.add_argument('--data'); ap.add_argument('--out');"
        "ap.add_argument('--seed', default='0'); a = ap.parse_args()\n"
        "root = Path(__file__).resolve().parent\n"
        "has_git = 1.0 if (root / '.git').exists() else 0.0\n"
        "has_pyc = 1.0 if (root / '__pycache__').exists() else 0.0\n"
        "Path(a.out).write_text(json.dumps({'has_git': has_git, 'has_pyc': has_pyc}))\n",
        encoding="utf-8",
    )
    m = run_target_script_isolated(
        repo,
        "run.py",
        "data.csv",
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert m == {"has_git": 0.0, "has_pyc": 0.0}

    # 3. Docker branch in run_target_script_isolated sets OMP/OPENBLAS/MKL_NUM_THREADS=1
    seen_cmd: list[str] = []

    def _fake_docker_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmd.extend(cmd)
        # Extract host io_dir from `-v <io_dir>:/work/io:rw` and write out.json
        for arg in cmd:
            if arg.endswith(":/work/io:rw"):
                io_host = Path(arg.split(":/work/io:rw", 1)[0])
                (io_host / "out.json").write_text('{"ok": 1.0}', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(
        "blindtrial.sandbox.select_backend", lambda *a, **kw: (IsolationMode.DOCKER, True)
    )
    monkeypatch.setattr("blindtrial.sandbox.subprocess.run", _fake_docker_run)
    m_doc = run_target_script_isolated(
        repo,
        "run.py",
        "data.csv",
        preferred_backend=IsolationMode.DOCKER,
        strict_isolation=True,
        docker_image="python:3.12-slim@sha256:" + "a" * 64,
        require_digest_pin=True,
    )
    assert m_doc == {"ok": 1.0}
    assert "OMP_NUM_THREADS=1" in seen_cmd
    assert "OPENBLAS_NUM_THREADS=1" in seen_cmd
    assert "MKL_NUM_THREADS=1" in seen_cmd
