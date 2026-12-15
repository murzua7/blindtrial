"""Tests for exact Clopper-Pearson bounds, silent-fault verification, and meta-calibration."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from blindtrial.sandbox import IsolationMode
from blindtrial.semantic_faults import (
    FaultFamily,
    SilentFaultCase,
    calibrate_auditor,
    clopper_pearson_ci,
    verify_silent_fault,
    verify_witness_discriminates,
)
from blindtrial.spec import FailureClass, VerdictStatus, WitnessScript


def test_clopper_pearson_exact_edge_and_interior_bounds() -> None:
    lo0, hi0 = clopper_pearson_ci(0, 10, alpha=0.05)
    assert lo0 == 0.0
    assert hi0 == pytest.approx(1.0 - 0.025 ** (1.0 / 10.0), abs=1e-6)

    lo1, hi1 = clopper_pearson_ci(10, 10, alpha=0.05)
    assert hi1 == 1.0
    assert lo1 == pytest.approx(0.025 ** (1.0 / 10.0), abs=1e-6)

    # 7/10 exact 95% Clopper-Pearson interval is [0.3475, 0.9333]
    lo7, hi7 = clopper_pearson_ci(7, 10, alpha=0.05)
    assert lo7 == pytest.approx(0.347547, abs=1e-4)
    assert hi7 == pytest.approx(0.933261, abs=1e-4)

    with pytest.raises(ValueError):
        clopper_pearson_ci(0, 0)
    with pytest.raises(ValueError):
        clopper_pearson_ci(11, 10)


def _make_stub_repo(path: Path, body: str) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "data.csv").write_text("x\n1\n", encoding="utf-8")
    (path / "run.py").write_text(body, encoding="utf-8")
    return path


def test_verify_silent_fault_rejects_crashing_and_dead_mutants(tmp_path: Path) -> None:
    clean = _make_stub_repo(
        tmp_path / "clean",
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'est': 1.0}))\n",
    )
    crashing = _make_stub_repo(tmp_path / "crash", "raise RuntimeError('boom')\n")
    dead = _make_stub_repo(
        tmp_path / "dead",
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'est': 1.0}))\n",
    )
    silent = _make_stub_repo(
        tmp_path / "silent",
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'est': 1.42}))\n",
    )

    crash_res = verify_silent_fault(
        SilentFaultCase(
            "c", FaultFamily.FORMULA_OR_LAG, clean, crashing, "run.py", "data.csv", "est"
        )
    )
    assert crash_res.is_valid_silent_fault is False
    assert "crashed" in crash_res.detail

    dead_res = verify_silent_fault(
        SilentFaultCase("d", FaultFamily.FORMULA_OR_LAG, clean, dead, "run.py", "data.csv", "est")
    )
    assert dead_res.is_valid_silent_fault is False
    assert "Equivalent/dead" in dead_res.detail

    ok_res = verify_silent_fault(
        SilentFaultCase("s", FaultFamily.FORMULA_OR_LAG, clean, silent, "run.py", "data.csv", "est")
    )
    assert ok_res.is_valid_silent_fault is True
    assert ok_res.abs_shift == pytest.approx(0.42)


def test_calibrate_auditor_exposes_rubber_stamp_versus_real_auditor(tmp_path: Path) -> None:
    clean = _make_stub_repo(
        tmp_path / "clean",
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'est': 1.0}))\n",
    )
    f1 = _make_stub_repo(
        tmp_path / "f1",
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'est': 2.0}))\n",
    )
    f2 = _make_stub_repo(
        tmp_path / "f2",
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'est': 0.1}))\n",
    )
    cases = (
        SilentFaultCase("leak", FaultFamily.DATA_LEAKAGE, clean, f1, "run.py", "data.csv", "est"),
        SilentFaultCase("lag", FaultFamily.FORMULA_OR_LAG, clean, f2, "run.py", "data.csv", "est"),
    )

    rubber_stamp = calibrate_auditor(
        "rubber_stamp", lambda _p: VerdictStatus.PASS, cases, clean_repos=(clean,)
    )
    assert rubber_stamp.kill_rate == 0.0
    assert rubber_stamp.underpowered_warning is True

    real = calibrate_auditor(
        "detector",
        lambda p: VerdictStatus.CONVICT if p.name in {"f1", "f2"} else VerdictStatus.PASS,
        cases,
        clean_repos=(clean,),
    )
    assert real.kill_rate == 1.0
    assert real.false_positive_rate == 0.0
    assert real.ci_high == 1.0
    assert real.ci_low < 0.25  # small n=2 properly exposes huge uncertainty!

    with pytest.raises(RuntimeError, match="returned ERROR"):
        calibrate_auditor("broken_runner", lambda _p: VerdictStatus.ERROR, cases)
    with pytest.raises(RuntimeError, match="returned INCONCLUSIVE"):
        calibrate_auditor("flaky_runner", lambda _p: VerdictStatus.INCONCLUSIVE, cases)

    # Full FPR CI, per-family CI, and None false_positive_rate when clean_repos is empty
    assert real.fpr_ci_low == 0.0
    assert real.fpr_ci_high is not None and real.fpr_ci_high > 0.9
    assert real.per_family_counts == {"data_leakage": (1, 1), "formula_or_lag": (1, 1)}
    assert "data_leakage" in real.per_family_ci
    no_clean = calibrate_auditor("det_noclean", lambda _p: VerdictStatus.CONVICT, cases)
    assert no_clean.false_positive_rate is None
    assert no_clean.fpr_ci_low is None


def test_clopper_pearson_rejects_bool_and_verify_silent_fault_handles_missing_out(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError):
        clopper_pearson_ci(True, 3)
    with pytest.raises(TypeError):
        clopper_pearson_ci(1, True)

    clean = _make_stub_repo(
        tmp_path / "clean",
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'est': 1.0}))\n",
    )
    no_out = _make_stub_repo(tmp_path / "no_out", "pass\n")
    res = verify_silent_fault(
        SilentFaultCase(
            "no", FaultFamily.FORMULA_OR_LAG, clean, no_out, "run.py", "data.csv", "est"
        )
    )
    assert res.is_valid_silent_fault is False
    assert res.abs_shift is None

    # verify_witness_discriminates rejects a witness that convicts BOTH clean and buggy!
    buggy = _make_stub_repo(
        tmp_path / "bug",
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'est': 2.0}))\n",
    )
    always_42 = WitnessScript(
        "always42",
        FailureClass.IDENTITY_VIOLATION,
        "import json, sys\nprint(json.dumps({'x': 1.0}))\nsys.exit(42)\n",
        "Always convicts.",
    )
    disc, b_st, c_st = verify_witness_discriminates(
        clean,
        buggy,
        always_42,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert disc is False
    assert b_st == VerdictStatus.CONVICT
    assert c_st == VerdictStatus.CONVICT


@given(
    n=st.integers(min_value=1, max_value=40),
    frac=st.floats(min_value=0.0, max_value=1.0),
    alpha=st.sampled_from([0.01, 0.05, 0.10]),
)
def test_hypothesis_clopper_pearson_invariants(n: int, frac: float, alpha: float) -> None:
    k = min(n, max(0, int(round(frac * n))))
    lo, hi = clopper_pearson_ci(k, n, alpha=alpha)
    assert 0.0 <= lo <= k / n <= hi <= 1.0
    # Exact reflection symmetry: CI(n - k, n) == (1 - hi, 1 - lo)
    lo_r, hi_r = clopper_pearson_ci(n - k, n, alpha=alpha)
    assert lo_r == pytest.approx(1.0 - hi, abs=1e-6)
    assert hi_r == pytest.approx(1.0 - lo, abs=1e-6)
    # Monotonicity in k: incrementing k never lowers either bound
    if k < n:
        lo_next, hi_next = clopper_pearson_ci(k + 1, n, alpha=alpha)
        assert lo_next >= lo - 1e-9
        assert hi_next >= hi - 1e-9
    # Monotonicity in alpha: smaller alpha yields strictly wider or equal interval
    if alpha > 0.01:
        lo_wide, hi_wide = clopper_pearson_ci(k, n, alpha=0.01)
        assert lo_wide <= lo + 1e-9
        assert hi_wide >= hi - 1e-9


def test_verify_silent_fault_sandboxed_mode_and_live_bwrap(tmp_path: Path) -> None:
    from blindtrial.sandbox import probe_backend

    clean = _make_stub_repo(
        tmp_path / "clean_sb",
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'est': 1.0}))\n",
    )
    buggy = _make_stub_repo(
        tmp_path / "buggy_sb",
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'est': 1.75}))\n",
    )
    case = SilentFaultCase(
        "sb", FaultFamily.FORMULA_OR_LAG, clean, buggy, "run.py", "data.csv", "est"
    )
    res_sub = verify_silent_fault(
        case,
        sandboxed=True,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert res_sub.is_valid_silent_fault is True
    assert res_sub.abs_shift == pytest.approx(0.75)

    if probe_backend(IsolationMode.BWRAP):
        res_bw = verify_silent_fault(
            case,
            sandboxed=True,
            preferred_backend=IsolationMode.BWRAP,
            strict_isolation=True,
        )
        assert res_bw.is_valid_silent_fault is True
        assert res_bw.abs_shift == pytest.approx(0.75)
