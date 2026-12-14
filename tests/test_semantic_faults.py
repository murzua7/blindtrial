"""Tests for exact Clopper-Pearson bounds, silent-fault verification, and meta-calibration."""

from __future__ import annotations

from pathlib import Path

import pytest

from blindtrial.semantic_faults import (
    FaultFamily,
    SilentFaultCase,
    calibrate_auditor,
    clopper_pearson_ci,
    verify_silent_fault,
)
from blindtrial.spec import VerdictStatus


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
