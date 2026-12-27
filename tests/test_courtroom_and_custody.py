"""Tests for declarative forbidden_globs custody guards, replay-suite, and verify-cure."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from blindtrial.cli import main as cli_main
from blindtrial.config import load_project_config, render_project_config_toml
from blindtrial.courtroom import replay_witness_suite, verify_cure
from blindtrial.sandbox import CONVICT_EXIT_CODE, IsolationMode, verify_witness
from blindtrial.spec import FailureClass, VerdictStatus, WitnessScript


def test_forbidden_globs_exclude_sealed_files_and_block_escaping_symlinks(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "model.py").write_text("VALUE = 2.0\n", encoding="utf-8")
    sealed = repo / "holdout_sealed"
    sealed.mkdir()
    (sealed / "secret.csv").write_text("top_secret\n999\n", encoding="utf-8")
    (repo / "licensed.parquet").write_bytes(b"PRIVATE")

    # Witness asserts sealed/licensed files are completely absent inside the staged copy
    check_w = WitnessScript(
        name="check_custody",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Verify forbidden files are never staged.",
        code=(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "tdir = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "assert (tdir / 'model.py').is_file()\n"
            "assert not (tdir / 'holdout_sealed').exists()\n"
            "assert not (tdir / 'licensed.parquet').exists()\n"
            "print(json.dumps({'ok': 1.0}))\n"
            "sys.exit(0)\n"
        ),
    )
    verdict = verify_witness(
        repo,
        check_w,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        forbidden_globs=("holdout_sealed/**", "*.parquet"),
    )
    assert verdict.status == VerdictStatus.PASS

    # Symlink targeting a forbidden path must fail loud before staging completes
    sneaky = repo / "innocent_link.csv"
    try:
        sneaky.symlink_to(sealed / "secret.csv")
    except OSError:
        pytest.skip("Symlinks not permitted in this environment")
    with pytest.raises(ValueError, match="Custody violation"):
        verify_witness(
            repo,
            check_w,
            preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
            strict_isolation=False,
            forbidden_globs=("holdout_sealed/**",),
        )
    sneaky.unlink()

    # Symlink escaping outside the repository must also fail loud
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    escape = repo / "escape_link.txt"
    escape.symlink_to(outside)
    with pytest.raises(ValueError, match="points outside repository"):
        verify_witness(
            repo,
            check_w,
            preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
            strict_isolation=False,
            forbidden_globs=("holdout_sealed/**",),
        )


def test_config_roundtrips_target_forbidden_globs(tmp_path: Path) -> None:
    repo = tmp_path / "cfg_repo"
    repo.mkdir()
    (repo / "run.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "data.csv").write_text("x\n1\n", encoding="utf-8")
    toml_txt = (
        '[project]\n'
        'name = "custody_demo"\n'
        'domain = "econometrics"\n'
        'primary_metric = "ate"\n'
        'methods_summary = "Estimate average treatment effect on public split."\n\n'
        '[target]\n'
        'script = "run.py"\n'
        'data = "data.csv"\n'
        'forbidden_globs = ["holdout_sealed/**", "*.parquet"]\n'
    )
    (repo / "blindtrial.toml").write_text(toml_txt, encoding="utf-8")
    cfg = load_project_config(repo)
    assert cfg.target.forbidden_globs == ("holdout_sealed/**", "*.parquet")
    rendered = render_project_config_toml(cfg)
    assert 'forbidden_globs = ["holdout_sealed/**", "*.parquet"]' in rendered


def test_replay_suite_and_verify_cure_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    buggy = tmp_path / "before_repo"
    fixed = tmp_path / "after_repo"
    wdir = tmp_path / "witnesses"
    buggy.mkdir()
    fixed.mkdir()
    wdir.mkdir()

    # Buggy repo uses wrong denominator (N instead of N-1) and wrong sign
    (buggy / "stats_mod.py").write_text(
        "def sample_var(xs):\n"
        "    m = sum(xs) / len(xs)\n"
        "    return sum((x - m) ** 2 for x in xs) / len(xs)\n"
        "def signed_diff(a, b):\n"
        "    return b - a\n",
        encoding="utf-8",
    )
    # Fixed repo cures BOTH bugs
    (fixed / "stats_mod.py").write_text(
        "def sample_var(xs):\n"
        "    m = sum(xs) / len(xs)\n"
        "    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)\n"
        "def signed_diff(a, b):\n"
        "    return a - b\n",
        encoding="utf-8",
    )

    (wdir / "w1_var.py").write_text(
        "import json, os, sys\n"
        "sys.path.insert(0, os.environ['BLINDTRIAL_TARGET_DIR'])\n"
        "from stats_mod import sample_var\n"
        "got = sample_var([1.0, 2.0, 3.0])\n"
        "print(json.dumps({'got': float(got), 'expected': 1.0}))\n"
        f"sys.exit({CONVICT_EXIT_CODE} if abs(got - 1.0) > 1e-9 else 0)\n",
        encoding="utf-8",
    )
    (wdir / "w2_sign.py").write_text(
        "import json, os, sys\n"
        "sys.path.insert(0, os.environ['BLINDTRIAL_TARGET_DIR'])\n"
        "from stats_mod import signed_diff\n"
        "got = signed_diff(5.0, 2.0)\n"
        "print(json.dumps({'got': float(got), 'expected': 3.0}))\n"
        f"sys.exit({CONVICT_EXIT_CODE} if abs(got - 3.0) > 1e-9 else 0)\n",
        encoding="utf-8",
    )

    # 1. replay_witness_suite on buggy -> 2/2 CONVICT (exit 42 via CLI)
    suite = replay_witness_suite(
        buggy,
        [wdir],
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        max_workers=2,
    )
    assert suite.total_witnesses == 2
    assert suite.counts["convict"] == 2
    assert set(suite.convicted_names) == {"w1_var", "w2_sign"}

    rc_rs = cli_main(["replay-suite", str(buggy), str(wdir), "--isolation", "local"])
    assert rc_rs == CONVICT_EXIT_CODE
    _ = capsys.readouterr()

    # 2. verify_cure buggy -> fixed => cured=True (exit 0 via CLI)
    cert = verify_cure(
        buggy,
        fixed,
        [wdir],
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        max_workers=2,
    )
    assert cert.cured is True
    assert cert.before_convicted == 2
    assert cert.after_passed == 2
    assert len(cert.certificate_hash) == 64

    cert_out = tmp_path / "cure_cert.json"
    rc_vc = cli_main(
        [
            "verify-cure",
            str(buggy),
            str(fixed),
            str(wdir),
            "--isolation",
            "local",
            "--out",
            str(cert_out),
        ]
    )
    assert rc_vc == 0
    saved = json.loads(cert_out.read_text(encoding="utf-8"))
    assert saved["cured"] is True
    assert saved["before_convicted"] == 2
    assert saved["after_passed"] == 2

    # 3. verify_cure buggy -> buggy MUST fail loud (cured=False, exit 1)
    rc_fail = cli_main(["verify-cure", str(buggy), str(buggy), str(wdir), "--isolation", "local"])
    assert rc_fail == 1
    _ = os.fspath(cert_out)
