"""Tests for multi-target `[[targets]]` suites in blindtrial.toml and audit_repository."""

from __future__ import annotations

from pathlib import Path

import pytest

from blindtrial.audit import audit_repository
from blindtrial.config import load_project_config, render_project_config_toml
from blindtrial.spec import VerdictStatus


def test_multitarget_toml_roundtrip_and_conflict_guards(tmp_path: Path) -> None:
    repo = tmp_path / "suite_repo"
    repo.mkdir()
    (repo / "m1.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "m2.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "d1.csv").write_text("x\n1\n", encoding="utf-8")
    (repo / "d2.csv").write_text("x\n2\n", encoding="utf-8")

    (repo / "blindtrial.toml").write_text(
        '[project]\n'
        'name = "multi_lib"\n'
        'domain = "machine_learning"\n'
        'primary_metric = "accuracy"\n'
        'methods_summary = "Evaluate two distinct estimators on separate clean datasets."\n\n'
        '[[targets]]\n'
        'name = "clf_a"\n'
        'script = "m1.py"\n'
        'data = "d1.csv"\n\n'
        '[[targets]]\n'
        'name = "clf_b"\n'
        'script = "m2.py"\n'
        'data = "d2.csv"\n',
        encoding="utf-8",
    )
    cfg = load_project_config(repo)
    assert len(cfg.all_targets) == 2
    assert cfg.all_targets[0].name == "clf_a"
    assert cfg.all_targets[1].name == "clf_b"
    rendered = render_project_config_toml(cfg)
    assert "[[targets]]" in rendered
    assert 'name = "clf_b"' in rendered

    # Specifying both [target] and [[targets]] must fail loud
    (repo / "blindtrial.toml").write_text(
        '[project]\nname = "bad"\ndomain = "machine_learning"\n'
        'primary_metric = "accuracy"\nmethods_summary = "Conflict test."\n'
        '[target]\nscript = "m1.py"\ndata = "d1.csv"\n'
        '[[targets]]\nname = "a"\nscript = "m1.py"\ndata = "d1.csv"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not both"):
        load_project_config(repo)


def test_multitarget_audit_catches_defect_in_second_target(tmp_path: Path) -> None:
    repo = tmp_path / "two_targets"
    repo.mkdir()
    (repo / "d.csv").write_text("x\n1.0\n2.0\n", encoding="utf-8")
    (repo / "good.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "p = argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a = p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'accuracy': 0.85}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    # Second target violates [0, 1] accuracy bound silently
    (repo / "bad.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "p = argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a = p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'accuracy': 1.42}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (repo / "blindtrial.toml").write_text(
        '[project]\n'
        'name = "two_module_suite"\n'
        'domain = "machine_learning"\n'
        'primary_metric = "accuracy"\n'
        'methods_summary = "Evaluate two classifiers whose accuracy must remain inside [0, 1]."\n\n'
        '[[targets]]\n'
        'name = "good_model"\n'
        'script = "good.py"\n'
        'data = "d.csv"\n\n'
        '[[targets]]\n'
        'name = "bad_model"\n'
        'script = "bad.py"\n'
        'data = "d.csv"\n\n'
        '[invariants]\n'
        'metric_bounds = [{ metric = "accuracy", min = 0.0, max = 1.0 }]\n',
        encoding="utf-8",
    )

    rep = audit_repository(repo, mode="fast", isolation="local")
    assert rep.overall_status == VerdictStatus.CONVICT
    assert "bad_model" in rep.summary
    names = [v.witness_name for v in rep.certificate.verdicts]
    assert any(n.startswith("good_model:") for n in names)
    assert any(n.startswith("bad_model:") for n in names)
