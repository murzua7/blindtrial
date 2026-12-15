"""Tests for H02 code-blind cross-paradigm differential oracle."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from blindtrial.auditors.client import ScriptedModelClient
from blindtrial.auditors.differential import run_differential_auditor
from blindtrial.benchmark.checking import materialize_checking_18
from blindtrial.benchmark.starter import materialize_starter_benchmark
from blindtrial.sandbox import IsolationMode
from blindtrial.spec import VerdictStatus


def test_h02_differential_withholds_source_and_convicts_formula_bug_missed_by_h03(
    tmp_path: Path,
) -> None:
    pairs = materialize_checking_18(tmp_path / "chk18")
    # Pick chk_econ_fault_formula_sign_flip (inverted Wald IV ratio cov(z,d)/cov(z,y))
    iv_pair = next(p for p in pairs if p.name == "chk_econ_fault_formula_sign_flip")

    sentinel = "# SECRET_H02_BARRIER_7744\n"
    run_py = iv_pair.buggy_repo / "run.py"
    run_py.write_text(sentinel + run_py.read_text(encoding="utf-8"), encoding="utf-8")

    # Minimal noiseless synthetic IV witness where exact beta_iv == 2.5
    diff_code = (
        "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
        "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
        "with tempfile.TemporaryDirectory() as wd:\n"
        "    dp = Path(wd) / 'syn.csv'\n"
        "    op = Path(wd) / 'out.json'\n"
        "    rows = ['z,d,y']\n"
        "    for z in (-2.0, -1.0, 1.0, 2.0):\n"
        "        d = 2.0 * z\n"
        "        y = 2.5 * d\n"
        "        rows.append(f'{z},{d},{y}')\n"
        "    dp.write_text('\\n'.join(rows) + '\\n', encoding='utf-8')\n"
        "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), '--data', str(dp), "
        "'--out', str(op), '--seed', '0'], check=True)\n"
        "    m = json.loads(op.read_text(encoding='utf-8'))\n"
        "    ref_val = 2.5\n"
        "    diff = abs(float(m['beta_iv']) - ref_val)\n"
        "    print(json.dumps({'target_val': float(m['beta_iv']), 'ref_val': ref_val, "
        "'abs_diff': diff}))\n"
        "    sys.exit(42 if diff > 1e-4 else 0)\n"
    )
    reply = json.dumps(
        {
            "action": "witness",
            "name": "diff_iv_noiseless",
            "failure_class": "formula_or_lag",
            "description": "Noiseless synthetic IV with exact beta_iv = 2.5.",
            "code": diff_code,
        }
    )

    client_bug = ScriptedModelClient([reply])
    out_bug = run_differential_auditor(
        iv_pair.buggy_repo,
        iv_pair.contract,
        client_bug,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert out_bug.status == VerdictStatus.CONVICT
    assert out_bug.convicting_verdict is not None
    assert out_bug.convicting_verdict.reproducible_double_replay is True
    assert "SECRET_H02_BARRIER_7744" not in client_bug.prompts[0][1]
    assert "cov_zd / cov_zy" not in client_bug.prompts[0][1]

    # Exact same differential witness PASSES clean IV twin!
    client_clean = ScriptedModelClient([reply, json.dumps({"action": "stop", "reason": "exact"})])
    out_clean = run_differential_auditor(
        iv_pair.clean_repo,
        iv_pair.contract,
        client_clean,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert out_clean.status == VerdictStatus.PASS


def test_differential_validates_max_turns_upfront(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    for bad in (0, -2, True):
        with pytest.raises(ValueError, match="max_turns"):
            run_differential_auditor(
                pairs[0].clean_repo,
                pairs[0].contract,
                ScriptedModelClient(['{"action": "stop", "reason": "ok"}']),
                max_turns=bad,
                preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
                strict_isolation=False,
            )


def test_differential_v08_prompt_includes_multiformat_and_explicit_seed_rules(
    tmp_path: Path,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    client = ScriptedModelClient(
        [
            json.dumps(
                {
                    "action": "witness",
                    "name": "diff_pass",
                    "failure_class": "formula_or_lag",
                    "description": "Checks clean baseline.",
                    "code": 'import json, sys\nprint(json.dumps({"diff": 0.0}))\nsys.exit(0)\n',
                }
            ),
            json.dumps({"action": "stop", "reason": "clean"}),
        ]
    )
    out = run_differential_auditor(
        pairs[0].clean_repo,
        pairs[0].contract,
        client,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v0.8",
    )
    assert out.status == VerdictStatus.PASS
    assert "REAL-WORLD MULTI-FORMAT & EXPLICIT-SEED DISCIPLINE (v0.8)" in client.prompts[0][0]
    assert "check=False" in client.prompts[0][0]
    assert "NEVER use Python `assert`" in client.prompts[0][0]


def test_differential_v09_prompt_uses_tail_stderr_and_micro_convention_tolerance(
    tmp_path: Path,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    client = ScriptedModelClient(
        [
            json.dumps(
                {
                    "action": "witness",
                    "name": "diff_v09_pass",
                    "failure_class": "formula_or_lag",
                    "description": "Checks clean baseline.",
                    "code": 'import json, sys\nprint(json.dumps({"diff": 0.0}))\nsys.exit(0)\n',
                }
            ),
            json.dumps({"action": "stop", "reason": "clean"}),
        ]
    )
    out = run_differential_auditor(
        pairs[0].clean_repo,
        pairs[0].contract,
        client,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v0.9",
    )
    assert out.status == VerdictStatus.PASS
    assert "p.stderr.strip()[-400:]" in client.prompts[0][0]
    assert "p.stderr.strip()[:300]" not in client.prompts[0][0]
    assert "NUMERICAL MICRO-CONVENTION DISCIPLINE (v0.9)" in client.prompts[0][0]
    assert "NEVER use Python `assert`" in client.prompts[0][0]

    # v0.9 must enforce min_probes_before_stop=1 (refuse premature Turn-1 stop!)
    c_stop = ScriptedModelClient(
        [
            json.dumps({"action": "stop", "reason": "premature"}),
            json.dumps(
                {
                    "action": "witness",
                    "name": "diff_v09_probe",
                    "failure_class": "formula_or_lag",
                    "description": "Runs one valid probe.",
                    "code": 'import json, sys\nprint(json.dumps({"diff": 0.0}))\nsys.exit(0)\n',
                }
            ),
            json.dumps({"action": "stop", "reason": "verified"}),
        ]
    )
    out_min = run_differential_auditor(
        pairs[0].clean_repo,
        pairs[0].contract,
        c_stop,
        max_turns=3,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v0.9",
    )
    assert out_min.status == VerdictStatus.PASS
    assert out_min.turns_used == 3
    assert any("refused premature stop" in h for h in out_min.history)
