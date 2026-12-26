"""Regression tests for Round-2 BlindTrial self-audit fixes (R2-03..R2-15)."""

from __future__ import annotations

from pathlib import Path

import pytest

from blindtrial.adapter import prepare_staged_target
from blindtrial.audit import _self_contain_adapter_witness
from blindtrial.auditors.hunters import _collect_source_bundle
from blindtrial.auditors.runner import compute_cross_vendor_blindness
from blindtrial.cli import check_look_budget
from blindtrial.config import TargetSpec
from blindtrial.probes import build_seed_stability_witness
from blindtrial.sandbox import (
    IsolationMode,
    _validate_container_mount_dst,
    probe_backend,
    run_isolated_python_task,
    verify_witness,
)
from blindtrial.simulator_probes import (
    build_simulator_causal_tail_witness,
    build_simulator_conservation_witness,
    build_simulator_dt_and_restoration_witness,
)
from blindtrial.spec import (
    DomainKind,
    ExperimentContract,
    FailureClass,
    SimulatorTargetSpec,
    VerdictStatus,
    WitnessScript,
)


def _iso_kwargs() -> tuple[IsolationMode, bool]:
    if probe_backend(IsolationMode.BWRAP):
        return IsolationMode.BWRAP, True
    return IsolationMode.SUBPROCESS_CLEAN, False


def test_r2_03_non_opaque_receipt_wrapper_blocks_help_and_precreated_out(tmp_path: Path) -> None:
    """R2-03: --help (with or without pre-created --out) must yield 0 target receipts."""
    repo = tmp_path / "clean_repo"
    repo.mkdir()
    (repo / "data.csv").write_text("x\n1\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--data', required=True)\n"
        "p.add_argument('--out', required=True)\n"
        "p.add_argument('--seed', type=int, default=0)\n"
        "a = p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'score': 1.0}), encoding='utf-8')\n",
        encoding="utf-8",
    )

    bluff_no_out = (
        "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
        "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
        "with tempfile.TemporaryDirectory() as tmp:\n"
        "    f1 = Path(tmp) / 'a.csv'; f2 = Path(tmp) / 'b.csv'\n"
        "    f1.write_text('x\\n1\\n'); f2.write_text('x\\n2\\n')\n"
        "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), '--data', str(f1), "
        "'--help'], check=True, capture_output=True)\n"
        "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), '--data', str(f2), "
        "'--help'], check=True, capture_output=True)\n"
        "print(json.dumps({'bluffed': 1.0}))\nsys.exit(42)\n"
    )
    bluff_preout = (
        "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
        "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
        "with tempfile.TemporaryDirectory() as tmp:\n"
        "    f1 = Path(tmp) / 'a.csv'; f2 = Path(tmp) / 'b.csv'\n"
        "    o1 = Path(tmp) / 'o1.json'; o2 = Path(tmp) / 'o2.json'\n"
        "    f1.write_text('x\\n1\\n'); f2.write_text('x\\n2\\n')\n"
        "    o1.write_text('{}'); o2.write_text('{}')\n"
        "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), '--data', str(f1), "
        "'--out', str(o1), '--help'], check=True, capture_output=True)\n"
        "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), '--data', str(f2), "
        "'--out', str(o2), '--help'], check=True, capture_output=True)\n"
        "print(json.dumps({'bluffed': 1.0}))\nsys.exit(42)\n"
    )
    bluff_bare = (
        "import json, os, subprocess, sys\nfrom pathlib import Path\n"
        "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
        "subprocess.run([sys.executable, '-I', str(td / 'run.py'), '--help'], "
        "check=True, capture_output=True)\n"
        "print(json.dumps({'bluffed': 1.0}))\nsys.exit(42)\n"
    )

    mode, strict = _iso_kwargs()
    for name, fc, code in (
        ("bluff_no_out", FailureClass.HOLDOUT_LEAKAGE, bluff_no_out),
        ("bluff_preout", FailureClass.HOLDOUT_LEAKAGE, bluff_preout),
        ("bluff_bare", FailureClass.FORMULA_OR_LAG, bluff_bare),
    ):
        v = verify_witness(
            repo,
            WitnessScript(name=name, failure_class=fc, code=code, description="bluff"),
            preferred_backend=mode,
            strict_isolation=strict,
            double_replay=True,
            require_target_execution=True,
            opaque_target=False,
        )
        assert v.status == VerdictStatus.ERROR, f"{name}: {v.detail}"
        assert (v.target_invocations or 0) == 0


def test_r2_04_opaque_broker_blocks_dummy_extra_and_accepts_equals_flags(tmp_path: Path) -> None:
    """R2-04: dummy extra flags do not inflate distinct_input_hashes; --data=/--out=/--seed= ok."""
    repo = tmp_path / "ep_repo"
    repo.mkdir()
    (repo / "exp_mod.py").write_text(
        "def run_exp(data_path: str, seed: int = 0) -> dict[str, float]:\n"
        "    return {'score': 1.0}\n",
        encoding="utf-8",
    )
    (repo / "data.csv").write_text("x\n1\n", encoding="utf-8")
    eff_repo, eff_script, _ = prepare_staged_target(
        repo,
        TargetSpec(script=None, entrypoint="exp_mod:run_exp", data="data.csv"),
        tmp_path / "stage",
    )
    mode, strict = _iso_kwargs()

    bluff_dummy = (
        "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
        "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
        "data = td / 'data.csv'\n"
        "with tempfile.TemporaryDirectory() as tmp:\n"
        "    for idx, flag in enumerate(('--dummy-a', '--dummy-b')):\n"
        "        o = Path(tmp) / f'o{idx}.json'\n"
        "        r = subprocess.run([sys.executable, '-I', str(td / '_blindtrial_adapter.py'), "
        "'--data', str(data), '--out', str(o), '--seed', '0', flag], "
        "capture_output=True, text=True, check=False)\n"
        "        if r.returncode != 0: raise RuntimeError(r.stderr)\n"
        "print(json.dumps({'bluff': 1.0}))\nsys.exit(42)\n"
    )
    v_bluff = verify_witness(
        eff_repo,
        WitnessScript(
            name="bluff_extra",
            failure_class=FailureClass.HOLDOUT_LEAKAGE,
            code=bluff_dummy,
            description="bluff",
        ),
        preferred_backend=mode,
        strict_isolation=strict,
        double_replay=True,
        require_target_execution=True,
        opaque_target=True,
        target_script_relpath=eff_script,
    )
    assert v_bluff.status == VerdictStatus.ERROR
    assert v_bluff.distinct_input_hashes == 1

    equals_ok = (
        "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
        "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
        "data = td / 'data.csv'\n"
        "with tempfile.TemporaryDirectory() as tmp:\n"
        "    o = Path(tmp) / 'o.json'\n"
        "    r = subprocess.run([sys.executable, '-I', str(td / '_blindtrial_adapter.py'), "
        "f'--data={data}', f'--out={o}', '--seed=0'], "
        "capture_output=True, text=True, check=False)\n"
        "    if r.returncode != 0: raise RuntimeError(r.stderr)\n"
        "    m = json.loads(o.read_text(encoding='utf-8'))\n"
        "print(json.dumps(m))\nsys.exit(0)\n"
    )
    v_eq = verify_witness(
        eff_repo,
        WitnessScript(
            name="eq_ok",
            failure_class=FailureClass.IDENTITY_VIOLATION,
            code=equals_ok,
            description="equals flags",
        ),
        preferred_backend=mode,
        strict_isolation=strict,
        double_replay=True,
        require_target_execution=True,
        opaque_target=True,
        target_script_relpath=eff_script,
    )
    assert v_eq.status == VerdictStatus.PASS, v_eq.detail
    assert (v_eq.target_invocations or 0) == 1


def test_r2_05_container_mount_guard_blocks_reserved_and_system_subpaths(tmp_path: Path) -> None:
    """R2-05: reject overmounting /work/task.py, /work/target, /usr/bin, /etc/passwd, etc."""
    for bad in (
        "/work",
        "/work/task.py",
        "/work/target",
        "/work/target/run.py",
        "/work/witness.py",
        "/work/io",
        "/work/io/out.json",
        "/work/.bt_r_abc",
        "/usr/bin",
        "/etc/passwd",
        "/tmp/evil",
    ):
        with pytest.raises(ValueError, match="Unsafe container mount destination"):
            _validate_container_mount_dst(bad)

    # Safe custom subpaths under /work remain allowed
    assert _validate_container_mount_dst("/work/building") == "/work/building"
    assert _validate_container_mount_dst("/work/xla_cache") == "/work/xla_cache"

    legit = tmp_path / "legit.py"
    evil = tmp_path / "evil.py"
    io_dir = tmp_path / "io"
    io_dir.mkdir()
    legit.write_text("print('LEGIT')\n", encoding="utf-8")
    evil.write_text("print('HIJACKED')\n", encoding="utf-8")
    mode, strict = _iso_kwargs()
    with pytest.raises(ValueError, match="Unsafe container mount destination"):
        run_isolated_python_task(
            legit,
            io_dir=io_dir,
            ro_mounts={"/work/task.py": evil},
            preferred_backend=mode,
            strict_isolation=strict,
        )


def test_r2_08_self_contain_adapter_witness_preserves_docstring_and_future_import() -> None:
    """R2-08: bootstrap must be inserted AFTER leading docstring and from __future__ imports."""
    src = (
        '"""Witness with leading docstring."""\n'
        "from __future__ import annotations\n\n"
        "import os\nfrom pathlib import Path\n"
        "TARGET = Path(os.environ['BLINDTRIAL_TARGET_DIR']) / '_blindtrial_adapter.py'\n"
    )
    wrapped = _self_contain_adapter_witness(
        src, TargetSpec(script=None, entrypoint="pkg:run_exp", data="data.csv")
    )
    compile(wrapped, "<wrapped>", "exec")
    assert wrapped.index("from __future__ import annotations") < wrapped.index("_BT_ADAPTER_SRC")


def test_r2_09_check_look_budget_rejects_malformed_header_and_case_bypass(tmp_path: Path) -> None:
    """R2-09: malformed/non-tab ledger fails closed and round_name matching is case-insensitive."""
    bad = tmp_path / "bad.tsv"
    bad.write_text(
        "look_id,bank,round,tag\nL1,sealed_12,R1,blind\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Malformed look ledger header"):
        check_look_budget(bad, bank_name="sealed_12", round_name="R1", look_id="L2", tag="blind")

    good = tmp_path / "good.tsv"
    good.write_text(
        "look_id\tbank\tround\ttag\n"
        "L1\tchecking_18\tR1\tblind\n"
        "L2\tchecking_18\tR1\tsighted\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Per-round checking look cap"):
        check_look_budget(
            good, bank_name="checking_18", round_name="r1", look_id="L3", tag="sighted"
        )

    with pytest.raises(ValueError, match="tag must be"):
        check_look_budget(good, bank_name="checking_18", round_name="R2", look_id="L3", tag="other")


def test_r2_10_collect_source_bundle_ignores_external_symlinks(tmp_path: Path) -> None:
    """R2-10: external .py symlinks outside repo_dir must not crash _collect_source_bundle."""
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "run.py").write_text("print('ok')\n", encoding="utf-8")
    (repo / "ext_link.py").symlink_to(outside)

    bundle = _collect_source_bundle(repo, script_relpath="run.py")
    assert "run.py" in bundle
    assert "SECRET = 1" not in bundle


def test_r2_11_and_r2_15_simulator_probes_reject_truncation_booleans_and_work_opaque(
    tmp_path: Path,
) -> None:
    """R2-11/R2-15: simulator probes reject 1-step truncation/bools and pass under opaque_target."""
    mode, strict = _iso_kwargs()
    contract = ExperimentContract(
        name="sim_r2",
        domain=DomainKind.AGENT_BASED_MODEL,
        methods_summary="Toy 10-step conserving simulator.",
        primary_metric="y",
        numeric_tolerance=1e-6,
    )
    sim_target = SimulatorTargetSpec(
        script_relpath="run.py",
        data_relpath="data.json",
        t_cut=5,
        exogenous_keys=("shock",),
    )

    # R2-11: truncated / boolean-emitting broken simulator must NOT pass
    broken_repo = tmp_path / "broken_sim"
    broken_repo.mkdir()
    (broken_repo / "data.json").write_text('{"shock": [0.1]}\n', encoding="utf-8")
    (broken_repo / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "for f in ('--data', '--mode', '--config', '--out'): p.add_argument(f, required=True)\n"
        "p.add_argument('--seed', type=int, default=0)\n"
        "a = p.parse_args()\n"
        "if a.mode == 'baseline': out = {'observables': {'y': [1.0]*10}}\n"
        "elif a.mode == 'conservation': out = {'conserved_groups': {'c': "
        "{'stock_totals': [True, True], 'cumulative_boundary_flows': [False, False]}}}\n"
        "else: out = {'observables': {'y': [1.0]}}\n"
        "Path(a.out).write_text(json.dumps(out), encoding='utf-8')\n",
        encoding="utf-8",
    )
    for w in (
        build_simulator_causal_tail_witness(contract, sim_target),
        build_simulator_dt_and_restoration_witness(contract, sim_target),
        build_simulator_conservation_witness(contract, sim_target),
    ):
        v = verify_witness(
            broken_repo,
            w,
            preferred_backend=mode,
            strict_isolation=strict,
            double_replay=True,
        )
        assert v.status != VerdictStatus.PASS, f"{w.name} falsely passed broken simulator"

    # R2-15: clean simulator passes causal_tail under opaque_target=True + require_target_execution
    clean_repo = tmp_path / "clean_sim"
    clean_repo.mkdir()
    (clean_repo / "data.json").write_text('{"shock": [0.1]}\n', encoding="utf-8")
    (clean_repo / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "for f in ('--data', '--mode', '--config', '--out'): p.add_argument(f, required=True)\n"
        "p.add_argument('--seed', type=int, default=0)\n"
        "a = p.parse_args()\n"
        "cfg = json.loads(Path(a.config).read_text(encoding='utf-8'))\n"
        "ys = [float(i + 1) for i in range(10)]\n"
        "if a.mode == 'causal_tail':\n"
        "    for i in range(int(cfg['t_cut']), len(ys)):\n"
        "        ys[i] = ys[i] * float(cfg['scale_factor']) + float(cfg['additive_shift'])\n"
        "Path(a.out).write_text(json.dumps({'observables': {'y': ys}}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    v_op = verify_witness(
        clean_repo,
        build_simulator_causal_tail_witness(contract, sim_target),
        preferred_backend=mode,
        strict_isolation=strict,
        double_replay=True,
        require_target_execution=True,
        opaque_target=True,
    )
    assert v_op.status == VerdictStatus.PASS, v_op.detail
    assert (v_op.distinct_input_hashes or 0) == 2


def test_r2_13_and_r2_14_duplicate_seeds_and_cross_vendor_union_accounting() -> None:
    """R2-13/R2-14: reject duplicate/bool seeds; account for peer-invalid kills in union_kills."""
    contract = ExperimentContract(
        name="seed_dup",
        domain=DomainKind.AGENT_BASED_MODEL,
        methods_summary="Seed stability.",
        primary_metric="score",
        seed_stability_tolerance=0.25,
    )
    with pytest.raises(ValueError, match="distinct integers"):
        build_seed_stability_witness(
            contract, script_relpath="run.py", data_relpath="data.csv", seeds=(0, 0)
        )
    with pytest.raises(ValueError, match="not bool"):
        build_seed_stability_witness(
            contract, script_relpath="run.py", data_relpath="data.csv", seeds=(False, True)
        )

    rep_a = {
        "provider": "A",
        "model_name": "mA",
        "bank_name": "b",
        "arms": [
            {
                "arm_name": "H08",
                "error_count": 0,
                "verdicts": [
                    {"pair_name": "f1", "repo_name": "f1", "is_buggy": True, "status": "convict"},
                    {"pair_name": "f2", "repo_name": "f2", "is_buggy": True, "status": "pass"},
                ],
            }
        ],
    }
    rep_b = {
        "provider": "B",
        "model_name": "mB",
        "bank_name": "b",
        "arms": [
            {
                "arm_name": "H08",
                "error_count": 1,
                "verdicts": [
                    {"pair_name": "f1", "repo_name": "f1", "is_buggy": True, "status": "error"},
                    {"pair_name": "f2", "repo_name": "f2", "is_buggy": True, "status": "pass"},
                ],
            }
        ],
    }
    row = compute_cross_vendor_blindness(rep_a, rep_b)["arms"]["H08"]
    assert row["union_kills_valid"] == (
        row["joint_kills"] + len(row["only_vendor_a"]) + len(row["only_vendor_b"])
    )
    assert row["union_kills"] == (
        row["union_kills_valid"]
        + len(row["only_vendor_a_with_peer_invalid"])
        + len(row["only_vendor_b_with_peer_invalid"])
    )
    assert row["only_vendor_a_with_peer_invalid"] == ["f1"]
