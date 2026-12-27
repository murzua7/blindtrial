"""Cross-platform (macOS Seatbelt, Podman, Windows local & dir-IPC) tests for blindtrial."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from blindtrial.cli import main as cli_main
from blindtrial.sandbox import (
    CONVICT_EXIT_CODE,
    IsolationMode,
    IsolationUnavailableError,
    _build_seatbelt_profile,
    _clean_local_env,
    _escape_sbpl_path,
    clear_backend_probe_cache,
    parse_isolation_option,
    probe_backend,
    run_isolated_python_task,
    run_target_script_isolated,
    select_backend,
    verify_witness,
)
from blindtrial.spec import FailureClass, VerdictStatus, WitnessScript, hash_directory


def test_parse_isolation_option_covers_all_modes_and_legacy_flag() -> None:
    assert parse_isolation_option("auto") == (None, True)
    assert parse_isolation_option("auto", allow_subprocess_clean=True) == (
        IsolationMode.SUBPROCESS_CLEAN,
        False,
    )
    assert parse_isolation_option("local") == (IsolationMode.SUBPROCESS_CLEAN, False)
    assert parse_isolation_option("bwrap") == (IsolationMode.BWRAP, True)
    assert parse_isolation_option("seatbelt") == (IsolationMode.SEATBELT, True)
    assert parse_isolation_option("docker") == (IsolationMode.DOCKER, True)
    assert parse_isolation_option("podman") == (IsolationMode.PODMAN, True)
    with pytest.raises(ValueError, match="Unknown isolation mode"):
        parse_isolation_option("bogus")


def test_clean_local_env_preserves_windows_system_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
    monkeypatch.setenv("COMSPEC", r"C:\Windows\System32\cmd.exe")
    monkeypatch.setenv("TEMP", r"C:\Users\dev\AppData\Local\Temp")
    monkeypatch.setenv("PATH", r"C:\Python312;C:\Windows\System32")

    env = _clean_local_env({"CUSTOM_FLAG": "1"})
    assert env["SYSTEMROOT"] == r"C:\Windows"
    assert env["COMSPEC"] == r"C:\Windows\System32\cmd.exe"
    assert env["TEMP"] == r"C:\Users\dev\AppData\Local\Temp"
    assert env["PYTHONHASHSEED"] == "0"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["CUSTOM_FLAG"] == "1"


def test_seatbelt_profile_denies_network_and_host_writes_and_rejects_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    io_dir = tmp_path / "io_dir"
    io_dir.mkdir()
    profile = _build_seatbelt_profile([io_dir, io_dir])
    assert "(version 1)" in profile
    assert "(deny network*)" in profile
    assert "(deny file-write*)" in profile
    assert '(allow file-write* (literal "/dev/null"))' in profile
    escaped = _escape_sbpl_path(io_dir)
    assert profile.count(f'(allow file-write* (subpath "{escaped}"))') == 1

    # Verify quote escaping without creating Windows-forbidden quote characters on disk
    monkeypatch.setattr(Path, "resolve", lambda self: self)
    assert '\\"quoted\\"' in _escape_sbpl_path(Path('/tmp/io "quoted"'))

    with pytest.raises(ValueError, match="control character"):
        _escape_sbpl_path(Path("/tmp/bad\nline"))


def test_select_backend_priority_supports_seatbelt_and_podman(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_backend_probe_cache()
    # macOS host: no bwrap, native seatbelt works -> auto selects SEATBELT (network_isolated=True)
    monkeypatch.setattr(
        "blindtrial.sandbox.probe_backend",
        lambda mode, python_bin=sys.executable: mode == IsolationMode.SEATBELT,
    )
    assert select_backend(strict_isolation=True) == (IsolationMode.SEATBELT, True)

    # Windows/macOS host with Podman only -> auto selects PODMAN with network_isolated=True
    monkeypatch.setattr(
        "blindtrial.sandbox.probe_backend",
        lambda mode, python_bin=sys.executable: mode == IsolationMode.PODMAN,
    )
    assert select_backend(strict_isolation=True) == (IsolationMode.PODMAN, True)

    # Host with neither bwrap/seatbelt/docker/podman fails loud under strict_isolation=True
    monkeypatch.setattr(
        "blindtrial.sandbox.probe_backend",
        lambda mode, python_bin=sys.executable: mode == IsolationMode.SUBPROCESS_CLEAN,
    )
    with pytest.raises(IsolationUnavailableError, match="Windows/macOS"):
        select_backend(strict_isolation=True)
    assert select_backend(strict_isolation=False) == (IsolationMode.SUBPROCESS_CLEAN, False)


def test_probe_seatbelt_refuses_non_darwin(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_backend_probe_cache()
    monkeypatch.setattr(sys, "platform", "linux")
    assert probe_backend(IsolationMode.SEATBELT) is False
    clear_backend_probe_cache()


def test_dir_ipc_opaque_broker_runs_end_to_end_without_unix_sockets(tmp_path: Path) -> None:
    """Verify directory-IPC opaque broker (used on Windows, macOS Seatbelt, and Docker/Podman)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "data.csv").write_text("x\n1.0\n2.0\n", encoding="utf-8")
    (repo / "secret_helper.py").write_text("SECRET_TOKEN = 'NEVER_VISIBLE'\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json\n"
        "from pathlib import Path\n"
        "import secret_helper\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--data', required=True)\n"
        "p.add_argument('--out', required=True)\n"
        "p.add_argument('--seed', default='0')\n"
        "a = p.parse_args()\n"
        "vals = [float(x) for x in Path(a.data).read_text().splitlines()[1:] if x.strip()]\n"
        "Path(a.out).write_text(json.dumps({'mean': sum(vals)/len(vals), 'len': len(vals)}))\n",
        encoding="utf-8",
    )
    before = hash_directory(repo)

    # Witness confirms target source is opaque AND calls the broker with two distinct inputs
    witness = WitnessScript(
        name="dir_ipc_opaque_convict",
        failure_class=FailureClass.HOLDOUT_LEAKAGE,
        description="Calls opaque target twice via directory IPC and verifies source opacity.",
        code=(
            "import json, os, subprocess, sys, tempfile\n"
            "from pathlib import Path\n"
            "tdir = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "assert os.environ.get('BLINDTRIAL_BROKER_DIR'), 'expected dir IPC'\n"
            "assert not (tdir / 'secret_helper.py').exists(), 'source leaked!'\n"
            "with tempfile.TemporaryDirectory() as td:\n"
            "    tdp = Path(td)\n"
            "    d1 = tdp / 'd1.csv'; d1.write_text('x\\n1.0\\n2.0\\n')\n"
            "    d2 = tdp / 'd2.csv'; d2.write_text('x\\n1.0\\n10.0\\n')\n"
            "    o1 = tdp / 'o1.json'; o2 = tdp / 'o2.json'\n"
            "    subprocess.run([sys.executable, str(tdir / 'run.py'), '--data', str(d1), "
            "'--out', str(o1), '--seed', '0'], check=True)\n"
            "    subprocess.run([sys.executable, str(tdir / 'run.py'), '--data', str(d2), "
            "'--out', str(o2), '--seed', '0'], check=True)\n"
            "    m1 = json.loads(o1.read_text()); m2 = json.loads(o2.read_text())\n"
            "print(json.dumps({'delta': float(m2['mean'] - m1['mean'])}))\n"
            f"sys.exit({CONVICT_EXIT_CODE})\n"
        ),
    )

    verdict = verify_witness(
        repo,
        witness,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        opaque_target=True,
        require_target_execution=True,
        double_replay=True,
    )
    assert verdict.status == VerdictStatus.CONVICT
    assert verdict.reproducible_double_replay is True
    assert verdict.target_invocations == 2
    assert verdict.distinct_input_hashes == 2
    assert verdict.metrics == {"delta": 4.0}
    assert hash_directory(repo) == before


def test_seatbelt_and_podman_command_construction_and_digest_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "data.csv").write_text("x\n1\n", encoding="utf-8")
    (repo / "run.py").write_text("print('hi')\n", encoding="utf-8")
    task_script = tmp_path / "task.py"
    task_script.write_text("print('ok')\n", encoding="utf-8")
    io_dir = tmp_path / "io"
    io_dir.mkdir()

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        # Write fake out.json when run_target_script_isolated invokes target
        for idx, tok in enumerate(cmd):
            if tok == "--out" and idx + 1 < len(cmd):
                out_p = Path(cmd[idx + 1])
                if out_p.parent.exists():
                    out_p.write_text(json.dumps({"score": 0.9}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": 1.0}\n', stderr="")

    monkeypatch.setattr("blindtrial.sandbox.probe_backend", lambda mode, python_bin="": True)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    # 1. Seatbelt execution via verify_witness, run_target_script_isolated, run_isolated_python_task
    w = WitnessScript(
        name="sb_ok",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="pass",
        code="print('{\"ok\": 1.0}')\n",
    )
    v_sb = verify_witness(
        repo,
        w,
        preferred_backend=IsolationMode.SEATBELT,
        strict_isolation=True,
        double_replay=False,
    )
    assert v_sb.status == VerdictStatus.PASS
    assert v_sb.backend == "seatbelt"
    assert v_sb.network_isolated is True
    assert seen_cmds[-1][0] == "sandbox-exec"
    assert "(deny network*)" in seen_cmds[-1][2]

    m_sb = run_target_script_isolated(
        repo, "run.py", "data.csv", preferred_backend=IsolationMode.SEATBELT, strict_isolation=True
    )
    assert m_sb == {"score": 0.9}
    assert seen_cmds[-1][0] == "sandbox-exec"

    t_sb = run_isolated_python_task(
        task_script, io_dir=io_dir, preferred_backend=IsolationMode.SEATBELT, strict_isolation=True
    )
    assert t_sb.exit_code == 0
    assert seen_cmds[-1][0] == "sandbox-exec"

    # 2. Podman execution + require_digest_pin enforcement
    with pytest.raises(ValueError, match="not pinned"):
        verify_witness(
            repo,
            w,
            preferred_backend=IsolationMode.PODMAN,
            strict_isolation=True,
            docker_image="python:3.12-slim",
            require_digest_pin=True,
        )

    v_pm = verify_witness(
        repo,
        w,
        preferred_backend=IsolationMode.PODMAN,
        strict_isolation=True,
        double_replay=False,
        docker_image="python:3.12-slim@sha256:" + "a" * 64,
        require_digest_pin=True,
    )
    assert v_pm.status == VerdictStatus.PASS
    assert v_pm.backend == "podman"
    assert v_pm.network_isolated is True
    assert seen_cmds[-1][:4] == ["podman", "run", "--rm", "--network=none"]


def test_cli_isolation_local_works_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "win_mac_repo"
    repo.mkdir()
    (repo / "data.csv").write_text("x,y\n1,2\n3,4\n5,6\n7,8\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--data', required=True)\n"
        "p.add_argument('--out', required=True)\n"
        "p.add_argument('--seed', default='0')\n"
        "a = p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'accuracy': 0.85}), encoding='utf-8')\n",
        encoding="utf-8",
    )

    rc_init = cli_main(["init", str(repo), "--isolation", "local"])
    assert rc_init == 0
    _ = capsys.readouterr()

    rc_doc = cli_main(["doctor", str(repo), "--isolation", "local", "--json"])
    assert rc_doc == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert doc_payload["healthy"] is True
    assert doc_payload["selected_backend"] == "subprocess_clean"
    assert doc_payload["strict_isolation"] is False

    rc_aud = cli_main(["audit", str(repo), "--mode", "fast", "--isolation", "local", "--json"])
    assert rc_aud == 0
    audit_payload = json.loads(capsys.readouterr().out)
    assert audit_payload["overall_status"] == "pass"
    assert audit_payload["backend"] == "subprocess_clean"
    assert audit_payload["network_isolated"] is False
