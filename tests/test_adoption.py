"""End-to-end tests for zero-friction researcher adoption: config, adapter, init, doctor, audit."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from blindtrial.audit import (
    audit_repository,
    detect_default_provider,
    diagnose_repository,
    scaffold_repository,
)
from blindtrial.auditors.client import ModelResponse
from blindtrial.cli import main as cli_main
from blindtrial.config import (
    ProjectConfig,
    TargetSpec,
    lint_project_config,
    load_project_config,
    render_project_config_toml,
)
from blindtrial.sandbox import CONVICT_EXIT_CODE, IsolationMode, probe_backend
from blindtrial.spec import DomainKind, ExperimentContract, VerdictStatus


def _make_python_script_repo(repo_dir: Path, *, buggy_bounds: bool = False) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "data.csv").write_text(
        "t,x,y\n1,0.2,0\n2,0.8,1\n3,0.1,0\n4,0.9,1\n5,0.3,0\n6,0.7,1\n",
        encoding="utf-8",
    )
    offset = "0.5" if buggy_bounds else "0.0"
    (repo_dir / "run.py").write_text(
        textwrap.dedent(
            f"""\
            import argparse, csv, json
            from pathlib import Path

            ap = argparse.ArgumentParser()
            ap.add_argument("--data", required=True)
            ap.add_argument("--out", required=True)
            ap.add_argument("--seed", type=int, default=0)
            a = ap.parse_args()
            rows = list(csv.DictReader(Path(a.data).open(encoding="utf-8")))
            correct = sum(
                1 for r in rows if (float(r["x"]) >= 0.5) == (int(float(r["y"])) == 1)
            )
            acc = correct / max(len(rows), 1) + {offset}
            prefix_mean = float(rows[0]["x"])
            Path(a.out).write_text(
                json.dumps({{"accuracy": acc, "prefix_mean": prefix_mean}}),
                encoding="utf-8",
            )
            """
        ),
        encoding="utf-8",
    )


def test_config_roundtrip_strict_validation_and_linter(tmp_path: Path) -> None:
    repo = tmp_path / "paper"
    _make_python_script_repo(repo)
    contract = ExperimentContract(
        name="demo_paper",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary=(
            "Threshold classifier at 0.5 reporting held-out accuracy and first-row prefix_mean."
        ),
        primary_metric="accuracy",
        is_row_order_invariant=True,
        prefix_invariant_metrics=("prefix_mean",),
        metric_bounds=(("accuracy", 0.0, 1.0),),
        disambiguated_rules=("Predictions >= 0.5 map to class 1.",),
    )
    cfg = ProjectConfig(
        contract=contract,
        target=TargetSpec(script="run.py", data="data.csv", seed=7),
    )
    toml_text = render_project_config_toml(cfg, observed_metrics={"accuracy": 1.0})
    (repo / "blindtrial.toml").write_text(toml_text, encoding="utf-8")

    loaded = load_project_config(repo)
    assert loaded.contract == contract
    assert loaded.target == cfg.target
    assert lint_project_config(repo, loaded) == ()

    # Unknown keys fail loud
    (repo / "bad.toml").write_text(
        toml_text + "\n[bogus_section]\nfoo = 1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unknown top-level section"):
        load_project_config(repo / "bad.toml")

    # Path traversal fails loud
    with pytest.raises(ValueError, match="safe relative path"):
        TargetSpec(script="../escape.py", data="data.csv")

    # Multiple target execution modes fail loud
    with pytest.raises(ValueError, match="exactly one"):
        TargetSpec(script="run.py", command=("sh", "run.sh"), data="data.csv")

    # Vague contract rules and conflicting invariants produce actionable warnings
    vague_cfg = ProjectConfig(
        contract=ExperimentContract(
            name="vague",
            domain=DomainKind.ECONOMETRICS,
            methods_summary="TODO short",
            primary_metric="accuracy",
            is_time_series=True,
            is_row_order_invariant=True,
            disambiguated_rules=("Compute it roughly in the standard way.",),
        ),
        target=TargetSpec(script="run.py", data="missing.csv"),
    )
    codes = {f.code for f in lint_project_config(repo, vague_cfg)}
    assert {
        "missing_data_file",
        "vague_methods_summary",
        "conflicting_time_series_invariance",
        "no_metric_bounds",
        "vague_disambiguated_rule",
    } <= codes


def test_cli_init_doctor_and_fast_audit_clean_and_buggy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_repo = tmp_path / "clean_paper"
    _make_python_script_repo(clean_repo, buggy_bounds=False)

    # 1. blindtrial init discovers run.py, data.csv, accuracy in [0, 1], and writes GitHub workflow
    rc_init = cli_main(
        [
            "init",
            str(clean_repo),
            "--github-action",
            "--allow-subprocess-clean",
            "--json",
        ]
    )
    assert rc_init == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["observed_metrics"]["accuracy"] == pytest.approx(1.0)
    assert (clean_repo / "blindtrial.toml").is_file()
    assert (clean_repo / ".github" / "workflows" / "blindtrial.yml").is_file()

    # 2. blindtrial doctor verifies healthy 2x baseline determinism
    rc_doc = cli_main(["doctor", str(clean_repo), "--allow-subprocess-clean", "--json"])
    assert rc_doc == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["healthy"] is True
    assert doc_out["baseline_deterministic"] is True

    # 3. blindtrial audit --mode fast passes on clean repo and emits JSON + balanced HTML
    cert_p = tmp_path / "cert.json"
    html_p = tmp_path / "report.html"
    rc_aud = cli_main(
        [
            "audit",
            str(clean_repo),
            "--mode",
            "fast",
            "--allow-subprocess-clean",
            "--out",
            str(cert_p),
            "--html-out",
            str(html_p),
        ]
    )
    assert rc_aud == 0
    capsys.readouterr()
    assert cert_p.is_file()
    html_txt = html_p.read_text(encoding="utf-8")
    assert "PASS" in html_txt
    assert "\u2014" not in html_txt

    # 4. Buggy repo violating [0, 1] accuracy bound gets convicted (exit 42) + saved witness
    buggy_repo = tmp_path / "buggy_paper"
    _make_python_script_repo(buggy_repo, buggy_bounds=True)
    (buggy_repo / "blindtrial.toml").write_text(
        (clean_repo / "blindtrial.toml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    wit_p = tmp_path / "failing_witness.py"
    rc_bug = cli_main(
        [
            "audit",
            str(buggy_repo),
            "--mode",
            "fast",
            "--allow-subprocess-clean",
            "--save-witness",
            str(wit_p),
        ]
    )
    assert rc_bug == CONVICT_EXIT_CODE
    capsys.readouterr()
    assert wit_p.is_file()

    # Replay saved witness directly via verify-witness
    rc_replay = cli_main(
        [
            "verify-witness",
            str(buggy_repo),
            str(wit_p),
            "--failure-class",
            "identity_violation",
            "--opaque-target",
            "--require-target-execution",
            "--allow-subprocess-clean",
        ]
    )
    assert rc_replay == CONVICT_EXIT_CODE


def test_python_entrypoint_and_env_microslice_adapter(tmp_path: Path) -> None:
    repo = tmp_path / "func_paper"
    repo.mkdir()
    (repo / "data.csv").write_text("x,y\n1.0,2.0\n3.0,4.0\n5.0,6.0\n7.0,8.0\n", encoding="utf-8")
    (repo / "my_eval.py").write_text(
        textwrap.dedent(
            """\
            import csv, os
            from pathlib import Path

            def run_experiment(data_path: str, seed: int = 0) -> dict[str, float]:
                rows = list(csv.DictReader(Path(data_path).open(encoding="utf-8")))
                scale = 1.0 if os.environ.get("FAST_AUDIT") == "1" else 999.0
                # Order-dependent bug if BUG_ORDER=1
                if os.environ.get("BUG_ORDER") == "1":
                    score = float(rows[0]["x"]) / 10.0
                else:
                    score = sum(float(r["x"]) for r in rows) / (len(rows) * 10.0)
                return {"score": score * scale}
            """
        ),
        encoding="utf-8",
    )

    clean_toml = textwrap.dedent(
        """\
        [project]
        name = "func_paper"
        domain = "machine_learning"
        primary_metric = "score"
        methods_summary = "Compute order-invariant scaled mean of column x divided by 10."

        [target]
        entrypoint = "my_eval:run_experiment"
        data = "data.csv"
        env = { FAST_AUDIT = "1", BUG_ORDER = "0" }

        [invariants]
        is_row_order_invariant = true
        metric_bounds = [{ metric = "score", min = 0.0, max = 1.0 }]
        """
    )
    (repo / "blindtrial.toml").write_text(clean_toml, encoding="utf-8")

    # Clean entrypoint passes doctor and audit without modifying repo working tree
    before_files = sorted(p.name for p in repo.iterdir())
    doc = diagnose_repository(repo, allow_subprocess_clean=True)
    assert doc.healthy is True
    assert doc.baseline_metrics["score"] == pytest.approx(0.4)

    rep_clean = audit_repository(repo, mode="fast", allow_subprocess_clean=True)
    assert rep_clean.overall_status == VerdictStatus.PASS
    assert sorted(p.name for p in repo.iterdir()) == before_files

    # Flip env to activate row-order bug -> H03 row-permutation probe convicts cleanly!
    (repo / "blindtrial.toml").write_text(
        clean_toml.replace('BUG_ORDER = "0"', 'BUG_ORDER = "1"'), encoding="utf-8"
    )
    rep_bug = audit_repository(repo, mode="fast", allow_subprocess_clean=True)
    assert rep_bug.overall_status == VerdictStatus.CONVICT
    assert rep_bug.failing_witness_name == "real_row_permutation_func_paper"


def test_non_python_shell_command_stdout_json_adapter(tmp_path: Path) -> None:
    repo = tmp_path / "shell_paper"
    repo.mkdir()
    (repo / "data.csv").write_text(
        "t,x\n1,0.1\n2,0.2\n3,0.3\n4,0.4\n5,0.5\n6,0.6\n7,0.7\n8,0.8\n",
        encoding="utf-8",
    )
    # Non-Python POSIX sh + awk target printing JSON to stdout (no --out file handling!)
    (repo / "run.sh").write_text(
        textwrap.dedent(
            """\
            #!/bin/sh
            set -eu
            DATA="$1"
            # Clean causal prefix metric = row 2 (first data row) value
            FIRST=$(awk -F, 'NR==2 {print $2}' "$DATA")
            LAST=$(awk -F, 'END {print $2}' "$DATA")
            if [ "${LEAK_FUTURE:-0}" = "1" ]; then
              printf '{"early_est": %s}\\n' "$LAST"
            else
              printf '{"early_est": %s}\\n' "$FIRST"
            fi
            """
        ),
        encoding="utf-8",
    )
    base_toml = textwrap.dedent(
        """\
        [project]
        name = "shell_paper"
        domain = "econometrics"
        primary_metric = "early_est"
        methods_summary = "Causal non-Python estimator reading early rows only."

        [target]
        command = ["sh", "run.sh", "{data}", "{seed}"]
        data = "data.csv"
        env = { LEAK_FUTURE = "0" }

        [invariants]
        is_time_series = true
        prefix_invariant_metrics = ["early_est"]
        """
    )
    (repo / "blindtrial.toml").write_text(base_toml, encoding="utf-8")

    rep_ok = audit_repository(repo, mode="fast", allow_subprocess_clean=True)
    assert rep_ok.overall_status == VerdictStatus.PASS

    # Turn on future-tail leakage -> H03 future-tail probe catches non-Python shell bug!
    (repo / "blindtrial.toml").write_text(
        base_toml.replace('LEAK_FUTURE = "0"', 'LEAK_FUTURE = "1"'), encoding="utf-8"
    )
    rep_leak = audit_repository(repo, mode="fast", allow_subprocess_clean=True)
    assert rep_leak.overall_status == VerdictStatus.CONVICT
    assert rep_leak.failing_witness_name == "future_tail_causality_shell_paper"


def test_doctor_detects_nondeterministic_baseline(tmp_path: Path) -> None:
    repo = tmp_path / "noisy"
    repo.mkdir()
    (repo / "data.csv").write_text("x\n1.0\n", encoding="utf-8")
    (repo / "run.py").write_text(
        textwrap.dedent(
            """\
            import argparse, json, time
            from pathlib import Path

            ap = argparse.ArgumentParser()
            ap.add_argument("--data", required=True)
            ap.add_argument("--out", required=True)
            ap.add_argument("--seed", type=int, default=0)
            a = ap.parse_args()
            Path(a.out).write_text(
                json.dumps({"score": float(time.perf_counter_ns() % 1000000)}),
                encoding="utf-8",
            )
            """
        ),
        encoding="utf-8",
    )
    (repo / "blindtrial.toml").write_text(
        textwrap.dedent(
            """\
            [project]
            name = "noisy"
            domain = "machine_learning"
            primary_metric = "score"
            methods_summary = "Intentionally non-deterministic clock-dependent score."

            [target]
            script = "run.py"
            data = "data.csv"
            """
        ),
        encoding="utf-8",
    )
    doc = diagnose_repository(repo, allow_subprocess_clean=True)
    assert doc.healthy is False
    assert doc.baseline_deterministic is False
    assert any(f.code == "baseline_nondeterministic" for f in doc.lint_findings)


class _StubPassClient:
    """Minimal mock ModelClient that executes 1 passing probe then stops cleanly."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        del system, temperature, max_tokens
        self.calls += 1
        if self.calls == 1:
            assert "ALREADY CLEARED BY DETERMINISTIC H03 PROBES" in user
            code = (
                "import json, os, subprocess, sys, tempfile\n"
                "from pathlib import Path\n"
                "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
                "with tempfile.TemporaryDirectory() as od:\n"
                "    out = Path(od) / 'o.json'\n"
                "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), "
                "'--data', str(td / 'data.csv'), '--out', str(out), '--seed', '0'], check=True)\n"
                "    m = json.loads(out.read_text(encoding='utf-8'))\n"
                "print(json.dumps({'ok': float(m['accuracy'])}))\n"
                "sys.exit(0)\n"
            )
            return ModelResponse(
                text=json.dumps(
                    {
                        "action": "witness",
                        "name": "smoke_check",
                        "failure_class": "formula_or_lag",
                        "description": "Verify clean execution.",
                        "code": code,
                    }
                ),
                model_name="stub-1",
                provider="stub",
                input_tokens=100,
                output_tokens=40,
            )
        return ModelResponse(
            text=json.dumps({"action": "stop", "reason": "All rules satisfied."}),
            model_name="stub-1",
            provider="stub",
            input_tokens=50,
            output_tokens=15,
        )


def test_standard_mode_chains_h03_context_into_h08_confirm_h10(tmp_path: Path) -> None:
    repo = tmp_path / "std_paper"
    _make_python_script_repo(repo, buggy_bounds=False)
    scaffold_repository(repo, allow_subprocess_clean=True)
    client = _StubPassClient()
    rep = audit_repository(
        repo,
        mode="standard",
        client=client,
        provider="stub",
        model="stub-1",
        max_turns=2,
        allow_subprocess_clean=True,
    )
    assert rep.overall_status == VerdictStatus.PASS
    assert rep.stages_run == ("H03_probes", "H08_confirm_H10")
    assert rep.input_tokens == 150
    assert rep.output_tokens == 55


def test_detect_default_provider_env_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert detect_default_provider() == ("openai", None)
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    assert detect_default_provider() == ("gemini", None)


@pytest.mark.skipif(
    not probe_backend(IsolationMode.BWRAP),
    reason="bwrap --unshare-net unavailable inside nested sandbox",
)
def test_live_bwrap_adoption_entrypoint_and_shell_command(tmp_path: Path) -> None:
    """Proves Python module:function and non-Python sh targets run inside live bwrap."""
    repo = tmp_path / "bwrap_shell"
    repo.mkdir()
    (repo / "data.csv").write_text("t,x\n1,0.2\n2,0.4\n3,0.6\n4,0.8\n", encoding="utf-8")
    (repo / "run.sh").write_text(
        "#!/bin/sh\nset -eu\nV=$(awk -F, 'NR==2 {print $2}' \"$1\")\n"
        "printf '{\"early\": %s}\\n' \"$V\"\n",
        encoding="utf-8",
    )
    (repo / "blindtrial.toml").write_text(
        textwrap.dedent(
            """\
            [project]
            name = "bwrap_shell"
            domain = "econometrics"
            primary_metric = "early"
            methods_summary = "Non-Python shell estimator checked inside strict Linux bubblewrap."

            [target]
            command = ["sh", "run.sh", "{data}"]
            data = "data.csv"

            [invariants]
            is_time_series = true
            prefix_invariant_metrics = ["early"]
            metric_bounds = [{ metric = "early", min = 0.0, max = 1.0 }]
            """
        ),
        encoding="utf-8",
    )
    doc = diagnose_repository(repo, allow_subprocess_clean=False)
    assert doc.healthy is True
    assert doc.selected_backend == "bwrap"
    assert doc.strict_isolation is True

    rep = audit_repository(repo, mode="fast", allow_subprocess_clean=False)
    assert rep.overall_status == VerdictStatus.PASS
    assert rep.backend == "bwrap"
    assert rep.network_isolated is True
