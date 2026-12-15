"""End-to-end tests for zero-friction researcher adoption: config, adapter, init, doctor, audit."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from blindtrial.adapter import prepare_staged_target
from blindtrial.audit import (
    audit_repository,
    detect_default_provider,
    diagnose_repository,
    scaffold_repository,
)
from blindtrial.auditors.client import (
    DEFAULT_AGY_MODEL,
    CliModelClient,
    ModelResponse,
    build_model_client,
)
from blindtrial.auditors.hunters import _collect_source_bundle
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
    verdict_names = [v.witness_name for v in rep.certificate.verdicts]
    assert "smoke_check" in verdict_names
    assert any(h.startswith("[H08_confirm_H10]") for h in rep.stage_history)
    html_out = rep.to_html()
    assert "smoke_check" in html_out
    assert "Auditor Turn Trace" in html_out
    assert "\u2014" not in html_out


def test_prefix_cutoff_row_and_future_tail_fraction_for_80_20_split(tmp_path: Path) -> None:
    repo = tmp_path / "ts_80_20"
    repo.mkdir()
    # 20 rows: rows 0..15 (80%) are training, rows 16..19 (20%) are held-out future rows
    lines = ["t,val"] + [f"{i},{1.0 + 0.1 * i:.3f}" for i in range(20)]
    (repo / "data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (repo / "run.py").write_text(
        textwrap.dedent(
            """\
            import argparse, csv, json, os
            from pathlib import Path

            ap = argparse.ArgumentParser()
            ap.add_argument("--data", required=True)
            ap.add_argument("--out", required=True)
            ap.add_argument("--seed", type=int, default=0)
            a = ap.parse_args()
            rows = list(csv.DictReader(Path(a.data).open(encoding="utf-8")))
            train_vals = [float(r["val"]) for r in rows[:16]]
            est = sum(train_vals) / len(train_vals)
            if os.environ.get("LEAK_LAST") == "1":
                est += 0.01 * float(rows[-1]["val"])
            Path(a.out).write_text(json.dumps({"train_mean": est}), encoding="utf-8")
            """
        ),
        encoding="utf-8",
    )

    def _write_cfg(extra_inv: str, *, leak: bool = False) -> None:
        env_line = 'env = { LEAK_LAST = "1" }' if leak else 'env = { LEAK_LAST = "0" }'
        (repo / "blindtrial.toml").write_text(
            textwrap.dedent(
                f"""\
                [project]
                name = "ts_80_20"
                domain = "econometrics"
                primary_metric = "train_mean"
                methods_summary = "Mean strictly over the first 16 training rows (80/20 split)."

                [target]
                script = "run.py"
                data = "data.csv"
                {env_line}

                [invariants]
                is_time_series = true
                prefix_invariant_metrics = ["train_mean"]
                {extra_inv}
                metric_bounds = [{{ metric = "train_mean", min = 0.0 }}]
                """
            ),
            encoding="utf-8",
        )

    # 1. Default 50/50 split warns in linter and trips on training rows 10..15
    _write_cfg("")
    cfg_default = load_project_config(repo)
    lint_default = lint_project_config(repo, cfg_default)
    assert any(f.code == "default_future_tail_split" for f in lint_default)
    rep_default = audit_repository(repo, mode="fast", allow_subprocess_clean=True)
    assert rep_default.overall_status == VerdictStatus.CONVICT

    # 2. Explicit prefix_cutoff_row = 16 passes clean and convicts subtle tail leak
    _write_cfg("prefix_cutoff_row = 16", leak=False)
    cfg_row = load_project_config(repo)
    assert cfg_row.contract.prefix_cutoff_row == 16
    lint_row = lint_project_config(repo, cfg_row)
    assert not any(f.code == "default_future_tail_split" for f in lint_row)
    # Round-trip serialization preserves prefix_cutoff_row
    rt_toml = render_project_config_toml(cfg_row)
    assert "prefix_cutoff_row = 16" in rt_toml
    rep_row = audit_repository(repo, mode="fast", allow_subprocess_clean=True)
    assert rep_row.overall_status == VerdictStatus.PASS

    _write_cfg("prefix_cutoff_row = 16", leak=True)
    rep_leak_row = audit_repository(repo, mode="fast", allow_subprocess_clean=True)
    assert rep_leak_row.overall_status == VerdictStatus.CONVICT
    assert rep_leak_row.failing_witness_name == "future_tail_causality_ts_80_20"

    # 3. Explicit future_tail_fraction = 0.2 passes clean and convicts leak
    _write_cfg("future_tail_fraction = 0.2", leak=False)
    cfg_frac = load_project_config(repo)
    assert cfg_frac.contract.future_tail_fraction == pytest.approx(0.2)
    assert "future_tail_fraction = 0.2" in render_project_config_toml(cfg_frac)
    rep_frac = audit_repository(repo, mode="fast", allow_subprocess_clean=True)
    assert rep_frac.overall_status == VerdictStatus.PASS

    _write_cfg("future_tail_fraction = 0.2", leak=True)
    rep_leak_frac = audit_repository(repo, mode="fast", allow_subprocess_clean=True)
    assert rep_leak_frac.overall_status == VerdictStatus.CONVICT

    # 4. Out-of-range prefix_cutoff_row fails loud instead of silently passing
    _write_cfg("prefix_cutoff_row = 20", leak=False)
    rep_oob = audit_repository(repo, mode="fast", allow_subprocess_clean=True)
    assert rep_oob.overall_status == VerdictStatus.ERROR

    # 5. Setting both cutoff fields is rejected at contract validation
    with pytest.raises(ValueError, match="at most one"):
        ExperimentContract(
            name="bad_cut",
            domain=DomainKind.ECONOMETRICS,
            methods_summary="Conflicting cutoff configuration.",
            primary_metric="train_mean",
            prefix_cutoff_row=10,
            future_tail_fraction=0.2,
        )


def test_cli_agy_defaults_to_fast_gemini_4_low(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(
        "blindtrial.audit.shutil.which",
        lambda name: "/usr/bin/agy" if name == "agy" else None,
    )
    assert detect_default_provider() == ("cli:agy", DEFAULT_AGY_MODEL)

    cli_default = build_model_client("cli:agy")
    assert isinstance(cli_default, CliModelClient)
    assert cli_default.model == DEFAULT_AGY_MODEL

    cli_custom = build_model_client("cli:agy", model="custom-model-v1")
    assert isinstance(cli_custom, CliModelClient)
    assert cli_custom.model == "custom-model-v1"


def test_import_traced_source_bundle_bounds_large_multimodule_packages(tmp_path: Path) -> None:
    repo = tmp_path / "big_pkg"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text('"""Package."""\n', encoding="utf-8")
    (repo / "pkg" / "helper.py").write_text(
        "def magic() -> float:\n    return 2.0\n", encoding="utf-8"
    )
    (repo / "pkg" / "used_mod.py").write_text(
        "from .helper import magic\n\ndef compute(x: float) -> float:\n    return x * magic()\n",
        encoding="utf-8",
    )
    (repo / "audit_entry.py").write_text(
        "from pkg.used_mod import compute\n\ndef evaluate(data_path: str) -> dict[str, float]:\n"
        "    return {'v': compute(1.0)}\n",
        encoding="utf-8",
    )
    # Add 10 huge unrelated modules (~120 KB total) that should be excluded under a 20 KB budget
    filler = "# unrelated filler line 0123456789\n" * 400
    for idx in range(10):
        (repo / "pkg" / f"unrelated_{idx}.py").write_text(filler, encoding="utf-8")
    (repo / "data.csv").write_text("x\n1.0\n", encoding="utf-8")

    target = TargetSpec(script=None, entrypoint="audit_entry:evaluate", data="data.csv")
    stage_root = tmp_path / "stage"
    stage_root.mkdir()
    eff_repo, eff_script, _ = prepare_staged_target(repo, target, stage_root)

    bundle = _collect_source_bundle(eff_repo, script_relpath=eff_script, max_bytes=20_000)
    assert "=== FILE: audit_entry.py ===" in bundle
    assert "=== FILE: pkg/used_mod.py ===" in bundle
    assert "=== FILE: pkg/helper.py ===" in bundle
    assert "OMITTED UNIMPORTED REPO FILES" in bundle
    assert len(bundle.encode("utf-8")) < 25_000


class _PrematureStopMultiRuleClient:
    """Attempts to stop after 1 probe on a multi-rule contract, verifying refusal + 2nd probe."""

    def __init__(self) -> None:
        self.calls = 0
        self.prompts: list[str] = []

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
        self.prompts.append(user)
        probe_code = (
            "import json, os, subprocess, sys, tempfile\n"
            "from pathlib import Path\n"
            "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "with tempfile.TemporaryDirectory() as od:\n"
            "    out = Path(od) / 'o.json'\n"
            "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), "
            "'--data', str(td / 'data.csv'), '--out', str(out), '--seed', '0'], check=True)\n"
            "    m = json.loads(out.read_text(encoding='utf-8'))\n"
            "print(json.dumps({'ok': float(m['primary'])}))\n"
            "sys.exit(0)\n"
        )
        if self.calls == 1:
            return ModelResponse(
                text=json.dumps(
                    {
                        "action": "witness",
                        "name": "rule_1_probe",
                        "failure_class": "formula_or_lag",
                        "description": "Check first rule.",
                        "code": probe_code,
                    }
                ),
                model_name="stub-mr",
                provider="stub",
                input_tokens=80,
                output_tokens=30,
            )
        if self.calls == 2:
            # Premature stop after only 1 probe must be refused on multi-rule contract
            return ModelResponse(
                text=json.dumps({"action": "stop", "reason": "Premature stop after 1 rule."}),
                model_name="stub-mr",
                provider="stub",
                input_tokens=40,
                output_tokens=15,
            )
        return ModelResponse(
            text=json.dumps(
                {
                    "action": "witness",
                    "name": "rule_2_probe",
                    "failure_class": "identity_violation",
                    "description": "Check second rule.",
                    "code": probe_code,
                }
            ),
            model_name="stub-mr",
            provider="stub",
            input_tokens=80,
            output_tokens=30,
        )


def test_multi_rule_contract_enforces_two_probes_and_surfaces_secondary_metric_tip(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "multi_rule"
    repo.mkdir()
    (repo / "data.csv").write_text("x\n1.0\n2.0\n", encoding="utf-8")
    (repo / "run.py").write_text(
        textwrap.dedent(
            """\
            import argparse, json
            from pathlib import Path

            ap = argparse.ArgumentParser()
            ap.add_argument("--data", required=True)
            ap.add_argument("--out", required=True)
            ap.add_argument("--seed", type=int, default=0)
            a = ap.parse_args()
            Path(a.out).write_text(
                json.dumps({"primary": 1.0, "secondary_delta": 0.25}), encoding="utf-8"
            )
            """
        ),
        encoding="utf-8",
    )
    (repo / "blindtrial.toml").write_text(
        textwrap.dedent(
            """\
            [project]
            name = "multi_rule"
            domain = "agent_based_model"
            primary_metric = "primary"
            methods_summary = "Multi-mechanism evaluator reporting primary and secondary metrics."

            [target]
            script = "run.py"
            data = "data.csv"

            [invariants]
            metric_bounds = [{ metric = "primary", min = 0.0, max = 2.0 }]
            disambiguated_rules = [
              "Primary metric equals 1.0.",
              "Secondary share rises positively under shock.",
            ]
            """
        ),
        encoding="utf-8",
    )

    # Doctor remains healthy and surfaces helpful secondary-metric naming tip
    doc = diagnose_repository(repo, allow_subprocess_clean=True)
    assert doc.healthy is True
    assert any("secondary_delta" in tip for tip in doc.guidance)

    # Standard audit sends multi-rule prompt and refuses premature stop after 1 probe
    client = _PrematureStopMultiRuleClient()
    rep = audit_repository(
        repo,
        mode="standard",
        client=client,
        provider="stub",
        model="stub-mr",
        max_turns=3,
        allow_subprocess_clean=True,
    )
    assert rep.overall_status == VerdictStatus.PASS
    assert client.calls == 3
    assert "MULTI-RULE & ALL-METRICS COVERAGE" in client.prompts[0]
    assert any("refused premature stop" in h for h in rep.stage_history)
    verdict_names = [v.witness_name for v in rep.certificate.verdicts]
    assert "rule_1_probe" in verdict_names
    assert "rule_2_probe" in verdict_names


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
