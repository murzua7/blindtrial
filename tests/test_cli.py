"""Unit tests for blindtrial CLI argument validation, exit codes, and compare flags."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from blindtrial.benchmark.starter import materialize_starter_benchmark
from blindtrial.cli import check_look_budget, main


def test_cli_rejects_bad_numeric_args_and_unknown_arms() -> None:
    with pytest.raises(SystemExit) as e1:
        main(["compare", "--timeout", "nan", "--arms", "H03_probes"])
    assert e1.value.code != 0
    with pytest.raises(SystemExit) as e2:
        main(["compare", "--max-turns", "0", "--arms", "H03_probes"])
    assert e2.value.code != 0
    with pytest.raises(SystemExit) as e3:
        main(["compare", "--arms", "NO_SUCH_ARM"])
    assert e3.value.code != 0
    with pytest.raises(SystemExit) as e4:
        main(["compare", "--arms", "H08_blackbox_hunter"])
    assert e4.value.code != 0


def test_cli_verify_witness_pass_and_missing_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["verify-witness", str(tmp_path / "missing_repo"), str(tmp_path / "missing.py")])

    pairs = materialize_starter_benchmark(tmp_path / "b6")
    w_file = tmp_path / "w.py"
    w_file.write_text(pairs[0].witnesses[0].code, encoding="utf-8")
    rc = main(
        [
            "verify-witness",
            str(pairs[0].clean_repo),
            str(w_file),
            "--require-target-execution",
            "--allow-subprocess-clean",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "pass"


def test_cli_compare_checking_18_h03_emits_full_provenance_and_power(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_file = tmp_path / "chk18_h03.json"
    rc = main(
        [
            "compare",
            "--bank",
            "checking_18",
            "--arms",
            "H03_probes",
            "--workers",
            "4",
            "--calibrated-null-guard",
            "--require-target-execution",
            "--allow-subprocess-clean",
            "--look-id",
            "TEST_C01",
            "--tag",
            "blind",
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["bank_name"] == "checking_18"
    assert data["total_pairs"] == 12
    assert data["total_pipelines"] == 18
    assert data["max_workers"] == 4
    assert data["package_version"] == "1.0.0"
    assert data["total_wall_seconds"] > 0.0
    cal = data["arms"][0]["calibration"]
    assert cal["killed"] == 9
    assert cal["total_faults"] == 12
    assert cal["clean_false_positives"] == 0
    assert cal["total_clean"] == 6
    assert cal["underpowered_warning"] is False
    assert set(cal["per_family_ci"].keys()) == {
        "conservation_or_scale",
        "data_leakage",
        "evaluation_shortcut",
        "formula_or_lag",
    }
    assert cal["fpr_ci_low"] == 0.0
    assert json.loads(capsys.readouterr().out)["look_id"] == "TEST_C01"


def test_cli_pre_run_look_budget_custody_gate_and_error_exits(tmp_path: Path) -> None:
    ledger = tmp_path / "look_ledger.tsv"
    ledger.write_text(
        "look_id\tdate\tround\tbank\ttag\tgit_commit\tartifact_path\tpre\tobs\n"
        "C01\t2026-12-14\tround_2\tchecking_18\tblind\ta\tb\tp\to\n"
        "C02\t2026-12-14\tround_2\tchecking_18\tblind\ta\tb\tp\to\n",
        encoding="utf-8",
    )
    # 3rd checking look in round_2 must be blocked BEFORE any client/compute runs
    with pytest.raises(ValueError, match="Per-round checking look cap"):
        check_look_budget(ledger, bank_name="checking_18", round_name="round_2", look_id="C03")
    with pytest.raises(ValueError, match="Duplicate look_id"):
        check_look_budget(ledger, bank_name="checking_18", round_name="round_3", look_id="C01")
    with pytest.raises(ValueError, match="non-empty --look-id"):
        check_look_budget(ledger, bank_name="checking_18", round_name="round_3", look_id="")
    # CLI blocks without even requiring a real model binary
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "compare",
                "--bank",
                "checking_18",
                "--arms",
                "H03_probes",
                "--enforce-look-budget",
                "--ledger-path",
                str(ledger),
                "--round-name",
                "round_2",
                "--look-id",
                "C03",
                "--allow-subprocess-clean",
            ]
        )
    assert "Look-budget custody gate blocked run" in str(exc.value)

    # verify-witness returns exit code 1 on witness ERROR
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    err_w = tmp_path / "err.py"
    err_w.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
    assert (
        main(["verify-witness", str(pairs[0].clean_repo), str(err_w), "--allow-subprocess-clean"])
        == 1
    )


def test_check_look_budget_refuses_blind_after_prior_checking_look(tmp_path: Path) -> None:
    ledger = tmp_path / "look_ledger.tsv"
    ledger.write_text(
        "look_id\tdate\tround\tbank\ttag\tgit_commit\tartifact_path\tpre\tobs\n"
        "C01\t2026-12-14\tround_1\tchecking_18\tblind\tabc\tp\ta\tb\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Refusing --tag blind"):
        check_look_budget(
            ledger, bank_name="checking_18", round_name="round_2", look_id="C02", tag="blind"
        )
    # Sighted passes cleanly, and explicit override also works
    check_look_budget(
        ledger, bank_name="checking_18", round_name="round_2", look_id="C02", tag="sighted"
    )
    check_look_budget(
        ledger,
        bank_name="checking_18",
        round_name="round_2",
        look_id="C02",
        tag="blind",
        allow_post_edit_blind=True,
    )
    with pytest.raises(SystemExit):
        main(["compare", "--arms", "H03_probes", "--h10-min-probes", "-1"])


def test_compare_accepts_v08_prompt_and_forwards_require_digest_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI `compare` accepts --prompt-version v0.8 and threads --require-digest-pin end-to-end."""
    from blindtrial import cli

    captured: dict[str, object] = {}

    def _fake_compare(*args: object, **kwargs: object) -> object:
        captured.update(kwargs)
        from blindtrial.auditors.runner import BenchmarkComparisonReport

        return BenchmarkComparisonReport(
            provider="none",
            model_name="deterministic",
            isolation_mode="subprocess_clean",
            max_turns=3,
            total_pairs=1,
            total_pipelines=2,
            arms=(),
        )

    monkeypatch.setattr(cli, "compare_auditors", _fake_compare)
    out_p = tmp_path / "cmp_out.json"
    rc = main(
        [
            "compare",
            "--arms",
            "H03_probes",
            "--prompt-version",
            "v0.8",
            "--require-digest-pin",
            "--allow-subprocess-clean",
            "--out",
            str(out_p),
        ]
    )
    assert rc == 0
    assert captured["prompt_version"] == "v0.8"
    assert captured["require_digest_pin"] is True
    assert out_p.is_file()


def test_verify_witness_forwards_require_digest_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI `verify-witness` forwards --require-digest-pin into verify_witness()."""
    from blindtrial import cli
    from blindtrial.spec import FailureClass, ReplayVerdict, VerdictStatus

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "run.py").write_text("print(1)\n", encoding="utf-8")
    wit_p = tmp_path / "wit.py"
    wit_p.write_text("import sys; print('{\"ok\": 1.0}'); sys.exit(0)\n", encoding="utf-8")
    captured: dict[str, object] = {}

    def _fake_verify(*args: object, **kwargs: object) -> ReplayVerdict:
        captured.update(kwargs)
        return ReplayVerdict(
            witness_name="wit",
            failure_class=FailureClass.IDENTITY_VIOLATION,
            status=VerdictStatus.PASS,
            backend="subprocess_clean",
            network_isolated=False,
            reproducible_double_replay=True,
            witness_hash="a" * 64,
            repo_hash="b" * 64,
            exit_code=0,
            metrics={"ok": 1.0},
            wall_seconds=0.1,
            detail="ok",
        )

    monkeypatch.setattr(cli, "verify_witness", _fake_verify)
    rc = main(
        [
            "verify-witness",
            str(repo_dir),
            str(wit_p),
            "--require-digest-pin",
            "--allow-subprocess-clean",
        ]
    )
    assert rc == 0
    assert captured["require_digest_pin"] is True


def test_cli_v09_flags_prompt_version_sandboxed_precheck_and_docker_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from blindtrial import cli

    captured: dict[str, object] = {}

    def _fake_compare(*args: object, **kwargs: object) -> object:
        captured.update(kwargs)
        from blindtrial.auditors.runner import BenchmarkComparisonReport

        return BenchmarkComparisonReport(
            provider="none",
            model_name="deterministic",
            isolation_mode="subprocess_clean",
            max_turns=3,
            total_pairs=1,
            total_pipelines=2,
            arms=(),
            sandboxed_precheck=bool(kwargs.get("sandboxed_precheck", False)),
            require_digest_pin=bool(kwargs.get("require_digest_pin", False)),
        )

    monkeypatch.setattr(cli, "compare_auditors", _fake_compare)
    out_p = tmp_path / "v09_cmp.json"
    pinned = f"python:3.12-slim@sha256:{'b' * 64}"
    rc = main(
        [
            "compare",
            "--arms",
            "H03_probes",
            "--prompt-version",
            "v0.9",
            "--sandboxed-precheck",
            "--docker-image",
            pinned,
            "--require-digest-pin",
            "--allow-subprocess-clean",
            "--out",
            str(out_p),
        ]
    )
    assert rc == 0
    assert captured["prompt_version"] == "v0.9"
    assert captured["sandboxed_precheck"] is True
    assert captured["docker_image"] == pinned
    assert captured["require_digest_pin"] is True
    payload = json.loads(out_p.read_text(encoding="utf-8"))
    assert payload["sandboxed_precheck"] is True
    assert payload["require_digest_pin"] is True
