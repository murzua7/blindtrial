"""Tests for the root BlindTrial GitHub Action (`action.yml`) and reusable workflow."""

from __future__ import annotations

import re
from pathlib import Path

from blindtrial.audit import GITHUB_ACTION_STARTER_YAML, render_github_step_summary

REPO_ROOT = Path(__file__).resolve().parents[1]
ACTION_YML = REPO_ROOT / "action.yml"
REUSABLE_YML = REPO_ROOT / ".github" / "workflows" / "reusable-audit.yml"

_UNSAFE_INPUT_INTERP_RE = re.compile(r"\$\{\{\s*inputs\.[A-Za-z0-9_-]+\s*\}\}")


def _assert_no_shell_injection_in_run_blocks(yaml_text: str, filename: str) -> None:
    """Verify `${{ inputs.* }}` never appears inside `run:` shell lines (must pass via `env:`)."""
    lines = yaml_text.splitlines()
    in_run = False
    run_indent = -1
    for lineno, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if not stripped or stripped.startswith("#"):
            continue
        if in_run and indent <= run_indent:
            in_run = False
        if re.match(r"^run\s*:", stripped):
            rest = stripped.split(":", 1)[1].strip()
            if rest in ("|", ">", "|-", ">-"):
                in_run = True
                run_indent = indent
            else:
                assert not _UNSAFE_INPUT_INTERP_RE.search(rest), (
                    f"{filename}:{lineno} interpolates inputs.* directly inside run:"
                )
            continue
        if in_run:
            assert not _UNSAFE_INPUT_INTERP_RE.search(line), (
                f"{filename}:{lineno} interpolates inputs.* directly inside run: block"
            )


def test_root_action_yml_schema_and_safety() -> None:
    assert ACTION_YML.is_file(), "Root action.yml is missing"
    text = ACTION_YML.read_text(encoding="utf-8")
    assert 'using: "composite"' in text
    for key in (
        "repo-path:",
        "mode:",
        "provider:",
        "model:",
        "python-version:",
        "blindtrial-ref:",
        "isolation:",
        "run-doctor:",
        "upload-artifacts:",
        "fail-on-convict:",
    ):
        assert key in text, f"Missing input {key} in action.yml"
    for out_key in (
        "status:",
        "exit-code:",
        "certificate-path:",
        "html-report-path:",
        "witness-path:",
    ):
        assert out_key in text, f"Missing output {out_key} in action.yml"
    assert "GITHUB_STEP_SUMMARY" in text
    assert "render_github_step_summary" in text
    _assert_no_shell_injection_in_run_blocks(text, "action.yml")


def test_reusable_audit_workflow_upgraded_to_v1_and_safe() -> None:
    assert REUSABLE_YML.is_file(), ".github/workflows/reusable-audit.yml is missing"
    text = REUSABLE_YML.read_text(encoding="utf-8")
    assert "@v0.9.0" not in text, "Stale @v0.9.0 pin must be removed from reusable-audit.yml"
    assert 'default: "v1.0.0"' in text
    assert "runner:" in text
    assert "isolation:" in text
    assert "GITHUB_STEP_SUMMARY" in text
    _assert_no_shell_injection_in_run_blocks(text, "reusable-audit.yml")


def test_starter_workflow_uses_root_composite_action() -> None:
    assert "uses: murzua7/blindtrial@v1" in GITHUB_ACTION_STARTER_YAML
    assert "repo-path:" in GITHUB_ACTION_STARTER_YAML


def test_render_github_step_summary_pass_and_convict() -> None:
    pass_md = render_github_step_summary(
        {
            "overall_status": "pass",
            "mode": "fast",
            "backend": "bwrap",
            "backend_version": "bubblewrap 0.13.1",
            "network_isolated": True,
            "wall_seconds": 1.25,
            "summary": "All executed probes passed.",
            "certificate": {
                "contract_name": "demo_paper",
                "repo_hash": "abcdef0123456789deadbeef",
                "verdicts": [
                    {
                        "witness_name": "h03_bounds",
                        "failure_class": "identity_violation",
                        "status": "pass",
                        "reproducible_double_replay": True,
                        "wall_seconds": 0.42,
                    }
                ],
            },
        }
    )
    assert "PASS" in pass_md
    assert "`demo_paper`" in pass_md
    assert "`h03_bounds`" in pass_md
    assert "Replay locally:" not in pass_md

    convict_md = render_github_step_summary(
        {
            "overall_status": "convict",
            "mode": "standard",
            "backend": "seatbelt",
            "backend_version": "macOS sandbox-exec",
            "network_isolated": True,
            "wall_seconds": 3.5,
            "summary": "Holdout leakage convicted.",
            "saved_witness_path": "blindtrial-failing-witness.py",
            "certificate": {
                "contract_name": "leaky_paper",
                "repo_hash": "1234567890abcdef12345678",
                "verdicts": [
                    {
                        "witness_name": "h03_future_tail",
                        "failure_class": "holdout_leakage",
                        "status": "convict",
                        "reproducible_double_replay": True,
                        "wall_seconds": 1.1,
                    }
                ],
            },
        }
    )
    assert "CONVICT (EXIT 42)" in convict_md
    assert "Replay locally:" in convict_md
    assert "blindtrial-failing-witness.py" in convict_md
