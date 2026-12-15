"""Unit tests for BlindTrial v0.9.0 benchmark, runner custody, and analysis tools."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from blindtrial.cli import check_look_budget

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name: str) -> Any:
    path = REPO_ROOT / "tools" / name
    mod_name = f"_bt_tool_v09_{name.replace('.py', '')}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_build_real12_r5_balance_disjointness_and_provenance() -> None:
    mod = _load_tool("build_real12_r5.py")
    assert len(mod.SPECS) == 12
    assert sum(1 for s in mod.SPECS if s.authorship == "human") == 6
    assert sum(1 for s in mod.SPECS if s.authorship == "ai") == 6

    doms: dict[str, int] = {}
    fams: dict[str, int] = {}
    for s in mod.SPECS:
        doms[s.domain] = doms.get(s.domain, 0) + 1
        fams[s.fault_family.value] = fams.get(s.fault_family.value, 0) + 1
    assert doms == {"machine_learning": 4, "econometrics": 4, "agent_based_model": 4}
    assert fams == {
        "evaluation_shortcut": 3,
        "conservation_or_scale": 3,
        "data_leakage": 3,
        "formula_or_lag": 3,
    }

    r5_prov = json.loads(
        (REPO_ROOT / "benchmarks_real12_r5" / "PROVENANCE.json").read_text(encoding="utf-8")
    )
    r12_prov = json.loads(
        (REPO_ROOT / "benchmarks_real12_blind" / "PROVENANCE.json").read_text(encoding="utf-8")
    )
    r40_prov = json.loads(
        (REPO_ROOT / "benchmarks_real40" / "PROVENANCE.json").read_text(encoding="utf-8")
    )
    assert len(r5_prov) == 12
    r5_slugs = {e["slug"] for e in r5_prov}
    r5_repos = {e["repo"].lower() for e in r5_prov}
    prior_slugs = {e["slug"] for e in r12_prov} | {e["slug"] for e in r40_prov}
    prior_repos = {e["repo"].lower() for e in r12_prov} | {e["repo"].lower() for e in r40_prov}
    assert r5_slugs.isdisjoint(prior_slugs)
    assert r5_repos.isdisjoint(prior_repos)
    assert all(len(e["commit_sha"]) == 40 for e in r5_prov)


def test_run_real12_r5_loads_pairs_and_enforces_look_budget_custody(tmp_path: Path) -> None:
    mod = _load_tool("run_real12_r5.py")
    pairs = mod.load_real12_r5_pairs(REPO_ROOT)
    assert len(pairs) == 12
    assert all(len(p.witnesses) >= 1 for p in pairs)
    # Every real-paper runner must mechanically wire check_look_budget and default to sighted
    for fname in ("run_real12_r5.py", "run_real12_blind.py", "run_real40.py"):
        src = (REPO_ROOT / "tools" / fname).read_text(encoding="utf-8")
        assert "check_look_budget(" in src
        assert '--tag", default="sighted"' in src

    ledger = tmp_path / "look_ledger.tsv"
    ledger.write_text(
        "look_id\tdate\tround\tbank\ttag\tgit_commit\tartifact_path\tpre\tobs\n"
        "RP12R5_codex\t2026-12-15\tround_5\treal_papers_12_r5\tblind\tb232860\ta\tp\to\n"
        "S01\t2026-12-14\tround_3\tsealed_12\tblind\t7dfbb64\ts\tp\to\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Refusing --tag blind"):
        check_look_budget(
            ledger,
            bank_name="real_papers_12_r5",
            round_name="",
            look_id="RP12R5_rerun",
            tag="blind",
        )
    # Sighted re-run passes custody check; duplicate look_id and sealed_12 repeat are blocked
    check_look_budget(
        ledger,
        bank_name="real_papers_12_r5",
        round_name="",
        look_id="RP12R5_rerun",
        tag="sighted",
    )
    with pytest.raises(ValueError, match="Duplicate look_id"):
        check_look_budget(
            ledger,
            bank_name="real_papers_12_r5",
            round_name="",
            look_id="RP12R5_codex",
            tag="sighted",
        )
    with pytest.raises(ValueError, match="sealed_12"):
        check_look_budget(
            ledger,
            bank_name="sealed_12",
            round_name="",
            look_id="S02",
            tag="sighted",
        )


def test_analyze_v09_tracks_runnable_clean_denominators_and_errors(tmp_path: Path) -> None:
    mod = _load_tool("analyze_v09.py")
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "slug\tauthorship\tdomain\tfault_family\n"
        "p1\thuman\tmachine_learning\tdata_leakage\n"
        "p2\tai\teconometrics\tformula_or_lag\n",
        encoding="utf-8",
    )

    def _mk_report(p2_clean_status: str) -> dict[str, Any]:
        return {
            "git_commit": "b232860",
            "git_dirty": False,
            "blind_vs_sighted_tag": "blind",
            "sandboxed_precheck": True,
            "precheck_seconds": 1.2,
            "total_wall_seconds": 10.0,
            "opaque_broker_receipts_verified": 2,
            "provider": "cli:test",
            "model_name": "m",
            "arms": [
                {
                    "arm_name": "H08_confirm_H10",
                    "non_discriminating_convictions": 0,
                    "error_count": 1 if p2_clean_status == "error" else 0,
                    "total_wall_seconds": 5.0,
                    "total_input_tokens": 100,
                    "total_output_tokens": 20,
                    "verdicts": [
                        {
                            "pair_name": "p1",
                            "is_buggy": False,
                            "status": "pass",
                            "discriminates_clean_twin": None,
                            "reason": "ok",
                        },
                        {
                            "pair_name": "p1",
                            "is_buggy": True,
                            "status": "convict",
                            "discriminates_clean_twin": True,
                            "reason": "caught",
                        },
                        {
                            "pair_name": "p2",
                            "is_buggy": False,
                            "status": p2_clean_status,
                            "discriminates_clean_twin": None,
                            "reason": "err" if p2_clean_status == "error" else "ok",
                        },
                        {
                            "pair_name": "p2",
                            "is_buggy": True,
                            "status": "convict",
                            "discriminates_clean_twin": True,
                            "reason": "caught",
                        },
                    ],
                }
            ],
        }

    c_path = tmp_path / "c.json"
    g_path = tmp_path / "g.json"
    c_path.write_text(json.dumps(_mk_report("pass")), encoding="utf-8")
    g_path.write_text(json.dumps(_mk_report("error")), encoding="utf-8")
    res = mod._analyze_bank(
        bank_label="synth_r5",
        codex_path=c_path,
        gemini_path=g_path,
        manifest_path=manifest,
        confirmed_wild={},
        spec_quirks={},
        out_summary=tmp_path / "summary.json",
        out_blindness=tmp_path / "blindness.json",
    )
    c_arm = res["vendors"]["codex"]["arms"]["H08_confirm_H10"]
    g_arm = res["vendors"]["gemini4"]["arms"]["H08_confirm_H10"]
    assert c_arm["clean_count"] == 2 and c_arm["clean_errors"] == 0 and c_arm["clean_runnable"] == 2
    assert g_arm["clean_count"] == 2 and g_arm["clean_errors"] == 1 and g_arm["clean_runnable"] == 1
    assert g_arm["clean_error_slugs"] == ["p2"]
