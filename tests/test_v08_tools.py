"""Unit tests for BlindTrial v0.8.0 benchmark and analysis scripts in tools/."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name: str) -> Any:
    path = REPO_ROOT / "tools" / name
    mod_name = f"_bt_tool_{name.replace('.py', '')}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_build_real12_blind_specs_balance_and_provenance() -> None:
    mod = _load_tool("build_real12_blind.py")
    assert len(mod.SPECS) == 12
    assert sum(1 for s in mod.SPECS if s.authorship == "human") == 6
    assert sum(1 for s in mod.SPECS if s.authorship == "ai") == 6
    fams: dict[str, int] = {}
    for s in mod.SPECS:
        fams[s.fault_family.value] = fams.get(s.fault_family.value, 0) + 1
    assert fams == {
        "evaluation_shortcut": 3,
        "conservation_or_scale": 3,
        "data_leakage": 3,
        "formula_or_lag": 3,
    }
    raw = b"blindtrial-test-payload\n"
    blob_sha = mod._git_blob_sha1(raw)
    assert len(blob_sha) == 40
    # Verify on-disk PROVENANCE.json matches all 12 slugs and 0 overlap with real40
    r12_prov = json.loads(
        (REPO_ROOT / "benchmarks_real12_blind" / "PROVENANCE.json").read_text(encoding="utf-8")
    )
    r40_prov = json.loads(
        (REPO_ROOT / "benchmarks_real40" / "PROVENANCE.json").read_text(encoding="utf-8")
    )
    assert len(r12_prov) == 12
    r12_slugs = {e["slug"] for e in r12_prov}
    r40_slugs = {e["slug"] for e in r40_prov}
    r12_repos = {e["repo"].lower() for e in r12_prov}
    r40_repos = {e["repo"].lower() for e in r40_prov}
    assert r12_slugs.isdisjoint(r40_slugs)
    assert r12_repos.isdisjoint(r40_repos)


def test_run_real12_blind_loads_pairs_and_defaults_sighted() -> None:
    mod = _load_tool("run_real12_blind.py")
    pairs = mod.load_real12_pairs(REPO_ROOT)
    assert len(pairs) == 12
    assert all(len(p.witnesses) >= 1 for p in pairs)
    scale_names = [p.name for p in pairs if p.contract.is_scale_invariant]
    assert set(scale_names) == {"bh03_quantecon_gini", "ba04_codeevolve_c1"}
    # Ensure future CLI calls default to sighted unless explicitly passed --tag blind
    src = (REPO_ROOT / "tools" / "run_real12_blind.py").read_text(encoding="utf-8")
    assert '--tag", default="sighted"' in src


def test_analyze_v08_bank_reconciles_synthetic_report(tmp_path: Path) -> None:
    mod = _load_tool("analyze_v08.py")
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "slug\tauthorship\tdomain\tfault_family\n"
        "p1\thuman\tml\tdata_leakage\n"
        "p2\tai\tml\tformula_or_lag\n",
        encoding="utf-8",
    )

    def _mk_report(p2_bug_status: str) -> dict[str, Any]:
        return {
            "git_commit": "abc1234",
            "git_dirty": False,
            "blind_vs_sighted_tag": "blind",
            "total_wall_seconds": 10.0,
            "opaque_broker_receipts_verified": 2,
            "provider": "cli:test",
            "model_name": "m",
            "arms": [
                {
                    "arm_name": "H08_confirm_H10",
                    "non_discriminating_convictions": 0,
                    "error_count": 0,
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
                            "status": "pass",
                            "discriminates_clean_twin": None,
                            "reason": "ok",
                        },
                        {
                            "pair_name": "p2",
                            "is_buggy": True,
                            "status": p2_bug_status,
                            "discriminates_clean_twin": (
                                True if p2_bug_status == "convict" else None
                            ),
                            "reason": "ok",
                        },
                    ],
                }
            ],
        }

    c_path = tmp_path / "c.json"
    g_path = tmp_path / "g.json"
    c_path.write_text(json.dumps(_mk_report("pass")), encoding="utf-8")
    g_path.write_text(json.dumps(_mk_report("convict")), encoding="utf-8")
    out_s = tmp_path / "summary.json"
    out_b = tmp_path / "blindness.json"
    res = mod._analyze_bank(
        bank_label="synth_2",
        codex_path=c_path,
        gemini_path=g_path,
        manifest_path=manifest,
        confirmed_wild={},
        spec_quirks={},
        out_summary=out_s,
        out_blindness=out_b,
    )
    assert res["total_papers"] == 2
    assert res["vendors"]["codex"]["arms"]["H08_confirm_H10"]["planted_disc"] == 1
    assert res["vendors"]["gemini4"]["arms"]["H08_confirm_H10"]["planted_disc"] == 2
    assert res["cross_vendor_unions"]["H08_confirm_H10"]["disc_union"] == 2
    assert out_s.is_file() and out_b.is_file()
