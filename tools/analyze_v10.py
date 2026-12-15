#!/usr/bin/env python3
"""Forensic analysis, 3-lab cross-vendor blindness, and stratified 76-real-paper pooled summary
for BlindTrial v1.0.0 (Round 6) campaigns:
  1. `results/v10/building_6/` (B08 3-lab: OpenAI Codex, Google Gemini 4 Low, Anthropic Claude 5.5)
  2. `results/v10/real_papers_12_r6/` (12 unseen 0-tell 4x3 papers, BLIND, 3-lab live matrix)
  3. `results/v10/real_papers_12_r5/` (12 prior unseen papers, SIGHTED v1.0 re-run)
  4. `results/v10/real_papers_40/` (40 real papers, SIGHTED v1.0 Codex verification)
  5. `results/v10/pooled_summary_76_real_papers.json` (strictly stratified: blind_36_unseen vs sighted)
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blindtrial.auditors.runner import compute_cross_vendor_blindness  # noqa: E402
from blindtrial.semantic_faults import clopper_pearson_ci  # noqa: E402

CONFIRMED_WILD_BUGS_40: dict[str, dict[str, str]] = {
    "h01_kansoy_ai_economist": {
        "authorship": "human",
        "file": "01_main_results.py:44",
        "summary": "change() divides step-72 minus step-0 votes by totals[0] instead of rate(72)-rate(0) when abstentions differ",
    },
    "h05_mishkin_smoothness": {
        "authorship": "human",
        "file": "smoothness.py:38",
        "summary": "logistic_hessian omits / len(y) while logistic_loss and logistic_grad divide by len(y)",
    },
    "h10_jiang_npc_gzip": {
        "authorship": "human",
        "file": "npc_gzip/distance.py:126",
        "summary": "Distance._clm puts 1 - inside numerator: (1 - (ca + cb - cab)) / cab",
    },
    "a01_sakana_rl_lr": {
        "authorship": "ai",
        "file": "experiment.py:415,531",
        "summary": "best_val_loss=1e9 sentinel injects spurious +1e9 step-0 reward and +1e8 Q-value spike",
    },
    "a10_sakana_multistyle_gpt": {
        "authorship": "ai",
        "file": "experiment.py:248-252",
        "summary": "GPT.forward computes style_logits from final future token x[:, -1, :] and modulates earlier positions",
    },
}

CONFIRMED_WILD_BUGS_R6: dict[str, dict[str, str]] = {
    "r6h02_river_ewmean": {
        "authorship": "human",
        "file": "river/stats/ewmean.py:52",
        "summary": "EWMean.update uses `if self.mean else x`, resetting filter state to x whenever running mean reaches 0.0 mid-stream",
    },
}

QUIRK_OR_SPEC_40: dict[str, str] = {
    "h03_ballinari_aipw": "Upstream author caps over-threshold weights at literal trimming=0.25",
    "h16_gerber_diffdiff_dr": "Exogenous CSV propensity scores have mean(D-ps)!=0, giving dr_inf_mean=0.0020 vs 1e-6 tolerance",
}

QUIRK_OR_SPEC_12_B: dict[str, str] = {
    "bh02_agarwal_rliable": "Contract phrased median as sample median while upstream rliable computes median of per-task run means",
}


def _ci_pct(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 100.0)
    lo, hi = clopper_pearson_ci(k, n)
    return round(lo * 100.0, 1), round(hi * 100.0, 1)


def _load_manifest(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return {row["slug"]: row for row in csv.DictReader(fh, delimiter="\t")}


def _summarize_vendor_arm(
    arm: dict[str, Any],
    *,
    n_pairs: int,
    confirmed_wild: dict[str, dict[str, str]],
    spec_quirks: dict[str, str],
) -> dict[str, Any]:
    verdicts = arm.get("verdicts", [])
    buggy = [v for v in verdicts if v.get("is_buggy") is True]
    clean_all = [v for v in verdicts if v.get("is_buggy") is False]
    wild_set = set(confirmed_wild)
    quirk_set = set(spec_quirks)
    clean_pure = [
        v for v in clean_all if v["pair_name"] not in wild_set and v["pair_name"] not in quirk_set
    ]

    raw_kills = sum(1 for v in buggy if v["status"] == "convict")
    disc_kills = sum(
        1
        for v in buggy
        if v["status"] == "convict" and v.get("discriminates_clean_twin") is not False
    )
    bug_errors = sum(1 for v in buggy if v["status"] == "error")
    bug_runnable = len(buggy) - bug_errors

    clean_fp_slugs = sorted(v["pair_name"] for v in clean_pure if v["status"] == "convict")
    clean_err_slugs = sorted(v["pair_name"] for v in clean_pure if v["status"] == "error")
    clean_count = len(clean_pure)
    clean_runnable = clean_count - len(clean_err_slugs)

    wild_caught = sorted(
        v["pair_name"]
        for v in clean_all
        if v["pair_name"] in wild_set and v["status"] == "convict"
    )
    return {
        "n_pairs": n_pairs,
        "raw_kills": raw_kills,
        "disc_kills": disc_kills,
        "bug_errors": bug_errors,
        "bug_runnable": bug_runnable,
        "disc_ci_pct": list(_ci_pct(disc_kills, n_pairs)),
        "clean_count": clean_count,
        "clean_errors": len(clean_err_slugs),
        "clean_runnable": clean_runnable,
        "clean_fp": len(clean_fp_slugs),
        "clean_fp_slugs": clean_fp_slugs,
        "clean_fp_pct": round(100.0 * len(clean_fp_slugs) / clean_count, 1) if clean_count else 0.0,
        "clean_fp_runnable_pct": (
            round(100.0 * len(clean_fp_slugs) / clean_runnable, 1) if clean_runnable else 0.0
        ),
        "clean_fp_runnable_ci_pct": list(_ci_pct(len(clean_fp_slugs), clean_runnable)),
        "wild_caught_count": len(wild_caught),
        "wild_caught_slugs": wild_caught,
        "error_count": int(arm.get("error_count", 0)),
        "non_discriminating_convictions": int(arm.get("non_discriminating_convictions", 0)),
        "wall_seconds": round(float(arm.get("total_wall_seconds", 0.0)), 2),
        "input_tokens": int(arm.get("total_input_tokens", 0)),
        "output_tokens": int(arm.get("total_output_tokens", 0)),
    }


def _arm_map(rep: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(a["arm_name"]): a for a in rep.get("arms", [])}


def _disc_set(arm: dict[str, Any]) -> set[str]:
    return {
        str(v["pair_name"])
        for v in arm.get("verdicts", [])
        if v.get("is_buggy") is True
        and v.get("status") == "convict"
        and v.get("discriminates_clean_twin") is not False
    }


def _raw_set(arm: dict[str, Any]) -> set[str]:
    return {
        str(v["pair_name"])
        for v in arm.get("verdicts", [])
        if v.get("is_buggy") is True and v.get("status") == "convict"
    }


def analyze_v10(root: Path = ROOT) -> dict[str, Any]:
    v10 = root / "results" / "v10"
    v09 = root / "results" / "v09"
    v08 = root / "results" / "v08"

    # Load all 9 v1.0.0 campaign reports
    b08_codex = json.loads((v10 / "building_6/building6_v10_codex.json").read_text())
    b08_gemini = json.loads((v10 / "building_6/building6_v10_gemini4.json").read_text())
    b08_claude = json.loads((v10 / "building_6/building6_v10_claude55.json").read_text())

    r6_codex = json.loads((v10 / "real_papers_12_r6/real_papers12_r6_codex.json").read_text())
    r6_gemini = json.loads((v10 / "real_papers_12_r6/real_papers12_r6_gemini4.json").read_text())
    r6_claude = json.loads((v10 / "real_papers_12_r6/real_papers12_r6_claude55.json").read_text())

    r5_v10_codex = json.loads(
        (v10 / "real_papers_12_r5/real_papers12_r5_v10_codex.json").read_text()
    )
    r5_v10_gemini = json.loads(
        (v10 / "real_papers_12_r5/real_papers12_r5_v10_gemini4.json").read_text()
    )

    r40_v10_codex = json.loads((v10 / "real_papers_40/real_papers40_v10_codex.json").read_text())

    # Prior blind/sighted artifacts for exact stratified pooling
    r12b_blind_codex = json.loads(
        (v08 / "real_papers_12_blind/real_papers12_blind_codex.json").read_text()
    )
    r12b_blind_gemini = json.loads(
        (v08 / "real_papers_12_blind/real_papers12_blind_gemini4.json").read_text()
    )
    r5_blind_codex = json.loads(
        (v09 / "real_papers_12_r5/real_papers12_r5_codex.json").read_text()
    )
    r5_blind_gemini = json.loads(
        (v09 / "real_papers_12_r5/real_papers12_r5_gemini4.json").read_text()
    )
    r12b_v09_codex = json.loads(
        (v09 / "real_papers_12_blind/real_papers12_blind_v09_codex.json").read_text()
    )
    r12b_v09_gemini = json.loads(
        (v09 / "real_papers_12_blind/real_papers12_blind_v09_gemini4.json").read_text()
    )
    r40_v09_gemini = json.loads(
        (v09 / "real_papers_40/real_papers40_v09_gemini4.json").read_text()
    )

    all_v10_reports = [
        b08_codex,
        b08_gemini,
        b08_claude,
        r6_codex,
        r6_gemini,
        r6_claude,
        r5_v10_codex,
        r5_v10_gemini,
        r40_v10_codex,
    ]
    total_v10_receipts = sum(int(r["opaque_broker_receipts_verified"]) for r in all_v10_reports)
    assert all(r["git_dirty"] is False for r in all_v10_reports)
    assert all(r["sandboxed_precheck"] is True for r in all_v10_reports)

    # 1. RP12R6 3-lab blind analysis (strict clean=12 AND disclosing wild r6h02_river_ewmean)
    r6_arms_codex = _arm_map(r6_codex)
    r6_arms_gemini = _arm_map(r6_gemini)
    r6_arms_claude = _arm_map(r6_claude)
    r6_summary: dict[str, Any] = {
        "bank": "real_papers_12_r6",
        "tag": "blind",
        "n_pairs": 12,
        "git_commit": r6_codex["git_commit"],
        "receipts_codex": r6_codex["opaque_broker_receipts_verified"],
        "receipts_gemini4": r6_gemini["opaque_broker_receipts_verified"],
        "receipts_claude55": r6_claude["opaque_broker_receipts_verified"],
        "confirmed_wild_bugs_disclosed": CONFIRMED_WILD_BUGS_R6,
        "claude_quota_disclosure": (
            "Anthropic Claude Sonnet 5.5 via cli:agy completed H03_probes, H02_differential, "
            "and H08_blackbox_hunter with 0 errors before hitting the 5-hour third-party usage "
            "limit mid-way through H08_confirm_H10 (16 errors) and all 24 pipelines of "
            "H10_whitebox_hunter and baseline_llm_judge (recorded fail-loud as ERROR)."
        ),
        "cross_vendor_codex_vs_gemini4": compute_cross_vendor_blindness(r6_codex, r6_gemini)["arms"],
        "cross_vendor_codex_vs_claude55": compute_cross_vendor_blindness(r6_codex, r6_claude)["arms"],
        "cross_vendor_gemini4_vs_claude55": compute_cross_vendor_blindness(r6_gemini, r6_claude)["arms"],
        "arms": {},
    }
    for arm_name in r6_arms_codex:
        c_stat = _summarize_vendor_arm(
            r6_arms_codex[arm_name], n_pairs=12, confirmed_wild={}, spec_quirks={}
        )
        g_stat = _summarize_vendor_arm(
            r6_arms_gemini[arm_name], n_pairs=12, confirmed_wild={}, spec_quirks={}
        )
        a_stat = _summarize_vendor_arm(
            r6_arms_claude[arm_name], n_pairs=12, confirmed_wild={}, spec_quirks={}
        )
        u2_disc = len(_disc_set(r6_arms_codex[arm_name]) | _disc_set(r6_arms_gemini[arm_name]))
        u3_disc = len(
            _disc_set(r6_arms_codex[arm_name])
            | _disc_set(r6_arms_gemini[arm_name])
            | _disc_set(r6_arms_claude[arm_name])
        )
        u3_raw = len(
            _raw_set(r6_arms_codex[arm_name])
            | _raw_set(r6_arms_gemini[arm_name])
            | _raw_set(r6_arms_claude[arm_name])
        )
        r6_summary["arms"][arm_name] = {
            "codex": c_stat,
            "gemini4": g_stat,
            "claude55": a_stat,
            "union_2lab_disc": u2_disc,
            "union_3lab_disc": u3_disc,
            "union_3lab_raw": u3_raw,
        }

    # 2. RP12R5_v10 sighted summary
    r5_v10_summary: dict[str, Any] = {
        "bank": "real_papers_12_r5",
        "tag": "sighted",
        "n_pairs": 12,
        "git_commit": r5_v10_codex["git_commit"],
        "receipts_codex": r5_v10_codex["opaque_broker_receipts_verified"],
        "receipts_gemini4": r5_v10_gemini["opaque_broker_receipts_verified"],
        "unique_kills_over_h03_codex": r5_v10_codex.get("unique_kills_over_h03", {}),
        "unique_kills_over_h03_gemini4": r5_v10_gemini.get("unique_kills_over_h03", {}),
        "cross_vendor": compute_cross_vendor_blindness(r5_v10_codex, r5_v10_gemini)["arms"],
        "arms": {},
    }
    r5c_map = _arm_map(r5_v10_codex)
    r5g_map = _arm_map(r5_v10_gemini)
    for arm_name in r5c_map:
        r5_v10_summary["arms"][arm_name] = {
            "codex": _summarize_vendor_arm(
                r5c_map[arm_name], n_pairs=12, confirmed_wild={}, spec_quirks={}
            ),
            "gemini4": _summarize_vendor_arm(
                r5g_map[arm_name], n_pairs=12, confirmed_wild={}, spec_quirks={}
            ),
            "union_disc": len(_disc_set(r5c_map[arm_name]) | _disc_set(r5g_map[arm_name])),
            "union_raw": len(_raw_set(r5c_map[arm_name]) | _raw_set(r5g_map[arm_name])),
        }

    # 3. RP40_v10_codex sighted summary (paired with RP40_v09_gemini4 for dual-vendor reference)
    r40c_map = _arm_map(r40_v10_codex)
    r40g_map = _arm_map(r40_v09_gemini)
    r40_v10_summary: dict[str, Any] = {
        "bank": "real_papers_40",
        "tag": "sighted",
        "n_pairs": 40,
        "git_commit_codex": r40_v10_codex["git_commit"],
        "receipts_codex": r40_v10_codex["opaque_broker_receipts_verified"],
        "wall_seconds_codex": r40_v10_codex["total_wall_seconds"],
        "precheck_seconds_codex": r40_v10_codex["precheck_seconds"],
        "unique_kills_over_h03_codex_counts": {
            k: len(v) for k, v in r40_v10_codex.get("unique_kills_over_h03", {}).items()
        },
        "arms_codex_v10": {},
    }
    for arm_name in r40c_map:
        r40_v10_summary["arms_codex_v10"][arm_name] = _summarize_vendor_arm(
            r40c_map[arm_name],
            n_pairs=40,
            confirmed_wild=CONFIRMED_WILD_BUGS_40,
            spec_quirks=QUIRK_OR_SPEC_40,
        )

    # 4. Stratum 1: Strictly Unseen Blind 36 Real Papers (RP12B@v0.8 + RP12R5@v0.9 + RP12R6@v1.0)
    blind_36_arms: dict[str, Any] = {}
    for arm_name in (
        "H03_probes",
        "H02_differential",
        "H08_blackbox_hunter",
        "H08_confirm_H10",
        "H10_whitebox_hunter",
        "baseline_llm_judge",
    ):
        banks_pairs = [
            (r12b_blind_codex, r12b_blind_gemini, QUIRK_OR_SPEC_12_B),
            (r5_blind_codex, r5_blind_gemini, {}),
            (r6_codex, r6_gemini, {}),
        ]
        c_disc = c_raw = c_fp = c_cln = c_cln_err = c_bug_err = 0
        g_disc = g_raw = g_fp = g_cln = g_cln_err = g_bug_err = 0
        u_disc = u_raw = 0
        for rc, rg, quirks in banks_pairs:
            ac = _arm_map(rc)[arm_name]
            ag = _arm_map(rg)[arm_name]
            sc = _summarize_vendor_arm(ac, n_pairs=12, confirmed_wild={}, spec_quirks=quirks)
            sg = _summarize_vendor_arm(ag, n_pairs=12, confirmed_wild={}, spec_quirks=quirks)
            c_disc += sc["disc_kills"]
            c_raw += sc["raw_kills"]
            c_fp += sc["clean_fp"]
            c_cln += sc["clean_count"]
            c_cln_err += sc["clean_errors"]
            c_bug_err += sc["bug_errors"]
            g_disc += sg["disc_kills"]
            g_raw += sg["raw_kills"]
            g_fp += sg["clean_fp"]
            g_cln += sg["clean_count"]
            g_cln_err += sg["clean_errors"]
            g_bug_err += sg["bug_errors"]
            u_disc += len(_disc_set(ac) | _disc_set(ag))
            u_raw += len(_raw_set(ac) | _raw_set(ag))
        blind_36_arms[arm_name] = {
            "n_pairs": 36,
            "clean_total": c_cln,
            "codex": {
                "disc_kills": c_disc,
                "raw_kills": c_raw,
                "bug_runnable": 36 - c_bug_err,
                "clean_fp": c_fp,
                "clean_runnable": c_cln - c_cln_err,
                "clean_fp_runnable_pct": round(100.0 * c_fp / max(1, c_cln - c_cln_err), 1),
                "clean_fp_runnable_ci_pct": list(_ci_pct(c_fp, c_cln - c_cln_err)),
            },
            "gemini4": {
                "disc_kills": g_disc,
                "raw_kills": g_raw,
                "bug_runnable": 36 - g_bug_err,
                "clean_fp": g_fp,
                "clean_runnable": g_cln - g_cln_err,
                "clean_fp_runnable_pct": round(100.0 * g_fp / max(1, g_cln - g_cln_err), 1),
                "clean_fp_runnable_ci_pct": list(_ci_pct(g_fp, g_cln - g_cln_err)),
            },
            "union_2lab_disc": u_disc,
            "union_2lab_raw": u_raw,
        }

    # 5. Pooled H03 across ALL 76 real papers (4 disjoint banks: RP40_v10 + RP12B_v09 + RP12R5_v10 + RP12R6)
    h03_76_banks = [
        (r40_v10_codex, 40, CONFIRMED_WILD_BUGS_40, QUIRK_OR_SPEC_40),
        (r12b_v09_codex, 12, {}, {}),
        (r5_v10_codex, 12, {}, {}),
        (r6_codex, 12, {}, {}),
    ]
    h03_disc = h03_raw = h03_fp = h03_cln = h03_err = 0
    for rep, n_p, wilds, quirks in h03_76_banks:
        st = _summarize_vendor_arm(
            _arm_map(rep)["H03_probes"], n_pairs=n_p, confirmed_wild=wilds, spec_quirks=quirks
        )
        h03_disc += st["disc_kills"]
        h03_raw += st["raw_kills"]
        h03_fp += st["clean_fp"]
        h03_cln += st["clean_count"]
        h03_err += st["error_count"]

    # 6. B08 3-lab summary
    b08_summary: dict[str, Any] = {}
    for lbl, rep in [("codex", b08_codex), ("gemini4", b08_gemini), ("claude55", b08_claude)]:
        b08_summary[lbl] = {
            "wall_seconds": rep["total_wall_seconds"],
            "precheck_seconds": rep["precheck_seconds"],
            "receipts": rep["opaque_broker_receipts_verified"],
            "total_errors": sum(int(a["error_count"]) for a in rep["arms"]),
            "arms": {
                a["arm_name"]: {
                    "killed": (a["calibration"] or {}).get("killed"),
                    "clean_fp": (a["calibration"] or {}).get("clean_false_positives"),
                    "errors": a["error_count"],
                }
                for a in rep["arms"]
            },
        }

    pooled = {
        "schema_version": "1.0.0",
        "package_version": "1.0.0",
        "git_commit_v10": "9670335",
        "total_real_papers": 76,
        "total_real_pipelines": 152,
        "total_benchmarks_including_synthetic": 188,
        "v10_campaign_count": len(all_v10_reports),
        "v10_verified_opaque_receipts": total_v10_receipts,
        "b08_3lab": b08_summary,
        "rp12_r6_blind_3lab": r6_summary,
        "rp12_r5_v10_sighted": r5_v10_summary,
        "rp40_v10_codex_sighted": r40_v10_summary,
        "stratum_1_blind_36_unseen": blind_36_arms,
        "h03_zero_token_all_76_real_papers": {
            "n_papers": 76,
            "disc_kills": h03_disc,
            "raw_kills": h03_raw,
            "clean_count": h03_cln,
            "clean_fp": h03_fp,
            "clean_fp_pct": round(100.0 * h03_fp / h03_cln, 1),
            "clean_fp_ci_pct": list(_ci_pct(h03_fp, h03_cln)),
            "errors": h03_err,
        },
        "r40_v09_gemini4_reference": {
            arm_name: _summarize_vendor_arm(
                r40g_map[arm_name],
                n_pairs=40,
                confirmed_wild=CONFIRMED_WILD_BUGS_40,
                spec_quirks=QUIRK_OR_SPEC_40,
            )
            for arm_name in r40g_map
        },
        "r12b_v09_reference": {
            "codex": {
                arm_name: _summarize_vendor_arm(
                    _arm_map(r12b_v09_codex)[arm_name],
                    n_pairs=12,
                    confirmed_wild={},
                    spec_quirks={},
                )
                for arm_name in _arm_map(r12b_v09_codex)
            },
            "gemini4": {
                arm_name: _summarize_vendor_arm(
                    _arm_map(r12b_v09_gemini)[arm_name],
                    n_pairs=12,
                    confirmed_wild={},
                    spec_quirks={},
                )
                for arm_name in _arm_map(r12b_v09_gemini)
            },
        },
    }
    out_path = v10 / "pooled_summary_76_real_papers.json"
    out_path.write_text(json.dumps(pooled, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WROTE_POOLED_76 {out_path} v10_receipts={total_v10_receipts}")
    return pooled


if __name__ == "__main__":
    p = analyze_v10()
    print("\n=== STRATUM 1: BLIND 36 UNSEEN REAL PAPERS ===")
    for arm, st in p["stratum_1_blind_36_unseen"].items():
        c, g = st["codex"], st["gemini4"]
        print(
            f"  {arm:20s} | Codex disc={c['disc_kills']}/36 FP={c['clean_fp']}/{c['clean_runnable']} ({c['clean_fp_runnable_pct']}%) | "
            f"Gemini4 disc={g['disc_kills']}/{g['bug_runnable']} FP={g['clean_fp']}/{g['clean_runnable']} ({g['clean_fp_runnable_pct']}%) | "
            f"Union disc={st['union_2lab_disc']}/36 raw={st['union_2lab_raw']}/36"
        )
    h = p["h03_zero_token_all_76_real_papers"]
    print(f"\nH03 ALL 76 REAL PAPERS: disc={h['disc_kills']}/76 raw={h['raw_kills']}/76 clean_FP={h['clean_fp']}/{h['clean_count']} ({h['clean_fp_pct']}%, CI {h['clean_fp_ci_pct']}) err={h['errors']}")
