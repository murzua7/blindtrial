#!/usr/bin/env python3
"""Forensic analysis, pair-keyed cross-vendor blindness, and stratified 64-real-paper pooled
summary for BlindTrial v0.9.0 campaigns:
  1. `results/v09/real_papers_12_r5/` (12 brand-new unseen 4x3 domain-balanced papers, BLIND)
  2. `results/v09/real_papers_12_blind/` (12 prior unseen papers, SIGHTED v0.9.0 re-run)
  3. `results/v09/real_papers_40/` (40 real papers, SIGHTED v0.9.0 re-run)
  4. `results/v09/pooled_summary_64_real_papers.json` (strictly stratified: blind vs sighted)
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

QUIRK_OR_SPEC_40: dict[str, str] = {
    "h03_ballinari_aipw": "Upstream author caps over-threshold weights at literal trimming=0.25",
    "h16_gerber_diffdiff_dr": "Exogenous CSV propensity scores have mean(D-ps)!=0, giving dr_inf_mean=0.0020 vs 1e-6 tolerance",
}

QUIRK_OR_SPEC_12_B: dict[str, str] = {
    "bh02_agarwal_rliable": "Contract phrased median as sample median while upstream rliable computes median of per-task run means",
}


def _ci_pct(k: int, n: int) -> tuple[float, float]:
    lo, hi = clopper_pearson_ci(k, n)
    return round(lo * 100.0, 1), round(hi * 100.0, 1)


def _load_manifest(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return {row["slug"]: row for row in csv.DictReader(fh, delimiter="\t")}


def _analyze_bank(
    *,
    bank_label: str,
    codex_path: Path,
    gemini_path: Path,
    manifest_path: Path,
    confirmed_wild: dict[str, dict[str, str]],
    spec_quirks: dict[str, str],
    out_summary: Path,
    out_blindness: Path,
) -> dict[str, Any]:
    codex = json.loads(codex_path.read_text(encoding="utf-8"))
    gem = json.loads(gemini_path.read_text(encoding="utf-8"))
    manifest = _load_manifest(manifest_path)
    total_n = len(manifest)
    clean_slugs = sorted(set(manifest) - set(confirmed_wild) - set(spec_quirks))
    n_clean = len(clean_slugs)

    print(
        f"\n================ {bank_label} (N={total_n}, clean={n_clean}, "
        f"wild={len(confirmed_wild)}, quirk={len(spec_quirks)}) ================"
    )
    vendors_out: dict[str, Any] = {}
    for lab, d in (("codex", codex), ("gemini4", gem)):
        print(
            f"  {lab.upper()}: commit={d['git_commit']} dirty={d['git_dirty']} tag={d['blind_vs_sighted_tag']} "
            f"sb_pre={d.get('sandboxed_precheck')} pre_s={d.get('precheck_seconds', 0):.1f}s "
            f"wall={d['total_wall_seconds']:.1f}s receipts={d['opaque_broker_receipts_verified']}"
        )
        arms_out: dict[str, Any] = {}
        for a in d["arms"]:
            aname = a["arm_name"]
            vs = a["verdicts"]
            pl_raw = [v for v in vs if v["is_buggy"] and v["status"] == "convict"]
            pl_disc = [
                v
                for v in vs
                if v["is_buggy"]
                and v["status"] == "convict"
                and v.get("discriminates_clean_twin") is not False
            ]
            wild_all = [v for v in vs if not v["is_buggy"] and v["status"] == "convict"]
            wild_hits = sorted(
                v["pair_name"] for v in wild_all if v["pair_name"] in confirmed_wild
            )
            quirk_hits = sorted(
                v["pair_name"] for v in wild_all if v["pair_name"] in spec_quirks
            )
            clean_fp = sorted(
                v["pair_name"] for v in wild_all if v["pair_name"] in clean_slugs
            )
            clean_disc = sorted(
                v["pair_name"] for v in pl_disc if v["pair_name"] in clean_slugs
            )
            clean_raw = sorted(
                v["pair_name"] for v in pl_raw if v["pair_name"] in clean_slugs
            )
            errs = [
                {
                    "pair_name": v["pair_name"],
                    "is_buggy": v["is_buggy"],
                    "reason": v["reason"][:160],
                }
                for v in vs
                if v["status"] == "error"
            ]
            clean_err_slugs = sorted(
                v["pair_name"]
                for v in vs
                if not v["is_buggy"] and v["status"] == "error" and v["pair_name"] in clean_slugs
            )
            n_clean_runnable = n_clean - len(clean_err_slugs)
            lo_r, hi_r = _ci_pct(len(pl_raw), total_n)
            lo_d, hi_d = _ci_pct(len(pl_disc), total_n)
            lo_cd, hi_cd = _ci_pct(len(clean_disc), n_clean)
            lo_cfp, hi_cfp = _ci_pct(len(clean_fp), n_clean)
            lo_cfp_run, hi_cfp_run = (
                _ci_pct(len(clean_fp), n_clean_runnable) if n_clean_runnable > 0 else (0.0, 100.0)
            )

            by_auth: dict[str, Any] = {}
            for auth in ("human", "ai"):
                sub_n = sum(1 for r in manifest.values() if r["authorship"] == auth)
                ar = sum(1 for v in pl_raw if manifest[v["pair_name"]]["authorship"] == auth)
                ad = sum(1 for v in pl_disc if manifest[v["pair_name"]]["authorship"] == auth)
                aw = sum(1 for v in wild_all if manifest[v["pair_name"]]["authorship"] == auth)
                by_auth[auth] = {
                    "total": sub_n,
                    "planted_raw": ar,
                    "planted_disc": ad,
                    "wild_convictions": aw,
                }

            by_domain: dict[str, Any] = {}
            for dom in ("machine_learning", "econometrics", "agent_based_model"):
                dn = sum(1 for r in manifest.values() if r["domain"] == dom)
                dr = sum(1 for v in pl_raw if manifest[v["pair_name"]]["domain"] == dom)
                dd = sum(1 for v in pl_disc if manifest[v["pair_name"]]["domain"] == dom)
                by_domain[dom] = {"total": dn, "planted_raw": dr, "planted_disc": dd}

            by_fam: dict[str, Any] = {}
            for fam in ("evaluation_shortcut", "conservation_or_scale", "data_leakage", "formula_or_lag"):
                fn = sum(1 for r in manifest.values() if r["fault_family"] == fam)
                fr = sum(1 for v in pl_raw if manifest[v["pair_name"]]["fault_family"] == fam)
                fd = sum(1 for v in pl_disc if manifest[v["pair_name"]]["fault_family"] == fam)
                by_fam[fam] = {"total": fn, "planted_raw": fr, "planted_disc": fd}

            arms_out[aname] = {
                "planted_raw": len(pl_raw),
                "planted_raw_ci95": [lo_r, hi_r],
                "planted_disc": len(pl_disc),
                "planted_disc_ci95": [lo_d, hi_d],
                "total": total_n,
                "wild_convictions_total": len(wild_all),
                "confirmed_wild_bugs_caught": wild_hits,
                "spec_quirk_hits": quirk_hits,
                "clean_count": n_clean,
                "clean_errors": len(clean_err_slugs),
                "clean_error_slugs": clean_err_slugs,
                "clean_runnable": n_clean_runnable,
                "clean_planted_raw": len(clean_raw),
                "clean_planted_disc": len(clean_disc),
                "clean_planted_disc_ci95": [lo_cd, hi_cd],
                "clean_fp": len(clean_fp),
                "clean_fp_ci95": [lo_cfp, hi_cfp],
                "clean_fp_runnable_pct": (
                    round(len(clean_fp) / n_clean_runnable * 100.0, 1)
                    if n_clean_runnable > 0
                    else 0.0
                ),
                "clean_fp_runnable_ci95": [lo_cfp_run, hi_cfp_run],
                "clean_fp_slugs": clean_fp,
                "non_discriminating_convictions": int(a["non_discriminating_convictions"]),
                "error_count": int(a["error_count"]),
                "errors": errs,
                "wall_seconds": round(float(a["total_wall_seconds"]), 2),
                "input_tokens": int(a["total_input_tokens"]),
                "output_tokens": int(a["total_output_tokens"]),
                "by_authorship": by_auth,
                "by_domain": by_domain,
                "by_family": by_fam,
            }
            print(
                f"    {aname:20s}: raw={len(pl_raw):2d}/{total_n} ({len(pl_raw)/total_n*100:5.1f}%) "
                f"disc={len(pl_disc):2d}/{total_n} ({len(pl_disc)/total_n*100:5.1f}% [{lo_d:4.1f}%,{hi_d:4.1f}%]) | "
                f"clean({n_clean}): disc={len(clean_disc):2d}/{n_clean} FP={len(clean_fp):2d}/{n_clean} "
                f"({len(clean_fp)/n_clean*100:4.1f}% [{lo_cfp:4.1f}%,{hi_cfp:4.1f}%]) | "
                f"wild={len(wild_hits)}/{len(confirmed_wild)} quirk={len(quirk_hits)} err={a['error_count']} wall={a['total_wall_seconds']:.1f}s"
            )
            if clean_fp:
                print(f"      clean_FP: {clean_fp}")

        vendors_out[lab] = {
            "git_commit": d["git_commit"],
            "git_dirty": d["git_dirty"],
            "tag": d["blind_vs_sighted_tag"],
            "sandboxed_precheck": bool(d.get("sandboxed_precheck", False)),
            "precheck_seconds": round(float(d.get("precheck_seconds", 0.0)), 4),
            "wall_seconds": round(float(d["total_wall_seconds"]), 2),
            "opaque_receipts": int(d["opaque_broker_receipts_verified"]),
            "arms": arms_out,
        }

    xb = compute_cross_vendor_blindness(codex, gem)
    out_blindness.write_text(json.dumps(xb, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    raw_unions: dict[str, Any] = {}
    for arm_name in xb["arms"]:
        ca = next(a for a in codex["arms"] if a["arm_name"] == arm_name)
        ga = next(a for a in gem["arms"] if a["arm_name"] == arm_name)
        c_raw = {v["pair_name"] for v in ca["verdicts"] if v["is_buggy"] and v["status"] == "convict"}
        g_raw = {v["pair_name"] for v in ga["verdicts"] if v["is_buggy"] and v["status"] == "convict"}
        c_disc = {
            v["pair_name"]
            for v in ca["verdicts"]
            if v["is_buggy"] and v["status"] == "convict" and v.get("discriminates_clean_twin") is not False
        }
        g_disc = {
            v["pair_name"]
            for v in ga["verdicts"]
            if v["is_buggy"] and v["status"] == "convict" and v.get("discriminates_clean_twin") is not False
        }
        raw_unions[arm_name] = {
            "raw_union": len(c_raw | g_raw),
            "raw_union_ci95": list(_ci_pct(len(c_raw | g_raw), total_n)),
            "disc_union": len(c_disc | g_disc),
            "disc_union_ci95": list(_ci_pct(len(c_disc | g_disc), total_n)),
            "clean_disc_union": len((c_disc | g_disc) & set(clean_slugs)),
            "clean_disc_union_ci95": list(_ci_pct(len((c_disc | g_disc) & set(clean_slugs)), n_clean)),
        }

    print("  CROSS-VENDOR BLINDNESS (pair-keyed, discriminating):")
    for arm_name, rec in xb["arms"].items():
        ru = raw_unions[arm_name]
        print(
            f"    {arm_name:20s}: A={rec['vendor_a_kills']:2d}/{total_n} B={rec['vendor_b_kills']:2d}/{total_n} "
            f"disc_union={rec['union_kills']:2d}/{total_n} (raw_union={ru['raw_union']:2d}/{total_n}) "
            f"kappa={rec['cohens_kappa']:.4f} valid_kappa={rec['cohens_kappa_valid_only']:.4f}"
        )

    summary = {
        "bank": bank_label,
        "total_papers": total_n,
        "clean_count": n_clean,
        "confirmed_wild_bugs": confirmed_wild,
        "spec_quirks": spec_quirks,
        "vendors": vendors_out,
        "cross_vendor_blindness": xb["arms"],
        "cross_vendor_unions": raw_unions,
    }
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def _clean_errors_for_summary_arm(summary: dict[str, Any], lab: str, arm: str) -> int:
    rec = summary["vendors"][lab]["arms"][arm]
    if "clean_errors" in rec:
        return int(rec["clean_errors"])
    excluded = set(summary.get("confirmed_wild_bugs", {})) | set(summary.get("spec_quirks", {}))
    return sum(
        1
        for e in rec.get("errors", [])
        if not bool(e.get("is_buggy", False)) and str(e.get("pair_name", "")) not in excluded
    )


def _pool_banks(
    label: str,
    bank_summaries: list[dict[str, Any]],
    arms: tuple[str, ...],
) -> dict[str, Any]:
    """Pool raw integer counts across disjoint real-paper banks with exact Clopper-Pearson CIs."""
    total_papers = sum(int(s["total_papers"]) for s in bank_summaries)
    total_clean = sum(int(s["clean_count"]) for s in bank_summaries)
    out_vendors: dict[str, Any] = {}
    for lab in ("codex", "gemini4"):
        arm_pool: dict[str, Any] = {}
        for arm in arms:
            raw_k = sum(int(s["vendors"][lab]["arms"][arm]["planted_raw"]) for s in bank_summaries)
            disc_k = sum(int(s["vendors"][lab]["arms"][arm]["planted_disc"]) for s in bank_summaries)
            clean_disc = sum(
                int(s["vendors"][lab]["arms"][arm]["clean_planted_disc"]) for s in bank_summaries
            )
            clean_fp = sum(int(s["vendors"][lab]["arms"][arm]["clean_fp"]) for s in bank_summaries)
            clean_errs = sum(_clean_errors_for_summary_arm(s, lab, arm) for s in bank_summaries)
            clean_runnable = total_clean - clean_errs
            errs = sum(int(s["vendors"][lab]["arms"][arm]["error_count"]) for s in bank_summaries)
            arm_pool[arm] = {
                "planted_raw": raw_k,
                "planted_raw_pct": round(raw_k / total_papers * 100.0, 1),
                "planted_raw_ci95": list(_ci_pct(raw_k, total_papers)),
                "planted_disc": disc_k,
                "planted_disc_pct": round(disc_k / total_papers * 100.0, 1),
                "planted_disc_ci95": list(_ci_pct(disc_k, total_papers)),
                "total_papers": total_papers,
                "clean_planted_disc": clean_disc,
                "clean_planted_disc_ci95": list(_ci_pct(clean_disc, total_clean)),
                "clean_fp": clean_fp,
                "clean_fp_pct": round(clean_fp / total_clean * 100.0, 1),
                "clean_fp_ci95": list(_ci_pct(clean_fp, total_clean)),
                "clean_errors": clean_errs,
                "clean_runnable": clean_runnable,
                "clean_fp_runnable_pct": (
                    round(clean_fp / clean_runnable * 100.0, 1) if clean_runnable > 0 else 0.0
                ),
                "clean_fp_runnable_ci95": (
                    list(_ci_pct(clean_fp, clean_runnable)) if clean_runnable > 0 else [0.0, 100.0]
                ),
                "total_clean": total_clean,
                "error_count": errs,
            }
        out_vendors[lab] = arm_pool

    union_pool: dict[str, Any] = {}
    for arm in arms:
        u_raw = sum(int(s["cross_vendor_unions"][arm]["raw_union"]) for s in bank_summaries)
        u_disc = sum(int(s["cross_vendor_unions"][arm]["disc_union"]) for s in bank_summaries)
        u_cdisc = sum(int(s["cross_vendor_unions"][arm]["clean_disc_union"]) for s in bank_summaries)
        union_pool[arm] = {
            "raw_union": u_raw,
            "raw_union_pct": round(u_raw / total_papers * 100.0, 1),
            "raw_union_ci95": list(_ci_pct(u_raw, total_papers)),
            "disc_union": u_disc,
            "disc_union_pct": round(u_disc / total_papers * 100.0, 1),
            "disc_union_ci95": list(_ci_pct(u_disc, total_papers)),
            "clean_disc_union": u_cdisc,
            "clean_disc_union_ci95": list(_ci_pct(u_cdisc, total_clean)),
        }

    return {
        "stratum": label,
        "banks_included": [s["bank"] for s in bank_summaries],
        "total_papers": total_papers,
        "total_pipelines": total_papers * 2,
        "total_clean": total_clean,
        "vendors": out_vendors,
        "cross_vendor_unions": union_pool,
    }


def main() -> int:
    s_r5 = _analyze_bank(
        bank_label="real_papers_12_r5",
        codex_path=ROOT / "results/v09/real_papers_12_r5/real_papers12_r5_codex.json",
        gemini_path=ROOT / "results/v09/real_papers_12_r5/real_papers12_r5_gemini4.json",
        manifest_path=ROOT / "benchmarks_real12_r5/REAL12_R5_MANIFEST.tsv",
        confirmed_wild={},
        spec_quirks={},
        out_summary=ROOT / "results/v09/real_papers_12_r5/summary_real12_r5.json",
        out_blindness=ROOT / "results/v09/real_papers_12_r5/cross_vendor_blindness_real12_r5.json",
    )
    s_12b_v09 = _analyze_bank(
        bank_label="real_papers_12_blind_v09",
        codex_path=ROOT / "results/v09/real_papers_12_blind/real_papers12_blind_v09_codex.json",
        gemini_path=ROOT / "results/v09/real_papers_12_blind/real_papers12_blind_v09_gemini4.json",
        manifest_path=ROOT / "benchmarks_real12_blind/REAL12_MANIFEST.tsv",
        confirmed_wild={},
        spec_quirks={},
        out_summary=ROOT / "results/v09/real_papers_12_blind/summary_real12_blind_v09.json",
        out_blindness=ROOT / "results/v09/real_papers_12_blind/cross_vendor_blindness_real12_blind_v09.json",
    )
    s_40_v09 = _analyze_bank(
        bank_label="real_papers_40_v09",
        codex_path=ROOT / "results/v09/real_papers_40/real_papers40_v09_codex.json",
        gemini_path=ROOT / "results/v09/real_papers_40/real_papers40_v09_gemini4.json",
        manifest_path=ROOT / "benchmarks_real40/REAL40_MANIFEST.tsv",
        confirmed_wild=CONFIRMED_WILD_BUGS_40,
        spec_quirks=QUIRK_OR_SPEC_40,
        out_summary=ROOT / "results/v09/real_papers_40/summary_real40_v09.json",
        out_blindness=ROOT / "results/v09/real_papers_40/cross_vendor_blindness_real40_v09.json",
    )

    # Load first-pass truly blind v0.8.0 summary on real_papers_12_blind so we also report
    # the strictly BLIND 24-real-paper holdout stratum (real12_blind@v0.8.0 + real12_r5@v0.9.0)!
    s_12b_blind_v08 = json.loads(
        (ROOT / "results/v08/real_papers_12_blind/summary_real12_blind.json").read_text(encoding="utf-8")
    )
    common_arms_4 = ("H03_probes", "H02_differential", "H08_confirm_H10", "H10_whitebox_hunter")
    blind_arms_5 = (
        "H03_probes",
        "H02_differential",
        "H08_blackbox_hunter",
        "H08_confirm_H10",
        "H10_whitebox_hunter",
    )

    # Count total v0.9.0 live opaque bwrap receipts across all 8 JSONs
    b07_c = json.loads((ROOT / "results/v09/building_6/building6_v09_codex.json").read_text(encoding="utf-8"))
    b07_g = json.loads((ROOT / "results/v09/building_6/building6_v09_gemini4.json").read_text(encoding="utf-8"))
    total_v09_receipts = (
        int(b07_c["opaque_broker_receipts_verified"])
        + int(b07_g["opaque_broker_receipts_verified"])
        + int(s_r5["vendors"]["codex"]["opaque_receipts"])
        + int(s_r5["vendors"]["gemini4"]["opaque_receipts"])
        + int(s_12b_v09["vendors"]["codex"]["opaque_receipts"])
        + int(s_12b_v09["vendors"]["gemini4"]["opaque_receipts"])
        + int(s_40_v09["vendors"]["codex"]["opaque_receipts"])
        + int(s_40_v09["vendors"]["gemini4"]["opaque_receipts"])
    )

    # Compute matched 4-arm wall-clock comparisons (v0.8.0 vs v0.9.0) on real_papers_40
    s_40_v08 = json.loads(
        (ROOT / "results/v08/real_papers_40/summary_real40_v08.json").read_text(encoding="utf-8")
    )
    matched_wall_40: dict[str, Any] = {}
    for lab in ("codex", "gemini4"):
        w08 = round(
            sum(float(s_40_v08["vendors"][lab]["arms"][a]["wall_seconds"]) for a in common_arms_4),
            2,
        )
        w09 = round(
            sum(float(s_40_v09["vendors"][lab]["arms"][a]["wall_seconds"]) for a in common_arms_4),
            2,
        )
        matched_wall_40[lab] = {
            "v08_matched_4arm_wall_s": w08,
            "v09_matched_4arm_wall_s": w09,
            "delta_pct": round((w09 - w08) / w08 * 100.0, 1) if w08 > 0 else 0.0,
            "v08_total_5arm_wall_s": float(s_40_v08["vendors"][lab]["wall_seconds"]),
            "v09_total_4arm_wall_s": float(s_40_v09["vendors"][lab]["wall_seconds"]),
        }

    strata_map: dict[str, dict[str, Any]] = {
        "stratum_blind_24_unseen": _pool_banks(
            "blind_24_unseen (real12_blind@v0.8.0 + real12_r5@v0.9.0)",
            [s_12b_blind_v08, s_r5],
            blind_arms_5,
        ),
        "stratum_sighted_52_v09": _pool_banks(
            "sighted_52_v09 (real12_blind_v09 + real40_v09)",
            [s_12b_v09, s_40_v09],
            common_arms_4,
        ),
        "stratum_all_64_v09_mixed_disclosure": _pool_banks(
            "all_64_v09_mixed (12 blind + 52 sighted; disclosed stratified)",
            [s_r5, s_12b_v09, s_40_v09],
            common_arms_4,
        ),
    }

    pooled: dict[str, Any] = {
        "package_version": "0.9.0",
        "total_real_papers": 64,
        "total_real_pipelines": 128,
        "total_benchmarks_incl_synthetic": 164,
        "total_v09_opaque_bwrap_receipts": total_v09_receipts,
        "matched_4arm_wall_real40_v08_vs_v09": matched_wall_40,
        "strict_stratification_note": (
            "Blind and sighted banks are NEVER mixed into one headline. Stratum 1 pools strictly "
            "first-pass blind holdouts (real_papers_12_blind at v0.8.0 + real_papers_12_r5 at "
            "v0.9.0 = 24 unseen papers, 23 clean). Stratum 2 pools v0.9.0 sighted re-runs "
            "(real_papers_12_blind_v09 [12 clean after bh02 contract fix] + real_papers_40_v09 "
            "[33 clean] = 52 papers, 45 clean). Stratum 3 reports the full 64-paper v0.9.0 "
            "cross-bank inventory explicitly tagged as mixed (12 blind + 52 sighted, 57 clean) "
            "for transparency only."
        ),
        **strata_map,
    }
    out_pooled = ROOT / "results/v09/pooled_summary_64_real_papers.json"
    out_pooled.write_text(json.dumps(pooled, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"\n================ POOLED STRATIFIED SUMMARY "
        f"(total v0.9.0 receipts={total_v09_receipts}) ================"
    )
    print(f"  MATCHED 4-ARM REAL40 WALL: {json.dumps(matched_wall_40)}")
    for key, st in strata_map.items():
        print(f"  [{st['stratum']}] ({key}) N={st['total_papers']} clean={st['total_clean']}")
        for lab in ("codex", "gemini4"):
            for arm, rec in st["vendors"][lab].items():
                print(
                    f"    {lab:7s} {arm:20s}: raw={rec['planted_raw']:2d}/{st['total_papers']} "
                    f"disc={rec['planted_disc']:2d}/{st['total_papers']} "
                    f"({rec['planted_disc_pct']:5.1f}% {rec['planted_disc_ci95']}) "
                    f"clean_FP={rec['clean_fp']:2d}/{rec['clean_runnable']} runnable "
                    f"(/{st['total_clean']} tot, {rec['clean_fp_runnable_pct']:4.1f}% "
                    f"{rec['clean_fp_runnable_ci95']}) err={rec['error_count']}"
                )
        for arm, u in st["cross_vendor_unions"].items():
            print(
                f"    UNION   {arm:20s}: raw={u['raw_union']:2d}/{st['total_papers']} "
                f"({u['raw_union_pct']:5.1f}% {u['raw_union_ci95']}) "
                f"disc={u['disc_union']:2d}/{st['total_papers']} "
                f"({u['disc_union_pct']:5.1f}% {u['disc_union_ci95']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
