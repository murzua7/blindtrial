#!/usr/bin/env python3
"""Forensic analysis and pair-keyed cross-vendor blindness for BlindTrial v0.8.0 campaigns:
  1. `results/v08/real_papers_12_blind/` (12 unseen brand-new real papers, truly BLIND)
  2. `results/v08/real_papers_40/` (40 real papers, SIGHTED v0.8.0 re-run vs v0.7.0 baseline)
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

QUIRK_OR_SPEC_12: dict[str, str] = {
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

    print(f"\n================ {bank_label} (N={total_n}, clean={n_clean}, wild={len(confirmed_wild)}, quirk={len(spec_quirks)}) ================")
    vendors_out: dict[str, Any] = {}
    for lab, d in (("codex", codex), ("gemini4", gem)):
        print(
            f"  {lab.upper()}: commit={d['git_commit']} dirty={d['git_dirty']} tag={d['blind_vs_sighted_tag']} "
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
                {"pair_name": v["pair_name"], "is_buggy": v["is_buggy"], "reason": v["reason"][:160]}
                for v in vs
                if v["status"] == "error"
            ]
            lo_r, hi_r = _ci_pct(len(pl_raw), total_n)
            lo_d, hi_d = _ci_pct(len(pl_disc), total_n)
            lo_cd, hi_cd = _ci_pct(len(clean_disc), n_clean)
            lo_cfp, hi_cfp = _ci_pct(len(clean_fp), n_clean)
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
                "clean_planted_raw": len(clean_raw),
                "clean_planted_disc": len(clean_disc),
                "clean_planted_disc_ci95": [lo_cd, hi_cd],
                "clean_fp": len(clean_fp),
                "clean_fp_ci95": [lo_cfp, hi_cfp],
                "clean_fp_slugs": clean_fp,
                "non_discriminating_convictions": int(a["non_discriminating_convictions"]),
                "error_count": int(a["error_count"]),
                "errors": errs,
                "wall_seconds": round(float(a["total_wall_seconds"]), 2),
                "input_tokens": int(a["total_input_tokens"]),
                "output_tokens": int(a["total_output_tokens"]),
                "by_authorship": by_auth,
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
            "wall_seconds": round(float(d["total_wall_seconds"]), 2),
            "opaque_receipts": int(d["opaque_broker_receipts_verified"]),
            "arms": arms_out,
        }

    xb = compute_cross_vendor_blindness(codex, gem)
    out_blindness.write_text(json.dumps(xb, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Raw cross-vendor union too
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


def main() -> int:
    _analyze_bank(
        bank_label="real_papers_12_blind",
        codex_path=ROOT / "results/v08/real_papers_12_blind/real_papers12_blind_codex.json",
        gemini_path=ROOT / "results/v08/real_papers_12_blind/real_papers12_blind_gemini4.json",
        manifest_path=ROOT / "benchmarks_real12_blind/REAL12_MANIFEST.tsv",
        confirmed_wild={},
        spec_quirks=QUIRK_OR_SPEC_12,
        out_summary=ROOT / "results/v08/real_papers_12_blind/summary_real12_blind.json",
        out_blindness=ROOT / "results/v08/real_papers_12_blind/cross_vendor_blindness_real12_blind.json",
    )
    _analyze_bank(
        bank_label="real_papers_40_v08",
        codex_path=ROOT / "results/v08/real_papers_40/real_papers40_v08_codex.json",
        gemini_path=ROOT / "results/v08/real_papers_40/real_papers40_v08_gemini4.json",
        manifest_path=ROOT / "benchmarks_real40/REAL40_MANIFEST.tsv",
        confirmed_wild=CONFIRMED_WILD_BUGS_40,
        spec_quirks=QUIRK_OR_SPEC_40,
        out_summary=ROOT / "results/v08/real_papers_40/summary_real40_v08.json",
        out_blindness=ROOT / "results/v08/real_papers_40/cross_vendor_blindness_real40_v08.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
