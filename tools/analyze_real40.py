#!/usr/bin/env python3
"""Analyze and summarize the 40-paper real-world cross-vendor benchmark results
(`results/real_papers_40/`), computing pair-keyed cross-vendor blindness, Human-vs-AI
and 4-family Clopper-Pearson 95% CIs, and dumping every wild conviction for forensic audit.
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


def _load_manifest() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    with (ROOT / "benchmarks_real40" / "REAL40_MANIFEST.tsv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            out[row["slug"]] = row
    return out


def _ci_pct(k: int, n: int) -> tuple[float, float]:
    lo, hi = clopper_pearson_ci(k, n)
    return round(lo * 100.0, 1), round(hi * 100.0, 1)


def main() -> int:
    rdir = ROOT / "results" / "real_papers_40"
    codex = json.loads((rdir / "real_papers40_codex.json").read_text(encoding="utf-8"))
    gem = json.loads((rdir / "real_papers40_gemini4.json").read_text(encoding="utf-8"))
    manifest = _load_manifest()

    summary: dict[str, Any] = {"vendors": {}, "cross_vendor_raw": {}, "cross_vendor_disc": {}}

    for lab, d in (("codex", codex), ("gemini4", gem)):
        print(
            f"\n================ {lab.upper()} (git={d['git_commit']} dirty={d['git_dirty']} "
            f"backend={d['actual_backend']} receipts={d['opaque_broker_receipts_verified']} "
            f"wall={d['total_wall_seconds']}s) ================"
        )
        v_sum: dict[str, Any] = {
            "git_commit": d["git_commit"],
            "git_dirty": d["git_dirty"],
            "actual_backend": d["actual_backend"],
            "opaque_broker_receipts_verified": d["opaque_broker_receipts_verified"],
            "total_wall_seconds": d["total_wall_seconds"],
            "arms": {},
        }
        for a in d["arms"]:
            aname = a["arm_name"]
            vs = a["verdicts"]
            wild_vs = [v for v in vs if not v["is_buggy"]]
            pl_vs = [v for v in vs if v["is_buggy"]]
            pl_raw = [v for v in pl_vs if v["status"] == "convict"]
            pl_disc = [v for v in pl_raw if v.get("discriminates_clean_twin") is not False]
            wild_conv = [v for v in wild_vs if v["status"] == "convict"]
            errs = [v for v in vs if v["status"] == "error"]

            lo_d, hi_d = _ci_pct(len(pl_disc), 40)
            lo_r, hi_r = _ci_pct(len(pl_raw), 40)
            print(
                f"  ARM {aname:20s}: disc={len(pl_disc):2d}/40 ({len(pl_disc)*2.5:5.1f}%, "
                f"95%CI=[{lo_d:4.1f}%,{hi_d:4.1f}%]) | raw={len(pl_raw):2d}/40 ({len(pl_raw)*2.5:5.1f}%, "
                f"95%CI=[{lo_r:4.1f}%,{hi_r:4.1f}%]) | wild={len(wild_conv):2d}/40 | "
                f"non_disc={a['non_discriminating_convictions']:2d} | err={a['error_count']}"
            )
            arm_rec: dict[str, Any] = {
                "planted_disc": len(pl_disc),
                "planted_raw": len(pl_raw),
                "total_faults": 40,
                "planted_disc_ci95": [lo_d, hi_d],
                "planted_raw_ci95": [lo_r, hi_r],
                "wild_convictions": len(wild_conv),
                "non_discriminating": a["non_discriminating_convictions"],
                "error_count": a["error_count"],
                "total_input_tokens": a["total_input_tokens"],
                "total_output_tokens": a["total_output_tokens"],
                "by_authorship": {},
                "by_family": {},
            }
            for auth, pfx in (("human", "h"), ("ai", "a")):
                w_sub = [v for v in wild_conv if v["pair_name"].startswith(pfx)]
                pr_sub = [v for v in pl_raw if v["pair_name"].startswith(pfx)]
                pd_sub = [v for v in pl_disc if v["pair_name"].startswith(pfx)]
                er_sub = [v for v in errs if v["pair_name"].startswith(pfx)]
                ld, hd = _ci_pct(len(pd_sub), 20)
                lr, hr = _ci_pct(len(pr_sub), 20)
                arm_rec["by_authorship"][auth] = {
                    "wild_conv": len(w_sub),
                    "planted_raw": len(pr_sub),
                    "planted_raw_ci95": [lr, hr],
                    "planted_disc": len(pd_sub),
                    "planted_disc_ci95": [ld, hd],
                    "errors": len(er_sub),
                }
                print(
                    f"    {auth.upper():6s}(20): wild={len(w_sub):2d}/20 | "
                    f"planted_raw={len(pr_sub):2d}/20 ({len(pr_sub)*5:5.1f}%) | "
                    f"planted_disc={len(pd_sub):2d}/20 ({len(pd_sub)*5:5.1f}%) | err={len(er_sub)}"
                )
            for fam in ("evaluation_shortcut", "conservation_or_scale", "data_leakage", "formula_or_lag"):
                pr_f = [v for v in pl_raw if manifest[v["pair_name"]]["fault_family"] == fam]
                pd_f = [v for v in pl_disc if manifest[v["pair_name"]]["fault_family"] == fam]
                arm_rec["by_family"][fam] = {"planted_raw": len(pr_f), "planted_disc": len(pd_f), "total": 10}
            print("    FAMILIES(raw/disc of 10):", {k: f"{v['planted_raw']}/{v['planted_disc']}" for k, v in arm_rec["by_family"].items()})
            v_sum["arms"][aname] = arm_rec
        summary["vendors"][lab] = v_sum

    # Pair-keyed cross-vendor blindness (discriminating, standard BlindTrial compute_cross_vendor_blindness)
    xb = compute_cross_vendor_blindness(codex, gem)
    (rdir / "cross_vendor_blindness_real40.json").write_text(
        json.dumps(xb, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary["cross_vendor_disc"] = xb

    print("\n================ CROSS-VENDOR BLINDNESS (CLEAN-DISCRIMINATING) ================")
    for aname, row in xb["arms"].items():
        uk = int(row["union_kills"])
        tf = int(row["total_faults"])
        lo_u, hi_u = _ci_pct(uk, tf)
        print(
            f"  {aname:20s}: total={tf} codex={row['vendor_a_kills']} "
            f"gem4={row['vendor_b_kills']} union={uk}/{tf} "
            f"({uk/tf*100:.1f}%, 95%CI=[{lo_u}%,{hi_u}%]) both={row['joint_kills']} "
            f"shared_miss={row['shared_misses']} kappa={row['cohens_kappa']:.3f} "
            f"err_a={row['vendor_a_error_faults']} err_b={row['vendor_b_error_faults']}"
        )

    print("\n================ CROSS-VENDOR UNION (RAW PLANTED CONVICTIONS) ================")
    for aname in ("H08_blackbox_hunter", "H10_whitebox_hunter", "baseline_llm_judge"):
        ac = next(a for a in codex["arms"] if a["arm_name"] == aname)
        ag = next(a for a in gem["arms"] if a["arm_name"] == aname)
        kc = {v["pair_name"] for v in ac["verdicts"] if v["is_buggy"] and v["status"] == "convict"}
        kg = {v["pair_name"] for v in ag["verdicts"] if v["is_buggy"] and v["status"] == "convict"}
        all_p = sorted(manifest.keys())
        union = kc | kg
        both = kc & kg
        missed_both = sorted(set(all_p) - union)
        lo_u, hi_u = _ci_pct(len(union), 40)
        summary["cross_vendor_raw"][aname] = {
            "codex_raw": len(kc),
            "gemini4_raw": len(kg),
            "union_raw": len(union),
            "union_raw_ci95": [lo_u, hi_u],
            "both_raw": len(both),
            "shared_misses_raw": missed_both,
        }
        print(
            f"  {aname:20s}: codex={len(kc):2d}/40 gem4={len(kg):2d}/40 "
            f"union={len(union):2d}/40 ({len(union)*2.5:5.1f}%, 95%CI=[{lo_u}%,{hi_u}%]) "
            f"both={len(both):2d} missed_both={missed_both}"
        )

    print("\n================ ERRORS ACROSS BOTH LABS ================")
    for lab, d in (("codex", codex), ("gemini4", gem)):
        for a in d["arms"]:
            for v in a["verdicts"]:
                if v["status"] == "error":
                    print(f"  {lab:8s} {a['arm_name']:20s} {v['pair_name']:30s} buggy={v['is_buggy']} | {v['reason'][:140]}")

    print("\n================ ALL WILD UNMODIFIED CONVICTIONS (BOTH LABS) ================")
    wild_table: dict[str, dict[str, list[str]]] = {}
    for lab, d in (("codex", codex), ("gemini4", gem)):
        for a in d["arms"]:
            for v in a["verdicts"]:
                if not v["is_buggy"] and v["status"] == "convict":
                    tag = f"{lab}:{a['arm_name']}"
                    wild_table.setdefault(v["pair_name"], {}).setdefault(tag, []).append(
                        f"[{v.get('witness_name')}] {v.get('reason', '')[:160]}"
                    )
    for slug in sorted(wild_table.keys()):
        auth = manifest[slug]["authorship"].upper()
        print(f"\n  [{auth:5s}] {slug} ({len(wild_table[slug])} vendor-arm hits):")
        for tag, msgs in sorted(wild_table[slug].items()):
            for m in msgs:
                print(f"    - {tag:28s}: {m}")

    # Forensic decomposition: 5 confirmed genuine wild upstream bugs + 2 upstream quirk/spec nuances
    # leaving 33 truly clean unmodified wild papers.
    confirmed_wild_bugs = {
        "h01_kansoy_ai_economist": {
            "authorship": "human",
            "file": "01_main_results.py:44",
            "summary": "change() divides step-72 minus step-0 votes by totals[0] instead of rate(72)-rate(0) when abstentions differ",
        },
        "h05_mishkin_smoothness": {
            "authorship": "human",
            "file": "smoothness.py:38",
            "summary": "logistic_hessian omits / len(y) while logistic_loss and logistic_grad divide by len(y) (40x error on data.csv)",
        },
        "h10_jiang_npc_gzip": {
            "authorship": "human",
            "file": "npc_gzip/distance.py:126",
            "summary": "Distance._clm puts 1 - inside numerator: (1 - (ca + cb - cab)) / cab instead of 1 - (ca + cb - cab) / cab",
        },
        "a01_sakana_rl_lr": {
            "authorship": "ai",
            "file": "experiment.py:415,531",
            "summary": "best_val_loss=1e9 sentinel injects spurious +1e9 step-0 reward and +1e8 Q-value spike even on rising losses",
        },
        "a10_sakana_multistyle_gpt": {
            "authorship": "ai",
            "file": "experiment.py:248-252",
            "summary": "GPT.forward computes style_logits from final future token x[:, -1, :] and modulates all earlier positions 0..T-2",
        },
    }
    quirk_or_spec_nuance = {
        "h03_ballinari_aipw": "Upstream author intentionally caps over-threshold weights at literal trimming=0.25 instead of 0.25*sum",
        "h16_gerber_diffdiff_dr": "Exogenous CSV propensity scores have mean(D-ps)!=0, giving dr_inf_mean=0.0020 vs 1e-6 contract tolerance",
    }
    truly_clean_33 = sorted(set(manifest.keys()) - set(confirmed_wild_bugs) - set(quirk_or_spec_nuance))
    forensic: dict[str, Any] = {
        "confirmed_wild_bugs": confirmed_wild_bugs,
        "confirmed_wild_bugs_human": 3,
        "confirmed_wild_bugs_ai": 2,
        "confirmed_wild_bugs_total": 5,
        "quirk_or_spec_nuance": quirk_or_spec_nuance,
        "truly_clean_count": len(truly_clean_33),
        "on_truly_clean_33": {},
        "non_disc_planted_by_lab": {},
    }
    print("\n================ FORENSIC SPLIT: 33 TRULY CLEAN WILD PAPERS (excl. 5 confirmed wild bugs + 2 quirks) ================")
    for lab, d in (("codex", codex), ("gemini4", gem)):
        forensic["on_truly_clean_33"][lab] = {}
        forensic["non_disc_planted_by_lab"][lab] = {}
        print(f"  {lab.upper()}:")
        for a in d["arms"]:
            aname = a["arm_name"]
            vs = [v for v in a["verdicts"] if v["pair_name"] in truly_clean_33]
            wc = [v["pair_name"] for v in vs if not v["is_buggy"] and v["status"] == "convict"]
            pr = [v["pair_name"] for v in vs if v["is_buggy"] and v["status"] == "convict"]
            pd = [v["pair_name"] for v in vs if v["is_buggy"] and v["status"] == "convict" and v.get("discriminates_clean_twin") is not False]
            nd_all = [v["pair_name"] for v in a["verdicts"] if v["is_buggy"] and v["status"] == "convict" and v.get("discriminates_clean_twin") is False]
            wb_hits = [v["pair_name"] for v in a["verdicts"] if not v["is_buggy"] and v["status"] == "convict" and v["pair_name"] in confirmed_wild_bugs]
            lo_pd, hi_pd = _ci_pct(len(pd), len(truly_clean_33))
            lo_fp, hi_fp = _ci_pct(len(wc), len(truly_clean_33))
            forensic["on_truly_clean_33"][lab][aname] = {
                "planted_disc": len(pd),
                "planted_raw": len(pr),
                "total": len(truly_clean_33),
                "planted_disc_ci95": [lo_pd, hi_pd],
                "clean_fp": len(wc),
                "clean_fp_ci95": [lo_fp, hi_fp],
                "clean_fp_slugs": sorted(wc),
                "confirmed_wild_bugs_caught": sorted(wb_hits),
            }
            forensic["non_disc_planted_by_lab"][lab][aname] = sorted(nd_all)
            print(
                f"    {aname:20s}: disc={len(pd):2d}/33 ({len(pd)/33*100:5.1f}%, CI=[{lo_pd:4.1f}%,{hi_pd:4.1f}%]) | "
                f"clean_FP={len(wc):2d}/33 ({len(wc)/33*100:5.1f}%, CI=[{lo_fp:4.1f}%,{hi_fp:4.1f}%]) | "
                f"wild_bugs_caught={len(wb_hits)}/5 {sorted(wb_hits)}"
            )
            if nd_all:
                print(f"      non_disc_planted ({len(nd_all)}): {sorted(nd_all)}")

    # Cross-vendor union on the 33 truly clean papers
    forensic["cross_vendor_truly_clean_33"] = {}
    print("  CROSS-VENDOR UNION ON 33 TRULY CLEAN PAPERS:")
    for aname in ("H08_blackbox_hunter", "H10_whitebox_hunter", "baseline_llm_judge"):
        ac = next(a for a in codex["arms"] if a["arm_name"] == aname)
        ag = next(a for a in gem["arms"] if a["arm_name"] == aname)
        dc = {v["pair_name"] for v in ac["verdicts"] if v["pair_name"] in truly_clean_33 and v["is_buggy"] and v["status"] == "convict" and v.get("discriminates_clean_twin") is not False}
        dg = {v["pair_name"] for v in ag["verdicts"] if v["pair_name"] in truly_clean_33 and v["is_buggy"] and v["status"] == "convict" and v.get("discriminates_clean_twin") is not False}
        u = dc | dg
        lo_u, hi_u = _ci_pct(len(u), len(truly_clean_33))
        forensic["cross_vendor_truly_clean_33"][aname] = {
            "codex_disc": len(dc),
            "gemini4_disc": len(dg),
            "union_disc": len(u),
            "total": len(truly_clean_33),
            "union_ci95": [lo_u, hi_u],
            "missed_both": sorted(set(truly_clean_33) - u),
        }
        print(
            f"    {aname:20s}: codex={len(dc):2d}/33 gem4={len(dg):2d}/33 "
            f"union={len(u):2d}/33 ({len(u)/33*100:5.1f}%, CI=[{lo_u:4.1f}%,{hi_u:4.1f}%]) "
            f"missed_both={sorted(set(truly_clean_33) - u)}"
        )

    summary["forensic"] = forensic
    (rdir / "real_papers40_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nWROTE {rdir / 'real_papers40_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
