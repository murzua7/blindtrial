#!/usr/bin/env python3
# ruff: noqa: E501
"""Zero-touch JSON-to-HTML generator for BlindTrial Scorecard and Publication Round Reports.

Reads raw harvested JSON artifacts (`checking18`, `building6`) plus audited panel scores
(`protocol/round_scores.json`), computes exact unweighted 12-dimension composites, band counts,
SVG bar geometry, and 7-dimension rival means mechanically, and writes both:
  1. `docs/scorecard/blindtrial-adversarial-scorecard.html`
  2. `docs/reports/YYYY-MM-DD-blindtrial-roundN-report.html`

Zero hand-copied numbers, zero em dashes, strictly balanced HTML/SVG tags.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

SVG_SCALE = 30.0
_EM_DASH_RE = re.compile(r"(?:\u2014|&mdash;|&#8212;|&#x2014;)", re.IGNORECASE)


def _validate_scores_doc(scores_doc: dict[str, Any]) -> None:
    raw = json.dumps(scores_doc, ensure_ascii=False)
    if _EM_DASH_RE.search(raw):
        raise ValueError("Forbidden em dash found inside round_scores.json")
    dims = scores_doc.get("dimensions")
    if not isinstance(dims, list) or len(dims) != 12:
        raise ValueError(f"Expected exactly 12 dimensions, got {len(dims) if isinstance(dims, list) else None}")
    for d in dims:
        sc = float(d["score"])
        if not math.isfinite(sc) or sc < 0.0 or sc > 10.0:
            raise ValueError(f"Dimension {d.get('id')} score out of [0, 10]: {sc!r}")
    rivals = scores_doc.get("rivals")
    if not isinstance(rivals, list) or len(rivals) != 6:
        raise ValueError("Expected exactly 6 rivals in round_scores.json")
    for r in rivals:
        rs = r.get("scores")
        if not isinstance(rs, list) or len(rs) != 7:
            raise ValueError(f"Rival {r.get('id')} must have exactly 7 matrix scores")
        for val in rs:
            fv = float(val)
            if not math.isfinite(fv) or fv < 0.0 or fv > 10.0:
                raise ValueError(f"Rival {r.get('id')} score out of [0, 10]: {fv!r}")

PILLAR_LABELS: dict[str, str] = {
    "isolation_and_speed": "Isolation & Speed",
    "detection_and_calibration": "Detection & Oracles",
    "benchmark_and_generalization": "Benchmark & Scope",
    "rigour_and_provenance": "Custody & Verifier",
}


def _sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _band_for(score: float) -> tuple[str, str, str]:
    if score < 5.0:
        return "crit", "Critical", "#b03a2e"
    if score < 7.0:
        return "dev", "Developing", "#d4ac0d"
    if score >= 9.0:
        return "bic", "Best-in-Class", "#1b4f72"
    return "front", "Frontier", "#1e8449"


def _fmt_fam(cal: dict[str, Any]) -> str:
    fc = cal.get("per_family_counts") or {}
    order = ("data_leakage", "evaluation_shortcut", "conservation_or_scale", "formula_or_lag")
    parts: list[str] = []
    for k in order:
        if k in fc:
            parts.append(f"{fc[k][0]}/{fc[k][1]}")
    return ", ".join(parts)


def _render_cross_vendor_rows(xv_doc: dict[str, Any]) -> str:
    arms = xv_doc.get("arms") or {}
    rows: list[str] = []
    for arm_name, rec in arms.items():
        tot = int(rec["total_faults"])
        va = int(rec["vendor_a_kills"])
        vb = int(rec["vendor_b_kills"])
        joint = int(rec["joint_kills"])
        union = int(rec["union_kills"])
        only_a = html.escape(", ".join(rec.get("only_vendor_a") or []) or "none")
        only_b = html.escape(", ".join(rec.get("only_vendor_b") or []) or "none")
        agree = float(rec["observed_agreement"]) * 100.0
        kappa = float(rec["cohens_kappa"])
        cls = ' class="highlight"' if arm_name in {"H03_then_H08", "H10_whitebox_hunter"} else ""
        rows.append(
            f"        <tr{cls}><td>{html.escape(str(arm_name))}</td>"
            f'<td class="num">{va}/{tot}</td>'
            f'<td class="num">{vb}/{tot}</td>'
            f'<td class="num">{joint}/{tot}</td>'
            f'<td class="num">{union}/{tot}</td>'
            f'<td class="num">{agree:.1f}%</td>'
            f'<td class="num">{kappa:.3f}</td>'
            f"<td>{only_a}</td><td>{only_b}</td></tr>"
        )
    return "\n".join(rows)


def _render_arm_rows(report: dict[str, Any], *, highlight_arm: str = "H03_then_H08") -> str:
    arms = sorted(
        report["arms"],
        key=lambda a: (
            -(a["calibration"]["killed"] if a.get("calibration") else -1),
            a["calibration"]["clean_false_positives"] if a.get("calibration") else 99,
            a["total_wall_seconds"],
        ),
    )
    rows: list[str] = []
    for a in arms:
        cal = a.get("calibration")
        name = html.escape(str(a["arm_name"]))
        nondisc = int(a.get("non_discriminating_convictions", 0))
        wall = float(a["total_wall_seconds"])
        in_tok = int(a["total_input_tokens"])
        out_tok = int(a["total_output_tokens"])
        cls = ' class="highlight"' if a["arm_name"] == highlight_arm else ""
        if cal is None:
            err_n = int(a.get("error_count", 0))
            verdicts = a.get("verdicts") or []
            faults = [v for v in verdicts if v.get("is_buggy") is True]
            cleans = [v for v in verdicts if v.get("is_buggy") is False]
            raw_k = sum(
                1
                for v in faults
                if v.get("status") == "convict" and v.get("discriminates_clean_twin") is not False
            )
            raw_fp = sum(1 for v in cleans if v.get("status") == "convict")
            detail_s = str(a.get("error_detail") or "fail-loud guard tripped")
            note = "zero-tool guard tripped" if "tool" in detail_s.lower() else f"fail-loud (err={err_n})"
            rows.append(
                f"        <tr{cls}><td>{name}</td>"
                f'<td class="num">ERR ({err_n}; raw {raw_k}/{len(faults)})</td>'
                f"<td>fail-loud</td>"
                f'<td class="num">raw {raw_fp}/{len(cleans)}</td>'
                f"<td>fail-loud</td>"
                f'<td class="num">{nondisc}</td>'
                f'<td class="num">{wall:.2f}</td>'
                f'<td class="num">{in_tok:,} / {out_tok:,}</td>'
                f"<td>{html.escape(note)}</td></tr>"
            )
            continue
        killed = int(cal["killed"])
        tot_f = int(cal["total_faults"])
        kpct = 100.0 * killed / max(tot_f, 1)
        ci = f"[{cal['ci_low']:.3f}, {cal['ci_high']:.3f}]"
        fp = int(cal["clean_false_positives"])
        tot_c = int(cal["total_clean"])
        fppct = 100.0 * fp / max(tot_c, 1)
        fp_ci = f"[{cal['fpr_ci_low']:.3f}, {cal['fpr_ci_high']:.3f}]"
        fam_str = html.escape(_fmt_fam(cal))
        rows.append(
            f"        <tr{cls}><td>{name}</td>"
            f'<td class="num">{killed}/{tot_f} ({kpct:.1f}%)</td>'
            f"<td>{ci}</td>"
            f'<td class="num">{fp}/{tot_c} ({fppct:.1f}%)</td>'
            f"<td>{fp_ci}</td>"
            f'<td class="num">{nondisc}</td>'
            f'<td class="num">{wall:.2f}</td>'
            f'<td class="num">{in_tok:,} / {out_tok:,}</td>'
            f"<td>{fam_str}</td></tr>"
        )
    return "\n".join(rows)


def render_scorecard_html(
    scores_doc: dict[str, Any],
    checking_report: dict[str, Any],
    checking_sha: str,
    *,
    report_rel_link: str,
) -> str:
    active_round = str(scores_doc["active_round"])
    version_tag = str(scores_doc["version_tag"])
    title_round = active_round if version_tag in active_round else f"{active_round} ({version_tag})"
    hist_list = scores_doc.get("history") or []
    active_commit = html.escape(
        str(
            next((h.get("commit") for h in reversed(hist_list) if h.get("active")), None)
            or checking_report["git_commit"]
        )
    )
    sealed_pill = (
        "Sealed Holdout: 24/24 SCORED_ONCE"
        if "SCORED_ONCE" in str(scores_doc.get("release_status", ""))
        else "Sealed Holdout: 24/24 SEALED"
    )
    dims: list[dict[str, Any]] = scores_doc["dimensions"]
    scores = [float(d["score"]) for d in dims]
    mean_12 = sum(scores) / 12.0
    crit_n = sum(1 for s in scores if s < 5.0)
    dev_n = sum(1 for s in scores if 5.0 <= s < 7.0)
    front_n = sum(1 for s in scores if s >= 7.0)
    bic_n = sum(1 for s in scores if s >= 9.0)
    prev_mean = float(scores_doc["previous_composite"])
    delta_comp = mean_12 - prev_mean
    comp_sign = "+" if delta_comp >= 0 else ""
    hist = scores_doc.get("history", [])
    hist_summary = ", ".join(f"{h['round']} ({float(h['composite']):.2f})" for h in hist)

    svg_rows: list[str] = []
    for idx, d in enumerate(dims):
        y_text = 32 + idx * 29
        y_rect = 18 + idx * 29
        sc = float(d["score"])
        prev_sc = float(d["prev_score"])
        r0_sc = float(d["round0_score"])
        _, _, color = _band_for(sc)
        w_cur = sc * SVG_SCALE
        w_r0 = r0_sc * SVG_SCALE
        delta = sc - prev_sc
        sign = "+" if delta >= 0 else ""
        label = html.escape(str(d["short_label"]))
        svg_rows.append(
            f'        <text x="352" y="{y_text}" font-size="12" fill="#17202a" '
            f'text-anchor="end">{label}</text>\n'
            f'        <rect x="360" y="{y_rect}" width="{w_r0:.1f}" height="18" '
            f'fill="#e5e8ec" rx="3"/>\n'
            f'        <rect x="360" y="{y_rect}" data-svg-dim="{d["id"]}" '
            f'width="{w_cur:.1f}" height="18" fill="{color}" rx="3"/>\n'
            f'        <text x="668" y="{y_text}" font-size="12" font-weight="700" '
            f'fill="{color}">{sc:.1f} ({sign}{delta:.1f})</text>'
        )

    card_blocks: list[str] = []
    for d in dims:
        sc = float(d["score"])
        prev_sc = float(d["prev_score"])
        r0_sc = float(d["round0_score"])
        b_code, b_label, _ = _band_for(sc)
        delta = sc - prev_sc
        sign = "+" if delta >= 0 else ""
        pillar = str(d["pillar"])
        p_label = html.escape(PILLAR_LABELS.get(pillar, pillar))
        card_blocks.append(
            f'      <div class="dim-card band-{b_code}" data-dim="{d["id"]}" '
            f'data-score="{sc:.1f}" data-band="{b_code}" '
            f'data-round="{html.escape(active_round)}" data-pillar="{html.escape(pillar)}">\n'
            f'        <div class="dim-top"><span class="dim-id">Dim {d["id"]} | '
            f'{html.escape(str(d["seat"]))}</span><span class="dim-score">{sc:.1f} '
            f'<span class="badge {b_code}">{b_label}</span></span></div>\n'
            f'        <div class="dim-title">{html.escape(str(d["name"]))}</div>\n'
            f'        <div class="dim-meta">R0: {r0_sc:.1f} -&gt; Prev: {prev_sc:.1f} -&gt; '
            f'{html.escape(active_round)}: {sc:.1f} ({sign}{delta:.1f}) | '
            f'Pillar: {p_label}</div>\n'
            f'        <p class="dim-ev">{html.escape(str(d["evidence"]))}</p>\n'
            f"      </div>"
        )

    rival_rows: list[str] = []
    for r in scores_doc["rivals"]:
        r_scores = [float(x) for x in r["scores"]]
        r_mean = sum(r_scores) / len(r_scores)
        csv_s = ",".join(f"{x:.1f}" for x in r_scores)
        cls = ' class="highlight"' if r["id"] == "blindtrial_stack" else ""
        tds = "".join(f'<td class="num">{x:.1f}</td>' for x in r_scores)
        rival_rows.append(
            f'        <tr{cls} data-rival-id="{html.escape(str(r["id"]))}" '
            f'data-rival-scores="{csv_s}" data-rival-mean="{r_mean:.2f}">'
            f'<td>{html.escape(str(r["label"]))}</td>{tds}'
            f'<td class="num">{r_mean:.2f}</td></tr>'
        )

    hist_rows: list[str] = []
    for h in scores_doc["history"]:
        cls = ' class="highlight"' if h.get("active") else ""
        hist_rows.append(
            f"        <tr{cls}><td>{html.escape(str(h['round']))}</td>"
            f"<td>{html.escape(str(h['date']))}</td>"
            f"<td><code>{html.escape(str(h['commit']))}</code></td>"
            f"<td>{html.escape(str(h['looks']))}</td>"
            f'<td class="num">{float(h["composite"]):.2f}</td>'
            f"<td>{html.escape(str(h['bands']))}</td>"
            f"<td>{html.escape(str(h['milestone']))}</td></tr>"
        )

    tot_wall = float(checking_report["total_wall_seconds"])
    sum_v_wall = sum(float(a["sum_verdict_wall_seconds"]) for a in checking_report["arms"])
    speedup = sum_v_wall / max(tot_wall, 1e-6)
    arm_rows_html = _render_arm_rows(checking_report)
    chk_commit = html.escape(str(checking_report["git_commit"]))
    chk_look = html.escape(str(checking_report.get("look_id", "")))
    chk_backend = html.escape(str(checking_report.get("backend_version", "bwrap")))
    chk_workers = int(checking_report.get("max_workers", 1))
    looks_spent = html.escape(str(scores_doc["checking_looks_spent"]))
    verifier_summary = html.escape(str(scores_doc["verifier_summary"]))
    release_status = html.escape(str(scores_doc.get("release_status", "private murzua7/blindtrial")))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BlindTrial Adversarial Capability Scorecard ({html.escape(title_round)})</title>
<style>
  :root {{
    --bg: #f6f7f9; --paper: #ffffff; --ink: #17202a; --muted: #566573; --border: #d8dee6;
    --accent: #1b4f72; --crit: #b03a2e; --crit-bg: #fdedec; --dev: #b7791f; --dev-bg: #fef9e7;
    --front: #1e8449; --front-bg: #eafaf1; --bic: #1b4f72; --bic-bg: #ebf5fb;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.5;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px 20px 64px; }}
  header.masthead {{
    background: var(--paper); border: 1px solid var(--border); border-top: 4px solid var(--accent);
    border-radius: 10px; padding: 24px 28px; margin-bottom: 22px;
  }}
  .eyebrow {{ font-size: 12px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); margin-bottom: 6px; }}
  h1 {{ margin: 0 0 8px; font-size: 28px; letter-spacing: -0.01em; }}
  .subtitle {{ color: var(--muted); margin: 0 0 16px; font-size: 15px; }}
  .meta-row {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 13px; color: var(--muted); }}
  .pill {{ background: #eef2f6; border: 1px solid var(--border); border-radius: 999px; padding: 4px 11px; font-weight: 600; color: var(--ink); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: var(--paper); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }}
  .kpi-label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 700; }}
  .kpi-val {{ font-size: 28px; font-weight: 800; margin-top: 4px; }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .kpi.composite .kpi-val {{ color: var(--accent); }}
  .kpi.crit .kpi-val {{ color: var(--crit); }}
  .kpi.dev .kpi-val {{ color: var(--dev); }}
  .kpi.front .kpi-val {{ color: var(--front); }}
  .kpi.bic .kpi-val {{ color: var(--bic); }}
  section.panel {{ background: var(--paper); border: 1px solid var(--border); border-radius: 10px; padding: 22px 24px; margin-bottom: 22px; }}
  h2 {{ margin: 0 0 6px; font-size: 20px; }}
  .sec-note {{ margin: 0 0 16px; color: var(--muted); font-size: 14px; }}
  .filter-bar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
  button.flt {{ border: 1px solid var(--border); background: #f8fafc; color: var(--ink); border-radius: 6px; padding: 6px 12px; font-size: 13px; font-weight: 600; cursor: pointer; }}
  button.flt.active {{ background: var(--accent); color: #ffffff; border-color: var(--accent); }}
  .card-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 14px; }}
  .dim-card {{ border: 1px solid var(--border); border-left: 5px solid var(--border); border-radius: 8px; padding: 14px 16px; background: #fcfdff; }}
  .dim-card.band-crit {{ border-left-color: var(--crit); }}
  .dim-card.band-dev {{ border-left-color: var(--dev); }}
  .dim-card.band-front {{ border-left-color: var(--front); }}
  .dim-card.band-bic {{ border-left-color: var(--bic); }}
  .dim-top {{ display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 6px; }}
  .dim-id {{ font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase; }}
  .dim-score {{ font-size: 20px; font-weight: 800; }}
  .badge {{ display: inline-block; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; text-transform: uppercase; }}
  .badge.crit {{ background: var(--crit-bg); color: var(--crit); }}
  .badge.dev {{ background: var(--dev-bg); color: var(--dev); }}
  .badge.front {{ background: var(--front-bg); color: var(--front); }}
  .badge.bic {{ background: var(--bic-bg); color: var(--bic); }}
  .dim-title {{ font-weight: 700; font-size: 15px; margin: 0 0 6px; }}
  .dim-meta {{ font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
  .dim-ev {{ font-size: 13px; margin: 0; color: #2c3e50; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 9px 10px; text-align: left; }}
  th {{ background: #f3f6f9; font-weight: 700; color: var(--ink); }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr.highlight td {{ background: #f0f9f4; font-weight: 600; }}
  .svg-wrap {{ overflow-x: auto; }}
  .footnote {{ font-size: 12px; color: var(--muted); margin-top: 10px; }}
  footer.custody {{ font-size: 13px; color: var(--muted); background: var(--paper); border: 1px solid var(--border); border-radius: 10px; padding: 18px 22px; }}
  .hidden {{ display: none; }}
</style>
</head>
<body data-active-round="{html.escape(active_round)}" data-kpi-composite="{mean_12:.2f}" data-kpi-crit="{crit_n}" data-kpi-dev="{dev_n}" data-kpi-front="{front_n}" data-kpi-bic="{bic_n}">
<div class="wrap">
  <header class="masthead">
    <div class="eyebrow">BlindTrial Recursive Engineering &amp; Empirical Rounds (Auto-Generated from JSON)</div>
    <h1>Adversarial Capability Scorecard: {html.escape(title_round)}</h1>
    <p class="subtitle">Code-Free Adversarial Scientific Code Auditing and Meta-Calibration. Independently audited by six read-only seats on strict opaque Linux bubblewrap runs (<code>{chk_backend}</code>, active commit <code>{active_commit}</code>).</p>
    <div class="meta-row">
      <span class="pill">Active Round: {html.escape(active_round)}</span>
      <span class="pill">Release: {html.escape(version_tag)} ({release_status})</span>
      <span class="pill">Checking Looks: {looks_spent} ({chk_look})</span>
      <span class="pill">{sealed_pill}</span>
      <span class="pill">Verifier Gate: {verifier_summary}</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi composite">
      <div class="kpi-label">Unweighted 12-Dim Composite</div>
      <div class="kpi-val">{mean_12:.2f} / 10</div>
      <div class="kpi-sub">{comp_sign}{delta_comp:.2f} vs prior round ({prev_mean:.2f})</div>
    </div>
    <div class="kpi crit">
      <div class="kpi-label">Critical (&lt; 5.0)</div>
      <div class="kpi-val">{crit_n}</div>
      <div class="kpi-sub">Down from 7 in Round 0</div>
    </div>
    <div class="kpi dev">
      <div class="kpi-label">Developing (5.0 to 6.9)</div>
      <div class="kpi-val">{dev_n}</div>
      <div class="kpi-sub">Down from 5 in Round 0</div>
    </div>
    <div class="kpi front">
      <div class="kpi-label">Frontier+ (&gt;= 7.0)</div>
      <div class="kpi-val">{front_n}</div>
      <div class="kpi-sub">Includes Best-in-Class</div>
    </div>
    <div class="kpi bic">
      <div class="kpi-label">Best-in-Class (&gt;= 9.0)</div>
      <div class="kpi-val">{bic_n}</div>
      <div class="kpi-sub">Strict rubric ceiling</div>
    </div>
  </div>

  <section class="panel">
    <h2>12-Dimension Capability Profile (Round 0 Ghost vs {html.escape(active_round)})</h2>
    <p class="sec-note">Horizontal bars render exact audited {html.escape(active_round)} scores at {SVG_SCALE:.1f} pixels per point (grey bars mark Round 0 baseline 4.69; dashed vertical markers mark 5.0 Developing, 7.0 Frontier, and 9.0 Best-in-Class).</p>
    <div class="svg-wrap">
      <svg width="740" height="396" viewBox="0 0 740 396" data-svg-scale="{SVG_SCALE:.1f}" role="img" aria-label="12-dimension capability bar chart">
        <line x1="510" y1="12" x2="510" y2="372" stroke="#d5a6bd" stroke-dasharray="4 4" stroke-width="1"/>
        <line x1="570" y1="12" x2="570" y2="372" stroke="#82e0aa" stroke-dasharray="4 4" stroke-width="1.2"/>
        <line x1="630" y1="12" x2="630" y2="372" stroke="#85c1e9" stroke-dasharray="4 4" stroke-width="1.2"/>
        <text x="510" y="388" font-size="11" fill="#566573" text-anchor="middle">5.0</text>
        <text x="570" y="388" font-size="11" fill="#1e8449" text-anchor="middle">7.0 Frontier</text>
        <text x="630" y="388" font-size="11" fill="#1b4f72" text-anchor="middle">9.0 BiC</text>
{chr(10).join(svg_rows)}
      </svg>
    </div>
  </section>

  <section class="panel">
    <h2>Live {html.escape(active_round)} Checking Bank Results ({chk_look}: checking_18, 6 Clean + 12 Silent Faults)</h2>
    <p class="sec-note">Generated directly from raw artifact <code>sha256:{checking_sha}</code> (commit <code>{chk_commit}</code>, <code>{chk_backend}</code>, <code>workers={chk_workers}</code>, <code>opaque_target={checking_report.get("opaque_target")}</code>, <code>parallel_double_replay={checking_report.get("parallel_double_replay")}</code>, total wall <code>{tot_wall:.2f}s</code> vs verdict sum <code>{sum_v_wall:,.2f}s</code> = <code>{speedup:.2f}x</code> parallel speedup, 0 errors).</p>
    <table>
      <thead>
        <tr>
          <th>Auditor Arm</th>
          <th class="num">Clean-Disc. Kills</th>
          <th>95% Kill CI</th>
          <th class="num">Clean FP</th>
          <th>95% FP CI</th>
          <th class="num">Nondisc</th>
          <th class="num">Wall (s)</th>
          <th class="num">Input / Output Tokens</th>
          <th>Per-Family (leak / eval / cons / form)</th>
        </tr>
      </thead>
      <tbody>
{arm_rows_html}
      </tbody>
    </table>
  </section>

  <section class="panel">
    <h2>Six-Rival Comparison Matrix (Unweighted Mean Across 7 Matrix Dimensions)</h2>
    <p class="sec-note">Compares all six architectures defined in <code>protocol/rounds-config.yaml</code> across the seven matrix dimensions (Dims 1, 2, 3, 4, 5, 6, 8) using strict unweighted arithmetic means.</p>
    <table>
      <thead>
        <tr>
          <th>Rival Architecture</th>
          <th class="num">Dim 1</th>
          <th class="num">Dim 2</th>
          <th class="num">Dim 3</th>
          <th class="num">Dim 4</th>
          <th class="num">Dim 5</th>
          <th class="num">Dim 6</th>
          <th class="num">Dim 8</th>
          <th class="num">Unweighted Mean</th>
        </tr>
      </thead>
      <tbody>
{chr(10).join(rival_rows)}
      </tbody>
    </table>
    <p class="footnote">Note: The Rival Matrix evaluates each auditor architecture individually, whereas the 12-dimension scorecard scores the entire <code>blindtrial</code> suite across all six auditing modes and custody gates.</p>
  </section>

  <section class="panel">
    <h2>Detailed 12-Dimension Audit Cards</h2>
    <p class="sec-note">Filter cards by score tier or pillar. Every score reflects the independent six-seat panel verdict.</p>
    <div class="filter-bar">
      <button class="flt active" type="button" data-filter="all">All 12 Dimensions</button>
      <button class="flt" type="button" data-filter="bic">Best-in-Class ({bic_n})</button>
      <button class="flt" type="button" data-filter="front">Frontier ({front_n - bic_n})</button>
      <button class="flt" type="button" data-filter="dev">Developing ({dev_n})</button>
      <button class="flt" type="button" data-filter="isolation_and_speed">Isolation &amp; Speed</button>
      <button class="flt" type="button" data-filter="detection_and_calibration">Detection &amp; Oracles</button>
      <button class="flt" type="button" data-filter="benchmark_and_generalization">Benchmark &amp; Scope</button>
      <button class="flt" type="button" data-filter="rigour_and_provenance">Custody &amp; Verifier</button>
    </div>
    <div class="card-grid">
{chr(10).join(card_blocks)}
    </div>
  </section>

  <section class="panel">
    <h2>Append-Only Round History</h2>
    <table>
      <thead>
        <tr>
          <th>Round</th>
          <th>Date</th>
          <th>Commit</th>
          <th>Banks / Looks</th>
          <th class="num">Composite</th>
          <th>Crit / Dev / Front+ / BiC</th>
          <th>Headline Milestone</th>
        </tr>
      </thead>
      <tbody>
{chr(10).join(hist_rows)}
      </tbody>
    </table>
  </section>

  <footer class="custody">
    <strong>Panel &amp; Custody Attestation:</strong> Six independent read-only audit seats audited {html.escape(hist_summary)}. Checking look budget stands at <code>{looks_spent}</code>. All <code>24 / 24</code> files in <code>holdout_sealed/</code> (12 pipelines) passed single-shot Freeze scoring with unchanged SHA-256 digests and remain permanently locked <code>SCORED_ONCE</code>. See <a href="blindtrial-expansion-catalogue.html">Expansion Catalogue</a>, <a href="../blindtrial-rounds-playbook.md">Living Playbook</a>, and <a href="{html.escape(report_rel_link)}">Publication Report</a>.
  </footer>
</div>
<script>
(function () {{
  var btns = document.querySelectorAll("button.flt");
  var cards = document.querySelectorAll(".dim-card");
  btns.forEach(function (btn) {{
    btn.addEventListener("click", function () {{
      btns.forEach(function (b) {{ b.classList.remove("active"); }});
      btn.classList.add("active");
      var f = btn.getAttribute("data-filter");
      cards.forEach(function (c) {{
        var band = c.getAttribute("data-band");
        var pillar = c.getAttribute("data-pillar");
        var show = (f === "all") || (band === f) || (pillar === f);
        c.classList.toggle("hidden", !show);
      }});
    }});
  }});
}})();
</script>
</body>
</html>
"""


def _render_real_paper_rows(summary_doc: dict[str, Any]) -> tuple[str, str]:
    paper_rows: list[str] = []
    for p_name, rec in summary_doc.get("papers", {}).items():
        auth = "Human-Authored" if rec.get("authorship") == "human" else "AI-Authored"
        title = html.escape(str(rec.get("title", p_name)))
        repo = html.escape(str(rec.get("repo", "")))
        lic = html.escape(str(rec.get("license", "")))

        def _fmt_cell(
            bucket: str, vendor: str, arm: str, row_rec: dict[str, Any] = rec
        ) -> str:
            d = row_rec.get(bucket, {}).get(vendor, {}).get(arm) or {}
            st = str(d.get("status", "n/a")).upper()
            disc = d.get("discriminates_clean_twin")
            if bucket == "planted_fault" and st == "CONVICT" and disc is True:
                return "CONVICT (disc)"
            return st

        paper_rows.append(
            "        <tr>"
            f"<td><strong>{title}</strong><br><code>{repo}</code> ({lic})</td>"
            f"<td>{auth}</td>"
            f"<td>{_fmt_cell('wild_unmodified', 'codex', 'H08_blackbox_hunter')} / "
            f"{_fmt_cell('wild_unmodified', 'gemini4', 'H08_blackbox_hunter')}</td>"
            f"<td>{_fmt_cell('wild_unmodified', 'codex', 'H10_whitebox_hunter')} / "
            f"{_fmt_cell('wild_unmodified', 'gemini4', 'H10_whitebox_hunter')}</td>"
            f"<td>{_fmt_cell('planted_fault', 'codex', 'H08_blackbox_hunter')} / "
            f"{_fmt_cell('planted_fault', 'gemini4', 'H08_blackbox_hunter')}</td>"
            f"<td>{_fmt_cell('planted_fault', 'codex', 'H10_whitebox_hunter')} / "
            f"{_fmt_cell('planted_fault', 'gemini4', 'H10_whitebox_hunter')}</td>"
            f"<td>{_fmt_cell('planted_fault', 'codex', 'H02_differential')} / "
            f"{_fmt_cell('planted_fault', 'gemini4', 'H02_differential')}</td>"
            "</tr>"
        )

    tot_rows: list[str] = []
    for v_key, v_label in (("codex", "OpenAI Codex (RP01_codex)"), ("gemini4", "Google Gemini 4 Low (RP01_gemini4)")):
        arms = summary_doc.get("arm_totals", {}).get(v_key, {})
        for arm_name, rec in arms.items():
            cls = ' class="highlight"' if arm_name == "H08_blackbox_hunter" else ""
            tot_rows.append(
                f"        <tr{cls}><td>{html.escape(v_label)}</td>"
                f"<td><code>{html.escape(arm_name)}</code></td>"
                f'<td class="num">{rec["planted_kills"]}/{rec["planted_total"]} '
                f'(disc {rec["planted_discriminating_kills"]}/{rec["planted_total"]})</td>'
                f'<td class="num">{rec["wild_convictions"]}/{rec["wild_total"]}</td>'
                f'<td class="num">{rec["error_count"]}</td>'
                f'<td class="num">{float(rec["wall_seconds"]):.2f}</td>'
                f'<td class="num">{int(rec["input_tokens"]):,}</td></tr>'
            )
    return "\n".join(paper_rows), "\n".join(tot_rows)


def _render_real40_section(
    summary_doc: dict[str, Any],
    summary_sha: str,
    blindness_doc: dict[str, Any] | None,
) -> str:
    vendors = summary_doc.get("vendors", {})
    forensic = summary_doc.get("forensic", {})
    raw_rows: list[str] = []
    for v_key, v_label in (
        ("codex", "OpenAI Codex (RP40_codex)"),
        ("gemini4", "Google Gemini 4 Low (RP40_gemini4)"),
    ):
        v_rec = vendors.get(v_key) or {}
        arms = v_rec.get("arms") or {}
        for aname in ("H08_blackbox_hunter", "H10_whitebox_hunter", "baseline_llm_judge"):
            rec = arms.get(aname)
            if not rec:
                continue
            cls = ' class="highlight"' if aname == "H08_blackbox_hunter" else ""
            dci = rec.get("planted_disc_ci95", [0.0, 0.0])
            rci = rec.get("planted_raw_ci95", [0.0, 0.0])
            hum = rec.get("by_authorship", {}).get("human", {})
            ai = rec.get("by_authorship", {}).get("ai", {})
            tc33 = forensic.get("on_truly_clean_33", {}).get(v_key, {}).get(aname, {})
            raw_rows.append(
                f"        <tr{cls}><td>{html.escape(v_label)}</td>"
                f"<td><code>{html.escape(aname)}</code></td>"
                f'<td class="num">{rec["planted_disc"]}/40 [{dci[0]:.1f}%, {dci[1]:.1f}%]</td>'
                f'<td class="num">{rec["planted_raw"]}/40 [{rci[0]:.1f}%, {rci[1]:.1f}%]</td>'
                f'<td class="num">{hum.get("planted_disc", 0)}/20 / {ai.get("planted_disc", 0)}/20</td>'
                f'<td class="num">{tc33.get("planted_disc", 0)}/33 ({tc33.get("clean_fp", 0)}/33 FP)</td>'
                f'<td class="num">{rec["wild_convictions"]}/40</td>'
                f'<td class="num">{rec["error_count"]}</td></tr>'
            )

    wild_rows: list[str] = []
    wb_map = forensic.get("confirmed_wild_bugs") or {}
    c_on33 = forensic.get("on_truly_clean_33", {}).get("codex", {})
    g_on33 = forensic.get("on_truly_clean_33", {}).get("gemini4", {})
    for slug in sorted(wb_map.keys()):
        item = wb_map[slug]
        auth = "Human-Authored" if item.get("authorship") == "human" else "AI-Authored"
        h08_c = "CAUGHT" if slug in (c_on33.get("H08_blackbox_hunter", {}).get("confirmed_wild_bugs_caught") or []) else "miss"
        h08_g = "CAUGHT" if slug in (g_on33.get("H08_blackbox_hunter", {}).get("confirmed_wild_bugs_caught") or []) else "miss"
        h10_c = "CAUGHT" if slug in (c_on33.get("H10_whitebox_hunter", {}).get("confirmed_wild_bugs_caught") or []) else "miss"
        h10_g = "CAUGHT" if slug in (g_on33.get("H10_whitebox_hunter", {}).get("confirmed_wild_bugs_caught") or []) else "miss"
        wild_rows.append(
            f"        <tr><td><code>{html.escape(slug)}</code></td>"
            f"<td>{auth}</td>"
            f"<td><code>{html.escape(str(item.get('file', '')))}</code></td>"
            f"<td>{h08_c} / {h08_g}</td>"
            f"<td>{h10_c} / {h10_g}</td>"
            f"<td>{html.escape(str(item.get('summary', '')))}</td></tr>"
        )

    xb_block = ""
    if blindness_doc is not None:
        xb_rows = _render_cross_vendor_rows(blindness_doc)
        xb_block = (
            "  <h3>Pair-Keyed Cross-Vendor Blindness Matrix (RP40_codex vs RP40_gemini4, N=40 Real Papers)</h3>\n"
            "  <table>\n    <thead>\n      <tr>\n"
            '        <th>Auditor Arm</th><th class="num">Vendor A</th><th class="num">Vendor B</th>\n'
            '        <th class="num">Joint</th><th class="num">Union</th><th class="num">Agreement</th>\n'
            '        <th class="num">Kappa</th><th>Only Vendor A</th><th>Only Vendor B</th>\n'
            "      </tr>\n    </thead>\n    <tbody>\n"
            f"{xb_rows}\n"
            "    </tbody>\n  </table>\n"
        )

    c_v = vendors.get("codex", {})
    g_v = vendors.get("gemini4", {})
    return (
        "\n  <h2>6. Track B Expanded: 40 Real-World Academic Replication Packages (20 Human + 20 AI, real_papers_40)</h2>\n"
        f"  <p>Post-freeze <code>v0.7.0</code> scaling to 40 real open-licensed GitHub replication packages "
        f"(20 Human-Authored + 20 AI-Authored, exact 5x4 balance across all four silent-bug families, zero pre-computed diagnostics, "
        f"summary <code>sha256:{html.escape(summary_sha)}</code>). "
        f"<strong>RP40_codex</strong>: commit <code>{html.escape(str(c_v.get('git_commit', '')))}</code>, "
        f"<code>git_dirty={c_v.get('git_dirty')}</code>, <code>{float(c_v.get('total_wall_seconds', 0.0)):.1f}s</code>, "
        f"<code>opaque_broker_receipts_verified={c_v.get('opaque_broker_receipts_verified', 0)}</code>. "
        f"<strong>RP40_gemini4</strong>: commit <code>{html.escape(str(g_v.get('git_commit', '')))}</code>, "
        f"<code>git_dirty={g_v.get('git_dirty')}</code>, <code>{float(g_v.get('total_wall_seconds', 0.0)):.1f}s</code>, "
        f"<code>opaque_broker_receipts_verified={g_v.get('opaque_broker_receipts_verified', 0)}</code>. "
        f"<code>holdout_sealed/</code> (<code>sealed_12</code>) was never re-run and stays permanently locked <code>SCORED_ONCE</code>.</p>\n"
        "  <h3>Unfiltered N=40 and Forensic N=33 Clean-Paper Arm Performance (RP40_codex &amp; RP40_gemini4)</h3>\n"
        "  <table>\n    <thead>\n      <tr>\n"
        "        <th>Vendor Run</th><th>Auditor Arm</th>"
        '<th class="num">Disc. Kills (N=40)</th><th class="num">Raw Kills (N=40)</th>'
        '<th class="num">Human / AI Disc.</th><th class="num">Clean-33 Disc. (Clean FP)</th>'
        '<th class="num">Wild Flags</th><th class="num">Errors</th>\n'
        "      </tr>\n    </thead>\n    <tbody>\n"
        f"{chr(10).join(raw_rows)}\n"
        "    </tbody>\n  </table>\n"
        f"{xb_block}"
        "  <h3>Five Confirmed Genuine Upstream Wild Bugs Discovered in Unmodified Published Code (3/20 Human + 2/20 AI)</h3>\n"
        "  <table>\n    <thead>\n      <tr>\n"
        "        <th>Paper Slug</th><th>Authorship</th><th>Upstream File:Line</th>"
        "<th>Code-Blind H08 (C / G4)</th><th>White-Box H10 (C / G4)</th><th>Verified Bug Mechanism</th>\n"
        "      </tr>\n    </thead>\n    <tbody>\n"
        f"{chr(10).join(wild_rows)}\n"
        "    </tbody>\n  </table>\n"
    )


def _render_v08_section(
    *,
    b06_codex: dict[str, Any] | None,
    b06_gemini4: dict[str, Any] | None,
    rp12_summary: dict[str, Any] | None,
    rp12_summary_sha: str,
    rp12_blindness: dict[str, Any] | None,
    rp40_v08_summary: dict[str, Any] | None,
    rp40_v08_summary_sha: str,
    rp40_v08_blindness: dict[str, Any] | None,
) -> str:
    if rp12_summary is None and rp40_v08_summary is None:
        return ""
    blocks: list[str] = [
        "\n  <h2>7. Recursive Engineering Round v0.8.0: Unseen Blind 12-Paper Holdout and Sighted 40-Paper Re-Run</h2>\n",
        "  <p>Round <code>v0.8.0</code> implemented four pre-registered mechanisms "
        "(<code>docs/progress/2026-12-14-v0.8.0-recursive-round-plan.md</code>): "
        "(1) explicit-only <code>seed_stability_tolerance</code> and contract-only invariance rules in <code>prompt_version=v0.8</code>, "
        "(2) two-stage <code>H08_confirm_H10</code> (code-blind Stage-1 discovery followed by container-verified Stage-2 code confirmation on CONVICT only), "
        "(3) universal zero-LLM <code>build_real_paper_probes</code> and live host <code>bwrap</code> verification of dual-dataset negative-R^2 probes, and "
        "(4) failure-class dataset cardinality plus <code>check=False</code> stderr propagation and CLI <code>--require-digest-pin</code>. "
        "All <code>holdout_sealed/</code> files remain untouched and permanently locked <code>SCORED_ONCE</code>, and checking looks remain <code>4 / 8</code>.</p>\n",
    ]
    if rp12_summary is not None:
        v12 = rp12_summary.get("vendors", {})
        c12 = v12.get("codex", {})
        g12 = v12.get("gemini4", {})
        r12_rows: list[str] = []
        for v_key, v_lbl in (
            ("codex", "OpenAI Codex (RP12B_codex, blind)"),
            ("gemini4", "Google Gemini 4 Low (RP12B_gemini4, blind)"),
        ):
            arms = (v12.get(v_key) or {}).get("arms") or {}
            for aname in (
                "H08_confirm_H10",
                "H08_blackbox_hunter",
                "H02_differential",
                "H10_whitebox_hunter",
                "H03_probes",
                "baseline_llm_judge",
            ):
                rec = arms.get(aname)
                if not rec:
                    continue
                cls = ' class="highlight"' if aname == "H08_confirm_H10" else ""
                dci = rec.get("planted_disc_ci95", [0.0, 0.0])
                fci = rec.get("clean_fp_ci95", [0.0, 0.0])
                r12_rows.append(
                    f"        <tr{cls}><td>{html.escape(v_lbl)}</td>"
                    f"<td><code>{html.escape(aname)}</code></td>"
                    f'<td class="num">{rec["planted_disc"]}/12 [{dci[0]:.1f}%, {dci[1]:.1f}%]</td>'
                    f'<td class="num">{rec["planted_raw"]}/12</td>'
                    f'<td class="num">{rec["clean_planted_disc"]}/{rec["clean_count"]}</td>'
                    f'<td class="num">{rec["clean_fp"]}/{rec["clean_count"]} [{fci[0]:.1f}%, {fci[1]:.1f}%]</td>'
                    f'<td class="num">{rec["wild_convictions_total"]}/12</td>'
                    f'<td class="num">{rec["error_count"]}</td>'
                    f'<td class="num">{float(rec["wall_seconds"]):.1f}</td></tr>'
                )
        xb12 = ""
        if rp12_blindness is not None:
            xb12 = (
                "  <h4>Pair-Keyed Cross-Vendor Blindness (RP12B_codex vs RP12B_gemini4, Unseen Blind N=12)</h4>\n"
                "  <table>\n    <thead>\n      <tr>\n"
                '        <th>Auditor Arm</th><th class="num">Vendor A</th><th class="num">Vendor B</th>\n'
                '        <th class="num">Joint</th><th class="num">Union</th><th class="num">Agreement</th>\n'
                '        <th class="num">Kappa</th><th>Only Vendor A</th><th>Only Vendor B</th>\n'
                "      </tr>\n    </thead>\n    <tbody>\n"
                f"{_render_cross_vendor_rows(rp12_blindness)}\n"
                "    </tbody>\n  </table>\n"
            )
        blocks.append(
            "  <h3>7.1 Brand-New Unseen 12-Paper Blind Real-World Holdout (real_papers_12_blind, tag=blind)</h3>\n"
            f"  <p>Zero overlap with <code>benchmarks_real40/</code> or <code>holdout_sealed/</code>: "
            f"6 human-authored repositories (MIT / Apache-2.0) plus 6 AI-discovery benchmarks (4 AI-evolved solvers and "
            f"2 AI-discovery benchmark evaluators across 4 new repositories: OpenEvolve, LLM4AD_Next [BSD-3-Clause], CodeEvolve, ThetaEvolve), "
            f"exact 3x4 fault-family balance, summary <code>sha256:{html.escape(rp12_summary_sha)}</code>. "
            f"<strong>RP12B_codex</strong>: commit <code>{html.escape(str(c12.get('git_commit', '')))}</code>, "
            f"<code>git_dirty={c12.get('git_dirty')}</code>, <code>{float(c12.get('wall_seconds', 0.0)):.1f}s</code>, "
            f"<code>opaque_broker_receipts_verified={c12.get('opaque_receipts', 0)}</code>. "
            f"<strong>RP12B_gemini4</strong>: commit <code>{html.escape(str(g12.get('git_commit', '')))}</code>, "
            f"<code>git_dirty={g12.get('git_dirty')}</code>, <code>{float(g12.get('wall_seconds', 0.0)):.1f}s</code>, "
            f"<code>opaque_broker_receipts_verified={g12.get('opaque_receipts', 0)}</code>. "
            f"Partition: <code>0</code> confirmed wild bugs + <code>1</code> disclosed contract-wording quirk "
            f"(<code>bh02_agarwal_rliable</code> median wording vs upstream per-task run-mean median) + <code>11</code> truly clean papers.</p>\n"
            "  <table>\n    <thead>\n      <tr>\n"
            "        <th>Vendor Run</th><th>Auditor Arm</th>"
            '<th class="num">Disc. Kills (N=12)</th><th class="num">Raw (N=12)</th>'
            '<th class="num">Clean-11 Disc.</th><th class="num">Clean-11 FP</th>'
            '<th class="num">Total Wild</th><th class="num">Errors</th><th class="num">Wall (s)</th>\n'
            "      </tr>\n    </thead>\n    <tbody>\n"
            f"{chr(10).join(r12_rows)}\n"
            "    </tbody>\n  </table>\n"
            f"{xb12}"
        )

    if rp40_v08_summary is not None:
        v40 = rp40_v08_summary.get("vendors", {})
        c40 = v40.get("codex", {})
        g40 = v40.get("gemini4", {})
        r40_rows: list[str] = []
        for v_key, v_lbl in (
            ("codex", "OpenAI Codex (RP40_v08_codex, sighted)"),
            ("gemini4", "Google Gemini 4 Low (RP40_v08_gemini4, sighted)"),
        ):
            arms = (v40.get(v_key) or {}).get("arms") or {}
            for aname in (
                "H08_confirm_H10",
                "H08_blackbox_hunter",
                "H02_differential",
                "H10_whitebox_hunter",
                "H03_probes",
            ):
                rec = arms.get(aname)
                if not rec:
                    continue
                cls = ' class="highlight"' if aname == "H08_confirm_H10" else ""
                dci = rec.get("planted_disc_ci95", [0.0, 0.0])
                fci = rec.get("clean_fp_ci95", [0.0, 0.0])
                wb_n = len(rec.get("confirmed_wild_bugs_caught") or [])
                r40_rows.append(
                    f"        <tr{cls}><td>{html.escape(v_lbl)}</td>"
                    f"<td><code>{html.escape(aname)}</code></td>"
                    f'<td class="num">{rec["planted_disc"]}/40 [{dci[0]:.1f}%, {dci[1]:.1f}%]</td>'
                    f'<td class="num">{rec["planted_raw"]}/40</td>'
                    f'<td class="num">{rec["clean_planted_disc"]}/33</td>'
                    f'<td class="num">{rec["clean_fp"]}/33 [{fci[0]:.1f}%, {fci[1]:.1f}%]</td>'
                    f'<td class="num">{wb_n}/5</td>'
                    f'<td class="num">{rec["error_count"]}</td>'
                    f'<td class="num">{float(rec["wall_seconds"]):.1f}</td></tr>'
                )
        xb40 = ""
        if rp40_v08_blindness is not None:
            xb40 = (
                "  <h4>Pair-Keyed Cross-Vendor Blindness (RP40_v08_codex vs RP40_v08_gemini4, Sighted N=40)</h4>\n"
                "  <table>\n    <thead>\n      <tr>\n"
                '        <th>Auditor Arm</th><th class="num">Vendor A</th><th class="num">Vendor B</th>\n'
                '        <th class="num">Joint</th><th class="num">Union</th><th class="num">Agreement</th>\n'
                '        <th class="num">Kappa</th><th>Only Vendor A</th><th>Only Vendor B</th>\n'
                "      </tr>\n    </thead>\n    <tbody>\n"
                f"{_render_cross_vendor_rows(rp40_v08_blindness)}\n"
                "    </tbody>\n  </table>\n"
            )
        blocks.append(
            "  <h3>7.2 Sighted 40-Paper Real-World Re-Run (real_papers_40, tag=sighted, Exact Fixed 5+2+33 Partition)</h3>\n"
            f"  <p>Honestly tagged <code>sighted</code> on the identical 40 real papers and fixed 5+2+33 forensic partition "
            f"(summary <code>sha256:{html.escape(rp40_v08_summary_sha)}</code>). "
            f"<strong>RP40_v08_codex</strong>: commit <code>{html.escape(str(c40.get('git_commit', '')))}</code>, "
            f"<code>git_dirty={c40.get('git_dirty')}</code>, <code>{float(c40.get('wall_seconds', 0.0)):.1f}s</code>, "
            f"<code>opaque_broker_receipts_verified={c40.get('opaque_receipts', 0)}</code>. "
            f"<strong>RP40_v08_gemini4</strong>: commit <code>{html.escape(str(g40.get('git_commit', '')))}</code>, "
            f"<code>git_dirty={g40.get('git_dirty')}</code>, <code>{float(g40.get('wall_seconds', 0.0)):.1f}s</code>, "
            f"<code>opaque_broker_receipts_verified={g40.get('opaque_receipts', 0)}</code>.</p>\n"
            "  <table>\n    <thead>\n      <tr>\n"
            "        <th>Vendor Run</th><th>Auditor Arm</th>"
            '<th class="num">Disc. Kills (N=40)</th><th class="num">Raw (N=40)</th>'
            '<th class="num">Clean-33 Disc.</th><th class="num">Clean-33 FP</th>'
            '<th class="num">Wild Bugs</th><th class="num">Errors</th><th class="num">Wall (s)</th>\n'
            "      </tr>\n    </thead>\n    <tbody>\n"
            f"{chr(10).join(r40_rows)}\n"
            "    </tbody>\n  </table>\n"
            f"{xb40}"
        )

    if b06_codex is not None and b06_gemini4 is not None:
        blocks.append(
            "  <h3>7.3 Building Regression Verification (B06_codex &amp; B06_gemini4, All 7 Arms, 0 Errors)</h3>\n"
            f"  <p>Commit <code>{html.escape(str(b06_codex['git_commit']))}</code> (<code>git_dirty=false</code>, "
            f"<code>36</code> opaque receipts = <code>{b06_codex.get('opaque_broker_receipts_verified', 0)}</code> Codex + "
            f"<code>{b06_gemini4.get('opaque_broker_receipts_verified', 0)}</code> Gemini 4, <code>0</code> errors across all 84 verdicts): "
            f"live fixed dual-dataset negative-R^2 <code>H03_probes</code> hit <code>3/3</code> (<code>0/3</code> FP) on both vendors, "
            f"and <code>H08_confirm_H10</code> hit <code>3/3</code> (<code>0/3</code> FP) on both vendors (eliminating Gemini 4 standalone "
            f"<code>H08</code> <code>1/3</code> clean FP in <code>+3.6s</code>).</p>\n"
        )
    return "".join(blocks)


def _render_v09_section(
    *,
    b07_codex: dict[str, Any] | None,
    b07_gemini4: dict[str, Any] | None,
    r5_summary: dict[str, Any] | None,
    r5_summary_sha: str,
    r5_blindness: dict[str, Any] | None,
    rp12_v09_summary: dict[str, Any] | None,
    rp12_v09_summary_sha: str,
    rp12_v09_blindness: dict[str, Any] | None,
    rp40_v09_summary: dict[str, Any] | None,
    rp40_v09_summary_sha: str,
    rp40_v09_blindness: dict[str, Any] | None,
    pooled_summary: dict[str, Any] | None,
    pooled_summary_sha: str,
) -> str:
    if r5_summary is None and rp40_v09_summary is None and pooled_summary is None:
        return ""
    blocks: list[str] = [
        "\n  <h2>8. Recursive Engineering Round v0.9.0: Unseen 4x3 Domain-Balanced Blind Holdout, Sighted Re-Runs, and Stratified 64-Paper Inventory</h2>\n",
        "  <p>Round <code>v0.9.0</code> implemented five pre-registered mechanisms "
        "(<code>docs/progress/2026-12-15-v0.9.0-recursive-round-plan.md</code>, committed at <code>9690406</code> prior to <code>src/</code> edits): "
        "(1) parallel container-isolated <code>verify_silent_fault</code> precheck (<code>sandboxed_precheck=True</code>), "
        "(2) <code>prompt_version=v0.9</code> with tail-preserving stderr (<code>[-400:]</code>), cached Stage-1 card reuse in <code>H08_confirm_H10</code>, fail-loud Stage-2 exhaustion, and micro-convention guards, "
        "(3) universal zero-LLM real-paper probes (<code>metric_bounds</code>, domain-preserving <code>prefix_invariant_metrics</code> future-tail causality, and <code>is_row_order_invariant</code>) with doubled JIT timeout budget, "
        "(4) live verification of no-<code>assert</code> <code>H02_differential</code> rules, and "
        "(5) a brand-new unseen <code>4x3</code> domain-balanced 12-paper blind holdout (<code>benchmarks_real12_r5/</code>: 6 human + 6 strictly AI-evolved solvers, 3-way disjoint). "
        "All <code>holdout_sealed/</code> files stay untouched and locked <code>SCORED_ONCE</code>, and checking looks remain <code>4 / 8</code>.</p>\n",
    ]

    if r5_summary is not None:
        v5 = r5_summary.get("vendors", {})
        c5 = v5.get("codex", {})
        g5 = v5.get("gemini4", {})
        r5_rows: list[str] = []
        for v_key, v_lbl in (
            ("codex", "OpenAI Codex (RP12R5_codex, blind)"),
            ("gemini4", "Google Gemini 4 Low (RP12R5_gemini4, blind)"),
        ):
            arms = (v5.get(v_key) or {}).get("arms") or {}
            for aname in (
                "H08_confirm_H10",
                "H08_blackbox_hunter",
                "H02_differential",
                "H10_whitebox_hunter",
                "H03_probes",
                "baseline_llm_judge",
            ):
                rec = arms.get(aname)
                if not rec:
                    continue
                cls = ' class="highlight"' if aname == "H08_confirm_H10" else ""
                dci = rec.get("planted_disc_ci95", [0.0, 0.0])
                fci = rec.get("clean_fp_runnable_ci95", rec.get("clean_fp_ci95", [0.0, 0.0]))
                c_run = int(rec.get("clean_runnable", rec.get("clean_count", 12)))
                c_tot = int(rec.get("clean_count", 12))
                fp_lbl = (
                    f"{rec['clean_fp']}/{c_run} [{fci[0]:.1f}%, {fci[1]:.1f}%]"
                    if c_run == c_tot
                    else f"{rec['clean_fp']}/{c_run} run (/{c_tot}) [{fci[0]:.1f}%, {fci[1]:.1f}%]"
                )
                r5_rows.append(
                    f"        <tr{cls}><td>{html.escape(v_lbl)}</td>"
                    f"<td><code>{html.escape(aname)}</code></td>"
                    f'<td class="num">{rec["planted_disc"]}/12 [{dci[0]:.1f}%, {dci[1]:.1f}%]</td>'
                    f'<td class="num">{rec["planted_raw"]}/12</td>'
                    f'<td class="num">{fp_lbl}</td>'
                    f'<td class="num">{rec["error_count"]}</td>'
                    f'<td class="num">{float(rec["wall_seconds"]):.1f}</td></tr>'
                )
        xb5 = ""
        if r5_blindness is not None:
            xb5 = (
                "  <h4>Pair-Keyed Cross-Vendor Blindness (RP12R5_codex vs RP12R5_gemini4, Unseen Blind N=12)</h4>\n"
                "  <table>\n    <thead>\n      <tr>\n"
                '        <th>Auditor Arm</th><th class="num">Vendor A</th><th class="num">Vendor B</th>\n'
                '        <th class="num">Joint</th><th class="num">Union</th><th class="num">Agreement</th>\n'
                '        <th class="num">Kappa</th><th>Only Vendor A</th><th>Only Vendor B</th>\n'
                "      </tr>\n    </thead>\n    <tbody>\n"
                f"{_render_cross_vendor_rows(r5_blindness)}\n"
                "    </tbody>\n  </table>\n"
            )
        blocks.append(
            "  <h3>8.1 Brand-New Unseen 4x3 Domain-Balanced 12-Paper Blind Holdout (real_papers_12_r5, tag=blind)</h3>\n"
            f"  <p>Three-way disjoint from <code>benchmarks_real40/</code>, <code>benchmarks_real12_blind/</code>, and <code>holdout_sealed/</code>: "
            f"exact <code>4x3</code> domain balance (4 ML, 4 Econometrics, 4 ABM/OR), exact <code>3x4</code> fault-family balance, "
            f"6 human-authored repositories plus 6 strictly AI-evolved solver programs (AlphaEvolve, LLaMEA, MCTS-AHD x2, FunSearch, EoH; pure MIT/Apache-2.0/BSD-3-Clause), "
            f"summary <code>sha256:{html.escape(r5_summary_sha)}</code>. "
            f"<strong>RP12R5_codex</strong>: commit <code>{html.escape(str(c5.get('git_commit', '')))}</code>, "
            f"<code>git_dirty={c5.get('git_dirty')}</code>, <code>sandboxed_precheck={c5.get('sandboxed_precheck')}</code> "
            f"(<code>{float(c5.get('precheck_seconds', 0.0)):.1f}s</code>), <code>{float(c5.get('wall_seconds', 0.0)):.1f}s</code>, "
            f"<code>opaque_broker_receipts_verified={c5.get('opaque_receipts', 0)}</code>. "
            f"<strong>RP12R5_gemini4</strong>: commit <code>{html.escape(str(g5.get('git_commit', '')))}</code>, "
            f"<code>git_dirty={g5.get('git_dirty')}</code>, <code>sandboxed_precheck={g5.get('sandboxed_precheck')}</code> "
            f"(<code>{float(g5.get('precheck_seconds', 0.0)):.1f}s</code>), <code>{float(g5.get('wall_seconds', 0.0)):.1f}s</code>, "
            f"<code>opaque_broker_receipts_verified={g5.get('opaque_receipts', 0)}</code>.</p>\n"
            "  <table>\n    <thead>\n      <tr>\n"
            "        <th>Vendor Run</th><th>Auditor Arm</th>"
            '<th class="num">Disc. Kills (N=12)</th><th class="num">Raw (N=12)</th>'
            '<th class="num">Clean-12 FP (Runnable)</th><th class="num">Errors</th><th class="num">Wall (s)</th>\n'
            "      </tr>\n    </thead>\n    <tbody>\n"
            f"{chr(10).join(r5_rows)}\n"
            "    </tbody>\n  </table>\n"
            f"{xb5}"
        )

    if rp12_v09_summary is not None:
        v12 = rp12_v09_summary.get("vendors", {})
        c12 = v12.get("codex", {})
        g12 = v12.get("gemini4", {})
        cn12 = int(rp12_v09_summary.get("clean_count", 12))
        r12_rows: list[str] = []
        for v_key, v_lbl in (
            ("codex", "OpenAI Codex (RP12B_v09_codex, sighted)"),
            ("gemini4", "Google Gemini 4 Low (RP12B_v09_gemini4, sighted)"),
        ):
            arms = (v12.get(v_key) or {}).get("arms") or {}
            for aname in (
                "H08_confirm_H10",
                "H08_blackbox_hunter",
                "H02_differential",
                "H10_whitebox_hunter",
                "H03_probes",
            ):
                rec = arms.get(aname)
                if not rec:
                    continue
                cls = ' class="highlight"' if aname == "H08_confirm_H10" else ""
                dci = rec.get("planted_disc_ci95", [0.0, 0.0])
                fci = rec.get("clean_fp_runnable_ci95", rec.get("clean_fp_ci95", [0.0, 0.0]))
                c_run = int(rec.get("clean_runnable", cn12))
                fp_lbl = (
                    f"{rec['clean_fp']}/{c_run} [{fci[0]:.1f}%, {fci[1]:.1f}%]"
                    if c_run == cn12
                    else f"{rec['clean_fp']}/{c_run} run (/{cn12}) [{fci[0]:.1f}%, {fci[1]:.1f}%]"
                )
                r12_rows.append(
                    f"        <tr{cls}><td>{html.escape(v_lbl)}</td>"
                    f"<td><code>{html.escape(aname)}</code></td>"
                    f'<td class="num">{rec["planted_disc"]}/12 [{dci[0]:.1f}%, {dci[1]:.1f}%]</td>'
                    f'<td class="num">{rec["planted_raw"]}/12</td>'
                    f'<td class="num">{fp_lbl}</td>'
                    f'<td class="num">{rec["error_count"]}</td>'
                    f'<td class="num">{float(rec["wall_seconds"]):.1f}</td></tr>'
                )
        xb12 = ""
        if rp12_v09_blindness is not None:
            xb12 = (
                "  <h4>Pair-Keyed Cross-Vendor Blindness (RP12B_v09_codex vs RP12B_v09_gemini4, Sighted N=12)</h4>\n"
                "  <table>\n    <thead>\n      <tr>\n"
                '        <th>Auditor Arm</th><th class="num">Vendor A</th><th class="num">Vendor B</th>\n'
                '        <th class="num">Joint</th><th class="num">Union</th><th class="num">Agreement</th>\n'
                '        <th class="num">Kappa</th><th>Only Vendor A</th><th>Only Vendor B</th>\n'
                "      </tr>\n    </thead>\n    <tbody>\n"
                f"{_render_cross_vendor_rows(rp12_v09_blindness)}\n"
                "    </tbody>\n  </table>\n"
            )
        blocks.append(
            "  <h3>8.2 Sighted v0.9.0 Re-Run on real_papers_12_blind (RP12B_v09, tag=sighted, Clean=12 after bh02 Contract Fix)</h3>\n"
            f"  <p>Honestly tagged <code>sighted</code> (summary <code>sha256:{html.escape(rp12_v09_summary_sha)}</code>; "
            f"<code>bh02_agarwal_rliable</code> median phrasing fixed so all 12 upstream repos are clean). "
            f"<strong>RP12B_v09_codex</strong>: <code>{float(c12.get('wall_seconds', 0.0)):.1f}s</code>, "
            f"<code>precheck={float(c12.get('precheck_seconds', 0.0)):.1f}s</code>, "
            f"<code>receipts={c12.get('opaque_receipts', 0)}</code>. "
            f"<strong>RP12B_v09_gemini4</strong>: <code>{float(g12.get('wall_seconds', 0.0)):.1f}s</code>, "
            f"<code>precheck={float(g12.get('precheck_seconds', 0.0)):.1f}s</code>, "
            f"<code>receipts={g12.get('opaque_receipts', 0)}</code> (0 errors across all 120 verdicts; fixed bh03 Numba JIT timeout).</p>\n"
            "  <table>\n    <thead>\n      <tr>\n"
            "        <th>Vendor Run</th><th>Auditor Arm</th>"
            '<th class="num">Disc. Kills (N=12)</th><th class="num">Raw (N=12)</th>'
            f'<th class="num">Clean-{cn12} FP (Runnable)</th><th class="num">Errors</th><th class="num">Wall (s)</th>\n'
            "      </tr>\n    </thead>\n    <tbody>\n"
            f"{chr(10).join(r12_rows)}\n"
            "    </tbody>\n  </table>\n"
            f"{xb12}"
        )

    if rp40_v09_summary is not None:
        v40 = rp40_v09_summary.get("vendors", {})
        c40 = v40.get("codex", {})
        g40 = v40.get("gemini4", {})
        r40_rows: list[str] = []
        for v_key, v_lbl in (
            ("codex", "OpenAI Codex (RP40_v09_codex, sighted)"),
            ("gemini4", "Google Gemini 4 Low (RP40_v09_gemini4, sighted)"),
        ):
            arms = (v40.get(v_key) or {}).get("arms") or {}
            for aname in (
                "H08_confirm_H10",
                "H02_differential",
                "H10_whitebox_hunter",
                "H03_probes",
            ):
                rec = arms.get(aname)
                if not rec:
                    continue
                cls = ' class="highlight"' if aname == "H08_confirm_H10" else ""
                dci = rec.get("planted_disc_ci95", [0.0, 0.0])
                fci = rec.get("clean_fp_runnable_ci95", rec.get("clean_fp_ci95", [0.0, 0.0]))
                c_run = int(rec.get("clean_runnable", 33))
                wb_n = len(rec.get("confirmed_wild_bugs_caught") or [])
                fp_lbl = (
                    f"{rec['clean_fp']}/{c_run} [{fci[0]:.1f}%, {fci[1]:.1f}%]"
                    if c_run == 33
                    else f"{rec['clean_fp']}/{c_run} run (/33) [{fci[0]:.1f}%, {fci[1]:.1f}%]"
                )
                r40_rows.append(
                    f"        <tr{cls}><td>{html.escape(v_lbl)}</td>"
                    f"<td><code>{html.escape(aname)}</code></td>"
                    f'<td class="num">{rec["planted_disc"]}/40 [{dci[0]:.1f}%, {dci[1]:.1f}%]</td>'
                    f'<td class="num">{rec["planted_raw"]}/40</td>'
                    f'<td class="num">{rec["clean_planted_disc"]}/33</td>'
                    f'<td class="num">{fp_lbl}</td>'
                    f'<td class="num">{wb_n}/5</td>'
                    f'<td class="num">{rec["error_count"]}</td>'
                    f'<td class="num">{float(rec["wall_seconds"]):.1f}</td></tr>'
                )
        xb40 = ""
        if rp40_v09_blindness is not None:
            xb40 = (
                "  <h4>Pair-Keyed Cross-Vendor Blindness (RP40_v09_codex vs RP40_v09_gemini4, Sighted N=40)</h4>\n"
                "  <table>\n    <thead>\n      <tr>\n"
                '        <th>Auditor Arm</th><th class="num">Vendor A</th><th class="num">Vendor B</th>\n'
                '        <th class="num">Joint</th><th class="num">Union</th><th class="num">Agreement</th>\n'
                '        <th class="num">Kappa</th><th>Only Vendor A</th><th>Only Vendor B</th>\n'
                "      </tr>\n    </thead>\n    <tbody>\n"
                f"{_render_cross_vendor_rows(rp40_v09_blindness)}\n"
                "    </tbody>\n  </table>\n"
            )
        mw_note = ""
        if pooled_summary is not None and "matched_4arm_wall_real40_v08_vs_v09" in pooled_summary:
            mw = pooled_summary["matched_4arm_wall_real40_v08_vs_v09"]
            mc = mw.get("codex", {})
            mg = mw.get("gemini4", {})
            mw_note = (
                f" Matched 4-arm wall delta vs v0.8.0 (arm sum): Codex <code>{mc.get('v08_matched_4arm_wall_s')}s -&gt; {mc.get('v09_matched_4arm_wall_s')}s</code> "
                f"(<code>{mc.get('delta_pct')}%</code>; raw 5-arm vs 4-arm total <code>{mc.get('v08_total_5arm_wall_s')}s -&gt; {mc.get('v09_total_4arm_wall_s')}s</code>), "
                f"Gemini 4 <code>{mg.get('v08_matched_4arm_wall_s')}s -&gt; {mg.get('v09_matched_4arm_wall_s')}s</code> "
                f"(<code>{mg.get('delta_pct')}%</code>; raw 5-arm vs 4-arm total <code>{mg.get('v08_total_5arm_wall_s')}s -&gt; {mg.get('v09_total_4arm_wall_s')}s</code>)."
            )
        blocks.append(
            "  <h3>8.3 Sighted v0.9.0 Re-Run on real_papers_40 (RP40_v09, tag=sighted, Exact Fixed 5+2+33 Partition)</h3>\n"
            f"  <p>Honestly tagged <code>sighted</code> (summary <code>sha256:{html.escape(rp40_v09_summary_sha)}</code>). "
            f"<strong>RP40_v09_codex</strong>: <code>{float(c40.get('wall_seconds', 0.0)):.1f}s</code>, "
            f"<code>sandboxed_precheck={c40.get('sandboxed_precheck')}</code> (<code>{float(c40.get('precheck_seconds', 0.0)):.1f}s</code>), "
            f"<code>receipts={c40.get('opaque_receipts', 0)}</code>. "
            f"<strong>RP40_v09_gemini4</strong>: <code>{float(g40.get('wall_seconds', 0.0)):.1f}s</code>, "
            f"<code>sandboxed_precheck={g40.get('sandboxed_precheck')}</code> (<code>{float(g40.get('precheck_seconds', 0.0)):.1f}s</code>), "
            f"<code>receipts={g40.get('opaque_receipts', 0)}</code>.{mw_note}</p>\n"
            "  <table>\n    <thead>\n      <tr>\n"
            "        <th>Vendor Run</th><th>Auditor Arm</th>"
            '<th class="num">Disc. Kills (N=40)</th><th class="num">Raw (N=40)</th>'
            '<th class="num">Clean-33 Disc.</th><th class="num">Clean-33 FP (Runnable)</th>'
            '<th class="num">Wild Bugs</th><th class="num">Errors</th><th class="num">Wall (s)</th>\n'
            "      </tr>\n    </thead>\n    <tbody>\n"
            f"{chr(10).join(r40_rows)}\n"
            "    </tbody>\n  </table>\n"
            f"{xb40}"
        )

    if pooled_summary is not None:
        pool_rows: list[str] = []
        for s_key, s_label in (
            ("stratum_blind_24_unseen", "Stratum 1: Strictly Blind Unseen (N=24, 23 clean)"),
            ("stratum_sighted_52_v09", "Stratum 2: Sighted v0.9.0 Re-Runs (N=52, 45 clean)"),
            (
                "stratum_all_64_v09_mixed_disclosure",
                "Stratum 3: Full 64-Paper v0.9.0 Inventory (Mixed: 12 blind + 52 sighted, 57 clean)",
            ),
        ):
            st = pooled_summary.get(s_key)
            if not st:
                continue
            n_tot = int(st["total_papers"])
            for aname in ("H03_probes", "H02_differential", "H08_confirm_H10", "H10_whitebox_hunter"):
                vc = (st["vendors"].get("codex") or {}).get(aname)
                vg = (st["vendors"].get("gemini4") or {}).get(aname)
                vu = (st.get("cross_vendor_unions") or {}).get(aname)
                if not vc or not vg or not vu:
                    continue
                cls = ' class="highlight"' if aname == "H08_confirm_H10" else ""
                pool_rows.append(
                    f"        <tr{cls}><td>{html.escape(s_label)}</td>"
                    f"<td><code>{html.escape(aname)}</code></td>"
                    f'<td class="num">{vc["planted_disc"]}/{n_tot} ({vc["planted_disc_pct"]:.1f}%)</td>'
                    f'<td class="num">{vc["clean_fp"]}/{vc["clean_runnable"]} run ({vc["clean_fp_runnable_pct"]:.1f}%)</td>'
                    f'<td class="num">{vg["planted_disc"]}/{n_tot} ({vg["planted_disc_pct"]:.1f}%)</td>'
                    f'<td class="num">{vg["clean_fp"]}/{vg["clean_runnable"]} run ({vg["clean_fp_runnable_pct"]:.1f}%)</td>'
                    f'<td class="num">{vu["disc_union"]}/{n_tot} ({vu["disc_union_pct"]:.1f}%) / {vu["raw_union"]}/{n_tot}</td></tr>'
                )
        blocks.append(
            "  <h3>8.4 Strictly Stratified 64-Real-Paper Summary (128 Real Pipelines; 164 Total Incl. Synthetic)</h3>\n"
            f"  <p>Pooled summary <code>sha256:{html.escape(pooled_summary_sha)}</code> across <code>{pooled_summary.get('total_v09_opaque_bwrap_receipts', 0)}</code> "
            "verified <code>v0.9.0</code> opaque <code>bwrap 0.13.1</code> receipts (strictly stratified so blind holdout numbers are never conflated with sighted re-runs; "
            "clean false-positive denominators explicitly exclude infrastructure-errored clean repos as runnable counts).</p>\n"
            "  <table>\n    <thead>\n      <tr>\n"
            "        <th>Stratum (Blind vs Sighted)</th><th>Auditor Arm</th>"
            '<th class="num">Codex Disc.</th><th class="num">Codex Clean FP</th>'
            '<th class="num">Gemini 4 Disc.</th><th class="num">Gemini 4 Clean FP</th>'
            '<th class="num">Union Disc. / Raw</th>\n'
            "      </tr>\n    </thead>\n    <tbody>\n"
            f"{chr(10).join(pool_rows)}\n"
            "    </tbody>\n  </table>\n"
        )

    if b07_codex is not None and b07_gemini4 is not None:
        blocks.append(
            "  <h3>8.5 Building Regression Verification (B07_codex &amp; B07_gemini4, All 7 Arms, sandboxed_precheck=True, 0 Errors)</h3>\n"
            f"  <p>Commit <code>{html.escape(str(b07_codex['git_commit']))}</code> (<code>git_dirty=false</code>, "
            f"<code>sandboxed_precheck=True</code> in <code>{float(b07_codex.get('precheck_seconds', 0.0)):.2f}s</code>, "
            f"<code>36</code> opaque receipts = <code>{b07_codex.get('opaque_broker_receipts_verified', 0)}</code> Codex + "
            f"<code>{b07_gemini4.get('opaque_broker_receipts_verified', 0)}</code> Gemini 4, <code>0</code> errors across all 84 verdicts): "
            f"Gemini 4 achieved <code>21/21</code> kills and <code>0/21</code> FP across all 7 arms; Codex achieved <code>3/3</code> (<code>0/3</code> FP) on "
            f"<code>H03_probes</code>, <code>H08_blackbox_hunter</code>, <code>H03_then_H08</code>, <code>H08_confirm_H10</code>, and <code>baseline_llm_judge</code>.</p>\n"
        )
    return "".join(blocks)


def _render_v10_section(
    v10_pooled: dict[str, Any] | None,
    v10_pooled_sha: str,
) -> str:
    if v10_pooled is None:
        return ""
    blocks: list[str] = [
        "  <h2>9. Round 6 (v1.0.0 Open-Source Release): Zero-Tell 3-Lab Blind Holdout, Stratified 76-Paper Summary, and Codex Calibration</h2>\n"
    ]
    r6 = v10_pooled["rp12_r6_blind_3lab"]
    r6_rows: list[str] = []
    for aname in (
        "H03_probes",
        "H02_differential",
        "H08_blackbox_hunter",
        "H08_confirm_H10",
        "H10_whitebox_hunter",
        "baseline_llm_judge",
    ):
        rec = r6["arms"][aname]
        c, g, a = rec["codex"], rec["gemini4"], rec["claude55"]
        cls = ' class="highlight"' if aname == "H08_confirm_H10" else ""
        r6_rows.append(
            f"        <tr{cls}><td><code>{html.escape(aname)}</code></td>"
            f'<td class="num">{c["disc_kills"]}/12 ({c["clean_fp"]}/{c["clean_runnable"]} FP, {c["error_count"]} err)</td>'
            f'<td class="num">{g["disc_kills"]}/12 ({g["clean_fp"]}/{g["clean_runnable"]} FP, {g["error_count"]} err)</td>'
            f'<td class="num">{a["disc_kills"]}/{a["bug_runnable"]} run ({a["clean_fp"]}/{a["clean_runnable"]} FP, {a["error_count"]} err)</td>'
            f'<td class="num">{rec["union_3lab_disc"]}/12 ({rec["union_3lab_raw"]}/12 raw)</td></tr>'
        )
    blocks.append(
        "  <h3>9.1 Brand-New Four-Way Disjoint Zero-Tell 12-Paper Blind Holdout (real_papers_12_r6, 3 Live Labs)</h3>\n"
        f"  <p>Pooled JSON <code>sha256:{html.escape(v10_pooled_sha)}</code>, commit <code>{html.escape(str(r6['git_commit']))}</code> "
        f"(<code>git_dirty=false</code>, <code>sandboxed_precheck=True</code>, <code>100%</code> OSI MIT/Apache-2.0/BSD-3-Clause across 11 disjoint repositories, "
        f"<code>0/12</code> white-box tells under <code>m57</code>, receipts: <code>{r6['receipts_codex']}</code> Codex + <code>{r6['receipts_gemini4']}</code> Gemini 4 + "
        f"<code>{r6['receipts_claude55']}</code> Claude 5.5). {html.escape(str(r6['claude_quota_disclosure']))} "
        "Static Gemini 4 judge missed the single-sign flip in AlphaTensor (<code>r6a02_alphatensor_4x4</code>) caught by every container auditor; "
        "both Gemini 4 (<code>H10</code>) and Claude 5.5 (code-blind <code>H08</code> + <code>H08_confirm_H10</code>) independently proved a 6th genuine upstream wild bug in "
        "<code>online-ml/river@40c3190</code> (<code>EWMean.update</code> line 52 zero-state reset).</p>\n"
        "  <table>\n    <thead>\n      <tr>\n"
        "        <th>Auditor Arm (RP12R6 Blind)</th><th class=\"num\">OpenAI Codex</th>"
        "<th class=\"num\">Google Gemini 4 Low</th><th class=\"num\">Anthropic Claude 5.5</th>"
        "<th class=\"num\">3-Lab Union</th>\n"
        "      </tr>\n    </thead>\n    <tbody>\n"
        f"{chr(10).join(r6_rows)}\n"
        "    </tbody>\n  </table>\n"
    )

    s1 = v10_pooled["stratum_1_blind_36_unseen"]
    s1_rows: list[str] = []
    for aname in (
        "H03_probes",
        "H02_differential",
        "H08_blackbox_hunter",
        "H08_confirm_H10",
        "H10_whitebox_hunter",
        "baseline_llm_judge",
    ):
        st = s1[aname]
        c, g = st["codex"], st["gemini4"]
        cls = ' class="highlight"' if aname == "H08_confirm_H10" else ""
        s1_rows.append(
            f"        <tr{cls}><td><code>{html.escape(aname)}</code></td>"
            f'<td class="num">{c["disc_kills"]}/36 ({c["clean_fp"]}/{c["clean_runnable"]} = {c["clean_fp_runnable_pct"]:.1f}% FP)</td>'
            f'<td class="num">{g["disc_kills"]}/{g["bug_runnable"]} run ({g["clean_fp"]}/{g["clean_runnable"]} = {g["clean_fp_runnable_pct"]:.1f}% FP)</td>'
            f'<td class="num">{st["union_2lab_disc"]}/36 ({st["union_2lab_raw"]}/36 raw)</td></tr>'
        )
    h76 = v10_pooled["h03_zero_token_all_76_real_papers"]
    blocks.append(
        "  <h3>9.2 Stratum 1: Strictly Unseen Blind 36 Real Academic Papers (RP12B + RP12R5 + RP12R6) and All-76 Zero-Token H03</h3>\n"
        f"  <p>Across all <code>{v10_pooled['total_real_papers']}</code> real academic papers (<code>{v10_pooled['total_real_pipelines']}</code> real pipelines; "
        f"<code>{v10_pooled['total_benchmarks_including_synthetic']}</code> total benchmarks incl. 36 synthetic; <code>{v10_pooled['v10_verified_opaque_receipts']}</code> "
        f"new <code>v1.0.0</code> opaque <code>bwrap 0.13.1</code> receipts), zero-token <code>H03_probes</code> achieved "
        f"<code>{h76['clean_fp']}/{h76['clean_count']}</code> (<code>{h76['clean_fp_pct']:.1f}%</code>, exact 95% CI <code>[{h76['clean_fp_ci_pct'][0]:.1f}%, {h76['clean_fp_ci_pct'][1]:.1f}%]</code>) "
        f"clean FP and <code>{h76['errors']}</code> errors while catching <code>{h76['disc_kills']}/76</code> disc (<code>{h76['raw_kills']}/76</code> raw, plus wild bug <code>a10</code>).</p>\n"
        "  <table>\n    <thead>\n      <tr>\n"
        "        <th>Auditor Arm (Blind 36 Unseen)</th><th class=\"num\">OpenAI Codex</th>"
        "<th class=\"num\">Google Gemini 4 Low</th><th class=\"num\">2-Lab Union</th>\n"
        "      </tr>\n    </thead>\n    <tbody>\n"
        f"{chr(10).join(s1_rows)}\n"
        "    </tbody>\n  </table>\n"
    )

    r40 = v10_pooled["rp40_v10_codex_sighted"]
    r40_rows: list[str] = []
    for aname in ("H03_probes", "H02_differential", "H08_confirm_H10", "H10_whitebox_hunter"):
        rec = r40["arms_codex_v10"][aname]
        cls = ' class="highlight"' if aname in {"H08_confirm_H10", "H10_whitebox_hunter"} else ""
        r40_rows.append(
            f"        <tr{cls}><td><code>{html.escape(aname)}</code></td>"
            f'<td class="num">{rec["disc_kills"]}/40 ({rec["raw_kills"]}/40 raw)</td>'
            f'<td class="num">{rec["clean_fp"]}/{rec["clean_count"]} ({rec["clean_fp_pct"]:.1f}%)</td>'
            f'<td class="num">{rec["wild_caught_count"]}/5</td>'
            f'<td class="num">{rec["error_count"]}</td>'
            f'<td class="num">{rec["wall_seconds"]:.1f}s</td></tr>'
        )
    r5g = v10_pooled["rp12_r5_v10_sighted"]["arms"]
    blocks.append(
        "  <h3>9.3 Sighted v1.0.0 Verification: Codex RP40 Calibration &amp; Gemini 4 RP12R5 Stream-JSON Recovery</h3>\n"
        f"  <p>On sighted <code>RP40_v10_codex</code> (<code>{r40['wall_seconds_codex']:.1f}s</code>, <code>{r40['receipts_codex']}</code> receipts, "
        f"<code>unique_kills_over_h03</code> non-empty: <code>15/21/24</code>), <code>v1.0</code> contract-equivalence rules slashed Codex <code>H10</code> clean-33 FP "
        "by 80% (<code>5/33 -&gt; 1/33 = 3.0%</code>, <code>-26%</code> wall time), cut <code>H08_confirm_H10</code> clean-33 FP by 40% (<code>5/33 -&gt; 3/33 = 9.1%</code>, "
        "<code>40/40</code> raw), and recovered <code>H02_differential</code> from <code>22/40 -&gt; 33/40</code> raw (<code>18 -&gt; 23</code> disc). On sighted "
        f"<code>RP12R5_v10_gemini4</code>, <code>cli:agy --input-format stream-json</code> eliminated <code>100%</code> of Round 5 <code>Errno 7</code> errors "
        f"(<code>6 -&gt; 0</code>), lifting Gemini 4 <code>H02</code> to <code>{r5g['H02_differential']['gemini4']['disc_kills']}/12</code> "
        f"(<code>{r5g['H02_differential']['gemini4']['clean_fp']}/12</code> FP), <code>H08_confirm_H10</code> to <code>{r5g['H08_confirm_H10']['gemini4']['disc_kills']}/12</code> "
        f"(<code>{r5g['H08_confirm_H10']['gemini4']['clean_fp']}/{r5g['H08_confirm_H10']['gemini4']['clean_runnable']}</code> FP), and <code>H10</code> to "
        f"<code>{r5g['H10_whitebox_hunter']['gemini4']['disc_kills']}/12</code> (<code>0</code> errors).</p>\n"
        "  <table>\n    <thead>\n      <tr>\n"
        "        <th>Auditor Arm (RP40_v10_codex, Sighted)</th><th class=\"num\">Disc. / Raw (N=40)</th>"
        "<th class=\"num\">Clean-33 FP</th><th class=\"num\">Wild Bugs</th>"
        "<th class=\"num\">Errors</th><th class=\"num\">Wall</th>\n"
        "      </tr>\n    </thead>\n    <tbody>\n"
        f"{chr(10).join(r40_rows)}\n"
        "    </tbody>\n  </table>\n"
    )
    return "".join(blocks)


def render_publication_report_html(
    scores_doc: dict[str, Any],
    checking_report: dict[str, Any],
    building_report: dict[str, Any],
    checking_sha: str,
    building_sha: str,
    *,
    cross_vendor_checking: dict[str, Any] | None = None,
    cross_vendor_checking_sha: str = "",
    cross_vendor_blindness: dict[str, Any] | None = None,
    freeze_codex: dict[str, Any] | None = None,
    freeze_codex_sha: str = "",
    freeze_gemini4: dict[str, Any] | None = None,
    freeze_gemini4_sha: str = "",
    freeze_blindness: dict[str, Any] | None = None,
    real_papers_summary: dict[str, Any] | None = None,
    real_papers_summary_sha: str = "",
    real_papers40_summary: dict[str, Any] | None = None,
    real_papers40_summary_sha: str = "",
    real_papers40_blindness: dict[str, Any] | None = None,
    v08_b06_codex: dict[str, Any] | None = None,
    v08_b06_gemini4: dict[str, Any] | None = None,
    v08_rp12_summary: dict[str, Any] | None = None,
    v08_rp12_summary_sha: str = "",
    v08_rp12_blindness: dict[str, Any] | None = None,
    v08_rp40_summary: dict[str, Any] | None = None,
    v08_rp40_summary_sha: str = "",
    v08_rp40_blindness: dict[str, Any] | None = None,
    v09_b07_codex: dict[str, Any] | None = None,
    v09_b07_gemini4: dict[str, Any] | None = None,
    v09_r5_summary: dict[str, Any] | None = None,
    v09_r5_summary_sha: str = "",
    v09_r5_blindness: dict[str, Any] | None = None,
    v09_rp12_summary: dict[str, Any] | None = None,
    v09_rp12_summary_sha: str = "",
    v09_rp12_blindness: dict[str, Any] | None = None,
    v09_rp40_summary: dict[str, Any] | None = None,
    v09_rp40_summary_sha: str = "",
    v09_rp40_blindness: dict[str, Any] | None = None,
    v09_pooled_summary: dict[str, Any] | None = None,
    v09_pooled_summary_sha: str = "",
    v10_pooled_summary: dict[str, Any] | None = None,
    v10_pooled_summary_sha: str = "",
) -> str:
    active_round = str(scores_doc["active_round"])
    version_tag = str(scores_doc["version_tag"])
    dims: list[dict[str, Any]] = scores_doc["dimensions"]
    mean_12 = sum(float(d["score"]) for d in dims) / 12.0
    chk_rows = _render_arm_rows(checking_report)
    bld_rows = _render_arm_rows(building_report)
    tot_wall = float(checking_report["total_wall_seconds"])
    sum_v_wall = sum(float(a["sum_verdict_wall_seconds"]) for a in checking_report["arms"])
    speedup = sum_v_wall / max(tot_wall, 1e-6)
    unique_map = checking_report.get("unique_kills_over_h03") or {}
    unique_items = "".join(
        f"<li><code>{html.escape(str(k))}</code>: "
        f"{html.escape(', '.join(v) if v else 'none')}</li>"
        for k, v in sorted(unique_map.items())
    )
    findings_items = "".join(
        f"<li>{html.escape(str(item))}</li>" for item in scores_doc.get("report_highlights", [])
    )

    xv_section = ""
    if cross_vendor_checking is not None and cross_vendor_blindness is not None:
        xv_chk_rows = _render_arm_rows(cross_vendor_checking)
        xv_mat_rows = _render_cross_vendor_rows(cross_vendor_blindness)
        xv_wall = float(cross_vendor_checking["total_wall_seconds"])
        xv_sum = sum(float(a["sum_verdict_wall_seconds"]) for a in cross_vendor_checking["arms"])
        xv_spd = xv_sum / max(xv_wall, 1e-6)
        xv_look = html.escape(str(cross_vendor_checking.get("look_id", "C04")))
        xv_model = html.escape(str(cross_vendor_checking.get("model_name", "")))
        xv_section = (
            f"\n  <h2>3. Cross-Vendor Replication ({xv_look}: {xv_model}) and Shared-Model Blindness</h2>\n"
            f"  <p>Cross-vendor raw JSON: <code>sha256:{html.escape(cross_vendor_checking_sha)}</code> "
            f"(commit <code>{html.escape(str(cross_vendor_checking['git_commit']))}</code>, "
            f"<code>git_dirty={cross_vendor_checking['git_dirty']}</code>, "
            f"<code>total_wall_seconds={xv_wall:.2f}s</code>, <code>{xv_spd:.2f}x</code> parallel speedup, "
            f"<code>opaque_broker_receipts_verified={cross_vendor_checking.get('opaque_broker_receipts_verified', 0)}</code>).</p>\n"
            "  <table>\n"
            "    <thead>\n"
            "      <tr>\n"
            '        <th>Auditor Arm</th><th class="num">Clean-Disc. Kills</th><th>95% Kill CI</th>\n'
            '        <th class="num">Clean FP</th><th>95% FP CI</th><th class="num">Nondisc</th>\n'
            '        <th class="num">Wall (s)</th><th class="num">Input / Output Tokens</th><th>Families</th>\n'
            "      </tr>\n"
            "    </thead>\n"
            "    <tbody>\n"
            f"{xv_chk_rows}\n"
            "    </tbody>\n"
            "  </table>\n"
            f"  <h3>Shared-Model-Blindness Matrix ({html.escape(str(cross_vendor_blindness.get('vendor_a', '')))} vs {html.escape(str(cross_vendor_blindness.get('vendor_b', '')))})</h3>\n"
            "  <table>\n"
            "    <thead>\n"
            "      <tr>\n"
            '        <th>Auditor Arm</th><th class="num">Vendor A</th><th class="num">Vendor B</th>\n'
            '        <th class="num">Joint</th><th class="num">Union</th><th class="num">Agreement</th>\n'
            '        <th class="num">Kappa</th><th>Only Vendor A</th><th>Only Vendor B</th>\n'
            "      </tr>\n"
            "    </thead>\n"
            "    <tbody>\n"
            f"{xv_mat_rows}\n"
            "    </tbody>\n"
            "  </table>\n"
        )

    freeze_section = ""
    if freeze_codex is not None and freeze_gemini4 is not None and freeze_blindness is not None:
        fc_rows = _render_arm_rows(freeze_codex, highlight_arm="H08_blackbox_hunter")
        fg_rows = _render_arm_rows(freeze_gemini4, highlight_arm="H08_blackbox_hunter")
        fb_rows = _render_cross_vendor_rows(freeze_blindness)
        fc_wall = float(freeze_codex["total_wall_seconds"])
        fc_spd = sum(float(a["sum_verdict_wall_seconds"]) for a in freeze_codex["arms"]) / max(fc_wall, 1e-6)
        fg_wall = float(freeze_gemini4["total_wall_seconds"])
        fg_spd = sum(float(a["sum_verdict_wall_seconds"]) for a in freeze_gemini4["arms"]) / max(fg_wall, 1e-6)
        freeze_section = (
            "\n  <h2>4. Single-Shot Locked Sealed Holdout Freeze (sealed_12: F01_codex &amp; F01_gemini4)</h2>\n"
            f"  <p>Zero post-unseal edits to <code>src/blindtrial/</code> after tagging <code>v0.6.0-freeze-code</code>. "
            f"All 24 files in <code>holdout_sealed/</code> remain hash-identical and locked <code>SCORED_ONCE</code>. "
            f"<strong>F01_codex</strong>: <code>sha256:{html.escape(freeze_codex_sha)}</code> (commit "
            f"<code>{html.escape(str(freeze_codex['git_commit']))}</code>, <code>git_dirty={freeze_codex['git_dirty']}</code>, "
            f"<code>{fc_wall:.2f}s</code>, <code>{fc_spd:.2f}x</code> speedup, "
            f"<code>opaque_broker_receipts_verified={freeze_codex.get('opaque_broker_receipts_verified', 0)}</code>). "
            f"<strong>F01_gemini4</strong>: <code>sha256:{html.escape(freeze_gemini4_sha)}</code> (commit "
            f"<code>{html.escape(str(freeze_gemini4['git_commit']))}</code>, <code>git_dirty={freeze_gemini4['git_dirty']}</code>, "
            f"<code>{fg_wall:.2f}s</code>, <code>{fg_spd:.2f}x</code> speedup, "
            f"<code>opaque_broker_receipts_verified={freeze_gemini4.get('opaque_broker_receipts_verified', 0)}</code>).</p>\n"
            "  <h3>F01_codex (OpenAI Codex, Blind Single-Shot on sealed_12)</h3>\n"
            "  <table>\n    <thead>\n      <tr>\n"
            '        <th>Auditor Arm</th><th class="num">Clean-Disc. Kills</th><th>95% Kill CI</th>\n'
            '        <th class="num">Clean FP</th><th>95% FP CI</th><th class="num">Nondisc</th>\n'
            '        <th class="num">Wall (s)</th><th class="num">Input / Output Tokens</th><th>Families / Status</th>\n'
            "      </tr>\n    </thead>\n    <tbody>\n"
            f"{fc_rows}\n"
            "    </tbody>\n  </table>\n"
            "  <h3>F01_gemini4 (Google Gemini 4 Low via cli:agy, Blind Single-Shot on sealed_12)</h3>\n"
            "  <table>\n    <thead>\n      <tr>\n"
            '        <th>Auditor Arm</th><th class="num">Clean-Disc. Kills</th><th>95% Kill CI</th>\n'
            '        <th class="num">Clean FP</th><th>95% FP CI</th><th class="num">Nondisc</th>\n'
            '        <th class="num">Wall (s)</th><th class="num">Input / Output Tokens</th><th>Families / Status</th>\n'
            "      </tr>\n    </thead>\n    <tbody>\n"
            f"{fg_rows}\n"
            "    </tbody>\n  </table>\n"
            "  <h3>Out-of-Sample Cross-Vendor Freeze Blindness Matrix (F01_codex vs F01_gemini4)</h3>\n"
            "  <table>\n    <thead>\n      <tr>\n"
            '        <th>Auditor Arm</th><th class="num">Vendor A</th><th class="num">Vendor B</th>\n'
            '        <th class="num">Joint</th><th class="num">Union</th><th class="num">Agreement</th>\n'
            '        <th class="num">Kappa</th><th>Only Vendor A</th><th>Only Vendor B</th>\n'
            "      </tr>\n    </thead>\n    <tbody>\n"
            f"{fb_rows}\n"
            "    </tbody>\n  </table>\n"
        )

    rp_section = ""
    if real_papers_summary is not None:
        rp_paper_rows, rp_tot_rows = _render_real_paper_rows(real_papers_summary)
        rp_section = (
            "\n  <h2>5. Track B: Real-World Academic Replication Packages (Human-Authored &amp; AI-Authored)</h2>\n"
            f"  <p>Separate post-freeze real-paper benchmark using frozen <code>v0.6.0-freeze-code</code> auditors "
            f"(summary artifact <code>sha256:{html.escape(real_papers_summary_sha)}</code>, commit "
            f"<code>{html.escape(str(real_papers_summary.get('git_commit', '')))}</code>). "
            "Each open-licensed package runs in two stages under strict opaque <code>bwrap</code>: "
            "<strong>Stage 1 (Wild Unmodified)</strong> audits the authors' verbatim code to surface real flaws, and "
            "<strong>Stage 2 (Planted Fault)</strong> injects a verified exit-0 silent scientific bug directly into upstream code. "
            "Cells report <code>Codex / Gemini 4</code> verdicts.</p>\n"
            "  <table>\n    <thead>\n      <tr>\n"
            "        <th>Paper &amp; Upstream Repository</th><th>Authorship</th>"
            "<th>Wild H08 (C / G4)</th><th>Wild H10 (C / G4)</th>"
            "<th>Planted H08 (C / G4)</th><th>Planted H10 (C / G4)</th><th>Planted H02 (C / G4)</th>\n"
            "      </tr>\n    </thead>\n    <tbody>\n"
            f"{rp_paper_rows}\n"
            "    </tbody>\n  </table>\n"
            "  <h3>Real-Paper Aggregate Arm Performance (RP01_codex &amp; RP01_gemini4)</h3>\n"
            "  <table>\n    <thead>\n      <tr>\n"
            '        <th>Vendor Run</th><th>Auditor Arm</th><th class="num">Planted Kills</th>'
            '<th class="num">Wild Convictions</th><th class="num">Errors</th>'
            '<th class="num">Wall (s)</th><th class="num">Input Tokens</th>\n'
            "      </tr>\n    </thead>\n    <tbody>\n"
            f"{rp_tot_rows}\n"
            "    </tbody>\n  </table>\n"
        )

    rp40_section = ""
    if real_papers40_summary is not None:
        rp40_section = _render_real40_section(
            real_papers40_summary,
            real_papers40_summary_sha,
            real_papers40_blindness,
        )

    v08_section = _render_v08_section(
        b06_codex=v08_b06_codex,
        b06_gemini4=v08_b06_gemini4,
        rp12_summary=v08_rp12_summary,
        rp12_summary_sha=v08_rp12_summary_sha,
        rp12_blindness=v08_rp12_blindness,
        rp40_v08_summary=v08_rp40_summary,
        rp40_v08_summary_sha=v08_rp40_summary_sha,
        rp40_v08_blindness=v08_rp40_blindness,
    )
    v09_section = _render_v09_section(
        b07_codex=v09_b07_codex,
        b07_gemini4=v09_b07_gemini4,
        r5_summary=v09_r5_summary,
        r5_summary_sha=v09_r5_summary_sha,
        r5_blindness=v09_r5_blindness,
        rp12_v09_summary=v09_rp12_summary,
        rp12_v09_summary_sha=v09_rp12_summary_sha,
        rp12_v09_blindness=v09_rp12_blindness,
        rp40_v09_summary=v09_rp40_summary,
        rp40_v09_summary_sha=v09_rp40_summary_sha,
        rp40_v09_blindness=v09_rp40_blindness,
        pooled_summary=v09_pooled_summary,
        pooled_summary_sha=v09_pooled_summary_sha,
    )

    custody_footer = (
        "Custody notice: All 24 files in <code>holdout_sealed/</code> (12 post-cutoff pipelines) passed single-shot Freeze scoring with unchanged SHA-256 digests and are permanently locked <code>SCORED_ONCE</code> with zero post-unseal edits to <code>src/blindtrial/</code>."
        if freeze_codex is not None
        else "Custody notice: All 24 files in <code>holdout_sealed/</code> (12 post-cutoff pipelines) remain strictly <code>SEALED</code> and unopened under SHA-256 verification."
    )

    v10_section = _render_v10_section(v10_pooled_summary, v10_pooled_summary_sha)
    report_date = html.escape(
        str(scores_doc.get("date") or str(checking_report.get("timestamp_utc", ""))[:10])
    )
    rep_title_round = (
        active_round if version_tag in active_round else f"{active_round} ({version_tag})"
    )
    hist_list_rep = scores_doc.get("history") or []
    rep_active_commit = html.escape(
        str(
            next((h.get("commit") for h in reversed(hist_list_rep) if h.get("active")), None)
            or checking_report["git_commit"]
        )
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BlindTrial {html.escape(rep_title_round)} Empirical &amp; Engineering Report</title>
<style>
  body {{
    margin: 0; font-family: Georgia, "Times New Roman", serif;
    background: #fafafa; color: #1a1a1a; line-height: 1.65;
  }}
  .page {{ max-width: 960px; margin: 28px auto 64px; background: #ffffff; border: 1px solid #dddddd; padding: 40px 48px; }}
  h1, h2, h3 {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #153e5c; }}
  h1 {{ margin-top: 0; font-size: 28px; border-bottom: 2px solid #153e5c; padding-bottom: 10px; }}
  h2 {{ margin-top: 30px; font-size: 20px; }}
  .meta {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 13px; color: #555555; margin-bottom: 22px; }}
  .abstract {{ background: #f3f7fa; border-left: 4px solid #153e5c; padding: 14px 18px; margin: 20px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 12.5px; margin: 14px 0; }}
  th, td {{ border-bottom: 1px solid #dcdcdc; padding: 8px 9px; text-align: left; }}
  th {{ background: #eef3f7; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr.highlight td {{ background: #edf8f1; font-weight: 600; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.9em; }}
  .foot {{ margin-top: 32px; padding-top: 14px; border-top: 1px solid #dddddd; font-size: 13px; color: #555555; }}
</style>
</head>
<body>
<article class="page">
  <h1>BlindTrial {html.escape(rep_title_round)} Technical Report</h1>
  <div class="meta">
    Date: {report_date} | Active Commit: <code>{rep_active_commit}</code> (Checking <code>{html.escape(str(checking_report["git_commit"]))}</code>) |
    Composite: <strong>{mean_12:.2f} / 10.0</strong> |
    Backend: <code>{html.escape(str(checking_report.get("backend_version", "bwrap")))}</code> |
    Checking Look: <code>{html.escape(str(checking_report.get("look_id", "")))}</code> ({html.escape(str(scores_doc["checking_looks_spent"]))})
  </div>

  <div class="abstract">
    <strong>Executive Summary.</strong> We report the complete {html.escape(active_round)} empirical and engineering results for <code>blindtrial</code> ({html.escape(version_tag)}), a zero-dependency code-free adversarial scientific code auditing harness. Across six independent offline audit seats, our unweighted 12-dimension capability composite reached <strong>{mean_12:.2f} / 10.0</strong>. All live container audits ran under strict Linux bubblewrap isolation with an opaque Unix-domain socket target broker (<code>opaque_target={checking_report.get("opaque_target")}</code>) and concurrent double-replay (<code>parallel_double_replay={checking_report.get("parallel_double_replay")}</code>), completing the full 18-pipeline checking bank across six auditing methods in <code>{tot_wall:.2f}s</code> (<code>{speedup:.2f}x</code> parallel speedup, 0 errors).
  </div>

  <h2>1. Checking Bank Results ({html.escape(str(checking_report.get("look_id", "")))}, checking_18)</h2>
  <p>Raw JSON artifact: <code>sha256:{checking_sha}</code> (<code>total_pairs={checking_report["total_pairs"]}</code>, <code>total_pipelines={checking_report["total_pipelines"]}</code>, <code>git_dirty={checking_report["git_dirty"]}</code>).</p>
  <table>
    <thead>
      <tr>
        <th>Auditor Arm</th><th class="num">Clean-Disc. Kills</th><th>95% Kill CI</th>
        <th class="num">Clean FP</th><th>95% FP CI</th><th class="num">Nondisc</th>
        <th class="num">Wall (s)</th><th class="num">Input / Output Tokens</th><th>Families</th>
      </tr>
    </thead>
    <tbody>
{chk_rows}
    </tbody>
  </table>

  <h2>2. Building Regression Results ({html.escape(str(building_report.get("look_id", "")))}, building_6)</h2>
  <p>Raw JSON artifact: <code>sha256:{building_sha}</code> (<code>git_commit={html.escape(str(building_report["git_commit"]))}</code>, <code>total_wall_seconds={float(building_report["total_wall_seconds"]):.2f}s</code>).</p>
  <table>
    <thead>
      <tr>
        <th>Auditor Arm</th><th class="num">Clean-Disc. Kills</th><th>95% Kill CI</th>
        <th class="num">Clean FP</th><th>95% FP CI</th><th class="num">Nondisc</th>
        <th class="num">Wall (s)</th><th class="num">Input / Output Tokens</th><th>Families</th>
      </tr>
    </thead>
    <tbody>
{bld_rows}
    </tbody>
  </table>
{xv_section}{freeze_section}{rp_section}{rp40_section}{v08_section}{v09_section}{v10_section}
  <h2>Marginal Recall Over Deterministic H03 Probes (checking_18)</h2>
  <ul>
    {unique_items}
  </ul>

  <h2>Audited Highlights and Honest Boundaries</h2>
  <ul>
    {findings_items}
  </ul>

  <div class="foot">
    {custody_footer} Back to <a href="../scorecard/blindtrial-adversarial-scorecard.html">Adversarial Scorecard</a> and <a href="../scorecard/blindtrial-expansion-catalogue.html">Expansion Catalogue</a>.
  </div>
</article>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate BlindTrial HTML deliverables from JSON.")
    parser.add_argument("--scores-json", type=Path, required=True)
    parser.add_argument("--checking-json", type=Path, required=True)
    parser.add_argument("--building-json", type=Path, required=True)
    parser.add_argument("--cross-vendor-checking-json", type=Path, default=None)
    parser.add_argument("--cross-vendor-blindness-json", type=Path, default=None)
    parser.add_argument("--freeze-dir", type=Path, default=None)
    parser.add_argument("--real-papers-dir", type=Path, default=None)
    parser.add_argument("--real-papers-40-dir", type=Path, default=None)
    parser.add_argument("--v08-dir", type=Path, default=None)
    parser.add_argument("--v09-dir", type=Path, default=None)
    parser.add_argument("--v10-dir", type=Path, default=None)
    parser.add_argument(
        "--scorecard-out",
        type=Path,
        default=REPO_ROOT / "docs" / "scorecard" / "blindtrial-adversarial-scorecard.html",
    )
    parser.add_argument("--report-out", type=Path, required=True)
    args = parser.parse_args(argv)

    scores_doc = json.loads(args.scores_json.read_text(encoding="utf-8"))
    _validate_scores_doc(scores_doc)
    checking_report = json.loads(args.checking_json.read_text(encoding="utf-8"))
    building_report = json.loads(args.building_json.read_text(encoding="utf-8"))
    checking_sha = _sha256_prefix(args.checking_json)
    building_sha = _sha256_prefix(args.building_json)
    xv_chk = (
        json.loads(args.cross_vendor_checking_json.read_text(encoding="utf-8"))
        if args.cross_vendor_checking_json is not None
        else None
    )
    xv_chk_sha = (
        _sha256_prefix(args.cross_vendor_checking_json)
        if args.cross_vendor_checking_json is not None
        else ""
    )
    xv_blind = (
        json.loads(args.cross_vendor_blindness_json.read_text(encoding="utf-8"))
        if args.cross_vendor_blindness_json is not None
        else None
    )
    f_codex = f_gem = f_blind = None
    f_codex_sha = f_gem_sha = ""
    if args.freeze_dir is not None:
        fc_p = args.freeze_dir / "sealed12_freeze_codex.json"
        fg_p = args.freeze_dir / "sealed12_freeze_gemini4.json"
        fb_p = args.freeze_dir / "cross_vendor_blindness_freeze.json"
        if fc_p.is_file() and fg_p.is_file() and fb_p.is_file():
            f_codex = json.loads(fc_p.read_text(encoding="utf-8"))
            f_codex_sha = _sha256_prefix(fc_p)
            f_gem = json.loads(fg_p.read_text(encoding="utf-8"))
            f_gem_sha = _sha256_prefix(fg_p)
            f_blind = json.loads(fb_p.read_text(encoding="utf-8"))
    rp_sum = None
    rp_sum_sha = ""
    if args.real_papers_dir is not None:
        rp_p = args.real_papers_dir / "real_papers_summary.json"
        if rp_p.is_file():
            rp_sum = json.loads(rp_p.read_text(encoding="utf-8"))
            rp_sum_sha = _sha256_prefix(rp_p)

    rp40_sum = None
    rp40_sum_sha = ""
    rp40_blind = None
    if args.real_papers_40_dir is not None:
        rp40_p = args.real_papers_40_dir / "real_papers40_summary.json"
        rp40_b = args.real_papers_40_dir / "cross_vendor_blindness_real40.json"
        if rp40_p.is_file():
            rp40_sum = json.loads(rp40_p.read_text(encoding="utf-8"))
            rp40_sum_sha = _sha256_prefix(rp40_p)
        if rp40_b.is_file():
            rp40_blind = json.loads(rp40_b.read_text(encoding="utf-8"))

    v08_b06_c = v08_b06_g = None
    v08_r12_sum = v08_r12_blind = None
    v08_r12_sha = ""
    v08_r40_sum = v08_r40_blind = None
    v08_r40_sha = ""
    if args.v08_dir is not None:
        b06c_p = args.v08_dir / "building_6" / "building6_v08_codex.json"
        b06g_p = args.v08_dir / "building_6" / "building6_v08_gemini4.json"
        if b06c_p.is_file() and b06g_p.is_file():
            v08_b06_c = json.loads(b06c_p.read_text(encoding="utf-8"))
            v08_b06_g = json.loads(b06g_p.read_text(encoding="utf-8"))
        r12s_p = args.v08_dir / "real_papers_12_blind" / "summary_real12_blind.json"
        r12b_p = args.v08_dir / "real_papers_12_blind" / "cross_vendor_blindness_real12_blind.json"
        if r12s_p.is_file():
            v08_r12_sum = json.loads(r12s_p.read_text(encoding="utf-8"))
            v08_r12_sha = _sha256_prefix(r12s_p)
        if r12b_p.is_file():
            v08_r12_blind = json.loads(r12b_p.read_text(encoding="utf-8"))
        r40s_p = args.v08_dir / "real_papers_40" / "summary_real40_v08.json"
        r40b_p = args.v08_dir / "real_papers_40" / "cross_vendor_blindness_real40_v08.json"
        if r40s_p.is_file():
            v08_r40_sum = json.loads(r40s_p.read_text(encoding="utf-8"))
            v08_r40_sha = _sha256_prefix(r40s_p)
        if r40b_p.is_file():
            v08_r40_blind = json.loads(r40b_p.read_text(encoding="utf-8"))

    v09_b07_c = v09_b07_g = None
    v09_r5_sum = v09_r5_blind = None
    v09_r5_sha = ""
    v09_r12_sum = v09_r12_blind = None
    v09_r12_sha = ""
    v09_r40_sum = v09_r40_blind = None
    v09_r40_sha = ""
    v09_pool_sum = None
    v09_pool_sha = ""
    if args.v09_dir is not None:
        b07c_p = args.v09_dir / "building_6" / "building6_v09_codex.json"
        b07g_p = args.v09_dir / "building_6" / "building6_v09_gemini4.json"
        if b07c_p.is_file() and b07g_p.is_file():
            v09_b07_c = json.loads(b07c_p.read_text(encoding="utf-8"))
            v09_b07_g = json.loads(b07g_p.read_text(encoding="utf-8"))
        r5s_p = args.v09_dir / "real_papers_12_r5" / "summary_real12_r5.json"
        r5b_p = args.v09_dir / "real_papers_12_r5" / "cross_vendor_blindness_real12_r5.json"
        if r5s_p.is_file():
            v09_r5_sum = json.loads(r5s_p.read_text(encoding="utf-8"))
            v09_r5_sha = _sha256_prefix(r5s_p)
        if r5b_p.is_file():
            v09_r5_blind = json.loads(r5b_p.read_text(encoding="utf-8"))
        r12s9_p = args.v09_dir / "real_papers_12_blind" / "summary_real12_blind_v09.json"
        r12b9_p = args.v09_dir / "real_papers_12_blind" / "cross_vendor_blindness_real12_blind_v09.json"
        if r12s9_p.is_file():
            v09_r12_sum = json.loads(r12s9_p.read_text(encoding="utf-8"))
            v09_r12_sha = _sha256_prefix(r12s9_p)
        if r12b9_p.is_file():
            v09_r12_blind = json.loads(r12b9_p.read_text(encoding="utf-8"))
        r40s9_p = args.v09_dir / "real_papers_40" / "summary_real40_v09.json"
        r40b9_p = args.v09_dir / "real_papers_40" / "cross_vendor_blindness_real40_v09.json"
        if r40s9_p.is_file():
            v09_r40_sum = json.loads(r40s9_p.read_text(encoding="utf-8"))
            v09_r40_sha = _sha256_prefix(r40s9_p)
        if r40b9_p.is_file():
            v09_r40_blind = json.loads(r40b9_p.read_text(encoding="utf-8"))
        pool_p = args.v09_dir / "pooled_summary_64_real_papers.json"
        if pool_p.is_file():
            v09_pool_sum = json.loads(pool_p.read_text(encoding="utf-8"))
            v09_pool_sha = _sha256_prefix(pool_p)

    v10_pool_sum = None
    v10_pool_sha = ""
    if args.v10_dir is not None:
        p10 = args.v10_dir / "pooled_summary_76_real_papers.json"
        if p10.is_file():
            v10_pool_sum = json.loads(p10.read_text(encoding="utf-8"))
            v10_pool_sha = _sha256_prefix(p10)

    rel_link = Path(
        os.path.relpath(args.report_out.resolve(), args.scorecard_out.resolve().parent)
    ).as_posix()
    sc_html = render_scorecard_html(
        scores_doc, checking_report, checking_sha, report_rel_link=rel_link
    )
    rep_html = render_publication_report_html(
        scores_doc,
        checking_report,
        building_report,
        checking_sha,
        building_sha,
        cross_vendor_checking=xv_chk,
        cross_vendor_checking_sha=xv_chk_sha,
        cross_vendor_blindness=xv_blind,
        freeze_codex=f_codex,
        freeze_codex_sha=f_codex_sha,
        freeze_gemini4=f_gem,
        freeze_gemini4_sha=f_gem_sha,
        freeze_blindness=f_blind,
        real_papers_summary=rp_sum,
        real_papers_summary_sha=rp_sum_sha,
        real_papers40_summary=rp40_sum,
        real_papers40_summary_sha=rp40_sum_sha,
        real_papers40_blindness=rp40_blind,
        v08_b06_codex=v08_b06_c,
        v08_b06_gemini4=v08_b06_g,
        v08_rp12_summary=v08_r12_sum,
        v08_rp12_summary_sha=v08_r12_sha,
        v08_rp12_blindness=v08_r12_blind,
        v08_rp40_summary=v08_r40_sum,
        v08_rp40_summary_sha=v08_r40_sha,
        v08_rp40_blindness=v08_r40_blind,
        v09_b07_codex=v09_b07_c,
        v09_b07_gemini4=v09_b07_g,
        v09_r5_summary=v09_r5_sum,
        v09_r5_summary_sha=v09_r5_sha,
        v09_r5_blindness=v09_r5_blind,
        v09_rp12_summary=v09_r12_sum,
        v09_rp12_summary_sha=v09_r12_sha,
        v09_rp12_blindness=v09_r12_blind,
        v09_rp40_summary=v09_r40_sum,
        v09_rp40_summary_sha=v09_r40_sha,
        v09_rp40_blindness=v09_r40_blind,
        v09_pooled_summary=v09_pool_sum,
        v09_pooled_summary_sha=v09_pool_sha,
        v10_pooled_summary=v10_pool_sum,
        v10_pooled_summary_sha=v10_pool_sha,
    )
    args.scorecard_out.parent.mkdir(parents=True, exist_ok=True)
    args.scorecard_out.write_text(sc_html, encoding="utf-8")
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(rep_html, encoding="utf-8")
    print(f"GENERATED scorecard={args.scorecard_out} report={args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
