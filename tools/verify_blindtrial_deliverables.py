#!/usr/bin/env python3
"""Permanent CI deliverable verifier for BlindTrial Round scorecards, playbook, and raw JSONs.

Enforces mechanical anti-regression invariants across four mandatory check families:
  1. Prose, markup, and version hygiene (zero em dashes, HTML/SVG tag balance, version sync).
  2. Scorecard HTML and Rival Matrix internal consistency (12 cards, bands, composite, SVG).
  3. Expansion Catalogue, Living Playbook, and RMI custody sync (look budget, sealed SHA-256).
  4. Verbatim raw JSON cross-checks (internal additivity, strict backend, STATUS/HTML sync).

Exits 0 ONLY when every check passes with 0 findings; exits 1 with exact mismatches otherwise.
Includes `--self-test` proving the clean fixture passes and 22/22 planted fabrications fail.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import tempfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

HTML5_VOID_TAGS: frozenset[str] = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
RAW_TEXT_TAGS: frozenset[str] = frozenset({"script", "style"})
EM_DASH_RE = re.compile(r"(?:\u2014|&mdash;|&#8212;|&#x2014;)", re.IGNORECASE)


@dataclass(frozen=True)
class Finding:
    check_id: str
    file: str
    line: int
    message: str

    def format(self) -> str:
        loc = f"{self.file}:{self.line}" if self.line > 0 else self.file
        return f"FAIL [{self.check_id}] {loc}: {self.message}"


class _TagBalanceParser(HTMLParser):
    """Strict HTML/SVG tag-balance checker with exact line numbers."""

    def __init__(self, filename: str) -> None:
        super().__init__(convert_charrefs=False)
        self.filename = filename
        self.stack: list[tuple[str, int]] = []
        self.findings: list[Finding] = []
        self._in_raw: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        t = tag.lower()
        if self._in_raw is not None:
            return
        if t in HTML5_VOID_TAGS:
            return
        line, _ = self.getpos()
        self.stack.append((t, line))
        if t in RAW_TEXT_TAGS:
            self._in_raw = t

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del tag, attrs

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        line, _ = self.getpos()
        if self._in_raw is not None:
            if t != self._in_raw:
                return
            self._in_raw = None
        if t in HTML5_VOID_TAGS:
            return
        if not self.stack:
            self.findings.append(
                Finding("html_tag_balance", self.filename, line, f"Unexpected closing </{t}>")
            )
            return
        open_tag, open_line = self.stack.pop()
        if open_tag != t:
            self.findings.append(
                Finding(
                    "html_tag_balance",
                    self.filename,
                    line,
                    f"Closing </{t}> mismatches <{open_tag}> opened at line {open_line}",
                )
            )

    def finalize(self) -> list[Finding]:
        for open_tag, open_line in self.stack:
            self.findings.append(
                Finding("html_tag_balance", self.filename, open_line, f"Unclosed <{open_tag}>")
            )
        return self.findings


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_finite_recursive(
    obj: Any, path_str: str, filename: str, findings: list[Finding]
) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            findings.append(
                Finding("json_non_finite", filename, 0, f"Non-finite float at {path_str}: {obj!r}")
            )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_recursive(v, f"{path_str}.{k}", filename, findings)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_finite_recursive(item, f"{path_str}[{idx}]", filename, findings)


def _check_em_dashes(paths: list[Path], root: Path, findings: list[Finding]) -> None:
    for p in paths:
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if EM_DASH_RE.search(line):
                findings.append(Finding("em_dash", rel, lineno, "Forbidden em dash found"))


def _check_html_balance(paths: list[Path], root: Path, findings: list[Finding]) -> None:
    for p in paths:
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        parser = _TagBalanceParser(rel)
        parser.feed(p.read_text(encoding="utf-8"))
        parser.close()
        findings.extend(parser.finalize())


def _check_version_sync(root: Path, scorecard_path: Path, findings: list[Finding]) -> None:
    pyproj = root / "pyproject.toml"
    init_py = root / "src" / "blindtrial" / "__init__.py"
    status_md = root / "STATUS.md"

    m_proj = re.search(r'^version\s*=\s*"([^"]+)"', pyproj.read_text(encoding="utf-8"), re.M)
    m_init = re.search(r'^__version__\s*=\s*"([^"]+)"', init_py.read_text(encoding="utf-8"), re.M)
    v_proj = m_proj.group(1) if m_proj else ""
    v_init = m_init.group(1) if m_init else ""
    if not v_proj or v_proj != v_init:
        findings.append(
            Finding(
                "version_sync",
                "pyproject.toml",
                0,
                f"pyproject.toml version {v_proj!r} != __init__.py __version__ {v_init!r}",
            )
        )
    if status_md.is_file() and f"v{v_proj}" not in status_md.read_text(encoding="utf-8"):
        findings.append(
            Finding("version_sync", "STATUS.md", 0, f"STATUS.md missing active version v{v_proj}")
        )
    if scorecard_path.is_file() and f"v{v_proj}" not in scorecard_path.read_text(encoding="utf-8"):
        findings.append(
            Finding(
                "version_sync",
                scorecard_path.relative_to(root).as_posix(),
                0,
                f"Scorecard HTML missing active version v{v_proj}",
            )
        )


def _check_scorecard_html(root: Path, scorecard_path: Path, findings: list[Finding]) -> None:
    rel = scorecard_path.relative_to(root).as_posix()
    if not scorecard_path.is_file():
        findings.append(Finding("card_completeness", rel, 0, "Missing Scorecard HTML deliverable"))
        return
    text = scorecard_path.read_text(encoding="utf-8")

    # Masthead active round
    m_round = re.search(r'data-active-round="([^"]+)"', text)
    active_round = m_round.group(1) if m_round else ""
    if not active_round:
        findings.append(Finding("active_round_header", rel, 0, "Missing data-active-round attr"))

    # 12 dimension cards
    card_pat = re.compile(
        r'data-dim="(\d+)"[^>]*data-score="([0-9.]+)"[^>]*'
        r'data-band="(crit|dev|front|bic)"[^>]*data-round="([^"]+)"'
    )
    scores_by_dim: dict[int, float] = {}
    band_counts = {"crit": 0, "dev": 0, "front": 0, "bic": 0}
    for m in card_pat.finditer(text):
        dim_id = int(m.group(1))
        sc = float(m.group(2))
        band = m.group(3)
        card_round = m.group(4)
        if dim_id in scores_by_dim:
            findings.append(
                Finding("card_completeness", rel, 0, f"Duplicate card for Dim {dim_id}")
            )
        scores_by_dim[dim_id] = sc
        expected_band = (
            "crit" if sc < 5.0 else ("dev" if sc < 7.0 else ("bic" if sc >= 9.0 else "front"))
        )
        if band != expected_band:
            findings.append(
                Finding(
                    "band_class_mismatch",
                    rel,
                    0,
                    f"Dim {dim_id} score {sc} tagged {band!r}, expected {expected_band!r}",
                )
            )
        if band in {"front", "bic"}:
            band_counts["front"] += 1
        if band == "bic":
            band_counts["bic"] += 1
        if band == "crit":
            band_counts["crit"] += 1
        if band == "dev":
            band_counts["dev"] += 1
        if active_round and card_round != active_round:
            findings.append(
                Finding(
                    "active_round_header",
                    rel,
                    0,
                    f"Dim {dim_id} card round {card_round!r} != masthead {active_round!r}",
                )
            )

    if set(scores_by_dim.keys()) != set(range(1, 13)):
        findings.append(
            Finding(
                "card_completeness",
                rel,
                0,
                f"Expected exact Dim 1..12 cards, got {sorted(scores_by_dim.keys())}",
            )
        )
        return

    # KPI band counts & unweighted composite mean
    mean_12 = sum(scores_by_dim.values()) / 12.0
    m_comp = re.search(r'data-kpi-composite="([0-9.]+)"', text)
    if not m_comp or abs(float(m_comp.group(1)) - mean_12) > 0.015:
        shown = m_comp.group(1) if m_comp else "missing"
        findings.append(
            Finding(
                "composite_math",
                rel,
                0,
                f"KPI composite {shown} disagrees with unweighted 12-dim mean {mean_12:.2f}",
            )
        )
    for kpi_key, expected_n in (
        ("data-kpi-crit", band_counts["crit"]),
        ("data-kpi-dev", band_counts["dev"]),
        ("data-kpi-front", band_counts["front"]),
    ):
        mk = re.search(rf'{kpi_key}="(\d+)"', text)
        if not mk or int(mk.group(1)) != expected_n:
            findings.append(
                Finding(
                    "band_count_sync",
                    rel,
                    0,
                    f"{kpi_key} mismatch: html={mk.group(1) if mk else 'missing'} vs {expected_n}",
                )
            )

    # Inline SVG bar geometry check (data-svg-dim, data-svg-scale, width)
    m_scale = re.search(r'data-svg-scale="([0-9.]+)"', text)
    svg_scale = float(m_scale.group(1)) if m_scale else 30.0
    svg_dims: set[int] = set()
    for m in re.finditer(r'data-svg-dim="(\d+)"[^>]*width="([0-9.]+)"', text):
        dim_id = int(m.group(1))
        width = float(m.group(2))
        svg_dims.add(dim_id)
        expected_w = scores_by_dim[dim_id] * svg_scale
        if abs(width - expected_w) > 1.0:
            findings.append(
                Finding(
                    "svg_geometry",
                    rel,
                    0,
                    f"SVG bar Dim {dim_id} width={width:.1f} != expected {expected_w:.1f}",
                )
            )
    if svg_dims != set(range(1, 13)):
        findings.append(
            Finding(
                "svg_geometry", rel, 0, f"SVG bars missing dims: {set(range(1, 13)) - svg_dims}"
            )
        )

    # Rival Matrix internal sync + refuse unlabeled "Weighted" label
    if re.search(r"Weighted\s+(?:Mean|Score|Composite)", text, re.IGNORECASE):
        findings.append(
            Finding("rival_weighted_label", rel, 0, "Unlabeled 'Weighted' rival score forbidden")
        )
    rival_rows = re.findall(
        r'data-rival-id="([^"]+)"[^>]*data-rival-scores="([^"]+)"[^>]*data-rival-mean="([0-9.]+)"',
        text,
    )
    if not rival_rows:
        findings.append(Finding("rival_matrix_sync", rel, 0, "Missing Rival Matrix data rows"))
    for rid, score_csv, printed_mean_s in rival_rows:
        vals = [float(x.strip()) for x in score_csv.split(",") if x.strip()]
        calc = sum(vals) / len(vals)
        if abs(calc - float(printed_mean_s)) > 0.02:
            findings.append(
                Finding(
                    "rival_matrix_sync",
                    rel,
                    0,
                    f"Rival {rid!r} printed mean {printed_mean_s} != unweighted mean {calc:.2f}",
                )
            )


def _check_catalogue_html(root: Path, catalogue_path: Path, findings: list[Finding]) -> None:
    rel = catalogue_path.relative_to(root).as_posix()
    if not catalogue_path.is_file():
        findings.append(Finding("catalogue_sync", rel, 0, "Missing Expansion Catalogue HTML"))
        return
    text = catalogue_path.read_text(encoding="utf-8")
    cards = dict(re.findall(r'data-idea-card="([^"]+)"[^>]*data-rung="(L[0-4])"', text))
    rows = dict(re.findall(r'data-idea-row="([^"]+)"[^>]*data-rung="(L[0-4])"', text))
    if not cards or len(cards) != len(rows) or set(cards.keys()) != set(rows.keys()):
        findings.append(
            Finding(
                "catalogue_sync",
                rel,
                0,
                f"Catalogue card count ({len(cards)}) != summary row count ({len(rows)})",
            )
        )
        return
    for idea_id, card_rung in cards.items():
        if rows[idea_id] != card_rung:
            findings.append(
                Finding(
                    "catalogue_rung_sync",
                    rel,
                    0,
                    f"Idea {idea_id!r} card rung {card_rung} != table row rung {rows[idea_id]}",
                )
            )


def _check_custody(root: Path, findings: list[Finding]) -> None:
    ledger = root / "protocol" / "look_ledger.tsv"
    if not ledger.is_file():
        findings.append(Finding("look_budget", "protocol/look_ledger.tsv", 0, "Missing ledger"))
    else:
        with ledger.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        chk = [r for r in rows if r.get("bank") == "checking_18"]
        if len(chk) > 8:
            findings.append(
                Finding("look_budget", "protocol/look_ledger.tsv", 0, f"Total looks {len(chk)} > 8")
            )
        by_rnd: dict[str, int] = {}
        for r in chk:
            rnd = r.get("round", "")
            by_rnd[rnd] = by_rnd.get(rnd, 0) + 1
        for rnd, cnt in by_rnd.items():
            if cnt > 2:
                findings.append(
                    Finding(
                        "look_budget",
                        "protocol/look_ledger.tsv",
                        0,
                        f"Round {rnd!r} checking looks {cnt} > 2",
                    )
                )
        for r in rows:
            if "sealed" in str(r.get("bank", "")).lower():
                findings.append(
                    Finding(
                        "sealed_custody", "protocol/look_ledger.tsv", 0, "Sealed bank in ledger"
                    )
                )

    manifest = root / "protocol" / "sealed_holdout_manifest.tsv"
    if not manifest.is_file():
        findings.append(
            Finding("sealed_custody", "protocol/sealed_holdout_manifest.tsv", 0, "Missing manifest")
        )
    else:
        with manifest.open("r", encoding="utf-8") as fh:
            mrows = list(csv.DictReader(fh, delimiter="\t"))
        if not mrows:
            findings.append(
                Finding(
                    "sealed_custody", "protocol/sealed_holdout_manifest.tsv", 0, "Empty manifest"
                )
            )
        for idx, r in enumerate(mrows, start=2):
            if r.get("status") != "SEALED":
                findings.append(
                    Finding(
                        "sealed_custody",
                        "protocol/sealed_holdout_manifest.tsv",
                        idx,
                        f"Expected status SEALED, got {r.get('status')!r}",
                    )
                )
            fp = root / r["relative_path"]
            if not fp.is_file() or _sha256_file(fp) != r["sha256"]:
                findings.append(
                    Finding(
                        "sealed_custody",
                        r["relative_path"],
                        0,
                        "Sealed holdout SHA-256 mismatch or missing file",
                    )
                )


def _check_raw_jsons_and_doc_sync(
    root: Path,
    results_dir: Path,
    status_path: Path,
    playbook_path: Path,
    findings: list[Finding],
) -> None:
    if not results_dir.is_dir():
        findings.append(
            Finding("json_missing", str(results_dir), 0, "Results directory does not exist")
        )
        return
    json_files = sorted(results_dir.glob("*.json"))
    if not json_files:
        findings.append(Finding("json_missing", str(results_dir), 0, "No JSON artifacts found"))
        return

    status_txt = status_path.read_text(encoding="utf-8") if status_path.is_file() else ""
    playbook_txt = playbook_path.read_text(encoding="utf-8") if playbook_path.is_file() else ""

    for jf in json_files:
        rel = jf.relative_to(root).as_posix() if jf.is_relative_to(root) else jf.name
        data = json.loads(jf.read_text(encoding="utf-8"))
        _check_finite_recursive(data, "$", rel, findings)

        if not str(data.get("git_commit", "")).strip() or data.get("git_commit") == "unknown":
            findings.append(Finding("json_provenance", rel, 0, "Missing or unknown git_commit"))

        if data.get("isolation_mode") == "strict_container":
            if data.get("actual_backend") not in {"bwrap", "docker"}:
                findings.append(
                    Finding(
                        "json_strict_backend",
                        rel,
                        0,
                        f"strict_container report has non-strict backend "
                        f"{data.get('actual_backend')!r}",
                    )
                )

        for arm in data.get("arms", []):
            arm_name = str(arm.get("arm_name", ""))
            verdicts = arm.get("verdicts", [])
            sum_in = sum(int(v.get("input_tokens", 0)) for v in verdicts)
            sum_out = sum(int(v.get("output_tokens", 0)) for v in verdicts)
            sum_turns = sum(int(v.get("turns_used", 0)) for v in verdicts)
            sum_wall = round(sum(float(v.get("wall_seconds", 0.0)) for v in verdicts), 4)
            if sum_in != int(arm.get("total_input_tokens", -1)):
                findings.append(
                    Finding(
                        "json_token_additivity",
                        rel,
                        0,
                        f"Arm {arm_name}: sum(input_tokens)={sum_in} "
                        f"!= {arm.get('total_input_tokens')}",
                    )
                )
            if sum_out != int(arm.get("total_output_tokens", -1)):
                findings.append(
                    Finding(
                        "json_token_additivity",
                        rel,
                        0,
                        f"Arm {arm_name}: sum(output_tokens)={sum_out} "
                        f"!= {arm.get('total_output_tokens')}",
                    )
                )
            if sum_turns != int(arm.get("total_turns", -1)):
                findings.append(
                    Finding(
                        "json_turn_additivity",
                        rel,
                        0,
                        f"Arm {arm_name}: sum(turns)={sum_turns} != {arm.get('total_turns')}",
                    )
                )
            if "sum_verdict_wall_seconds" in arm:
                if abs(sum_wall - float(arm["sum_verdict_wall_seconds"])) > 0.05:
                    findings.append(
                        Finding(
                            "json_wall_additivity",
                            rel,
                            0,
                            f"Arm {arm_name}: sum_verdict_wall mismatch "
                            f"({sum_wall} vs {arm['sum_verdict_wall_seconds']})",
                        )
                    )

            # Check verbatim sync with STATUS.md and Playbook for checking_18 headline arms
            cal = arm.get("calibration")
            if cal is not None and data.get("bank_name") == "checking_18":
                expected_kill_str = f"{cal['killed']}/{cal['total_faults']}"
                expected_fp_str = f"{cal['clean_false_positives']}/{cal['total_clean']}"
                row_pat = re.compile(
                    rf"{re.escape(arm_name)}[^\n]*{re.escape(expected_kill_str)}"
                    rf"[^\n]*{re.escape(expected_fp_str)}"
                )
                if status_txt and not row_pat.search(status_txt):
                    findings.append(
                        Finding(
                            "status_json_sync",
                            "STATUS.md",
                            0,
                            f"STATUS.md missing exact checking_18 row for {arm_name} "
                            f"({expected_kill_str}, FP {expected_fp_str})",
                        )
                    )
                if playbook_txt and not row_pat.search(playbook_txt):
                    findings.append(
                        Finding(
                            "playbook_json_sync",
                            playbook_path.relative_to(root).as_posix(),
                            0,
                            f"Playbook missing exact checking_18 row for {arm_name} "
                            f"({expected_kill_str}, FP {expected_fp_str})",
                        )
                    )


def verify_all(
    *,
    root: Path = REPO_ROOT,
    results_dir: Path | None = None,
    scorecard_path: Path | None = None,
    catalogue_path: Path | None = None,
    playbook_path: Path | None = None,
) -> list[Finding]:
    """Run all four deliverable verification families and return every mismatch."""
    res_dir = results_dir or (root / "results" / "round_1")
    sc_path = scorecard_path or (
        root / "docs" / "scorecard" / "blindtrial-adversarial-scorecard.html"
    )
    cat_path = catalogue_path or (
        root / "docs" / "scorecard" / "blindtrial-expansion-catalogue.html"
    )
    pb_path = playbook_path or (root / "docs" / "blindtrial-rounds-playbook.md")
    status_path = root / "STATUS.md"

    findings: list[Finding] = []
    prose_files = [
        root / "README.md",
        status_path,
        pb_path,
        sc_path,
        cat_path,
    ]
    _check_em_dashes(prose_files, root, findings)
    _check_html_balance([sc_path, cat_path], root, findings)
    _check_version_sync(root, sc_path, findings)
    _check_scorecard_html(root, sc_path, findings)
    _check_catalogue_html(root, cat_path, findings)
    _check_custody(root, findings)
    _check_raw_jsons_and_doc_sync(root, res_dir, status_path, pb_path, findings)
    return findings


def _build_clean_synthetic_workspace(root: Path) -> None:
    (root / "src" / "blindtrial").mkdir(parents=True)
    (root / "protocol").mkdir(parents=True)
    (root / "holdout_sealed" / "s1").mkdir(parents=True)
    (root / "docs" / "scorecard").mkdir(parents=True)
    (root / "results" / "round_1").mkdir(parents=True)

    (root / "pyproject.toml").write_text(
        '[project]\nname = "blindtrial"\nversion = "0.3.0"\n', encoding="utf-8"
    )
    (root / "src" / "blindtrial" / "__init__.py").write_text(
        '__version__ = "0.3.0"\n', encoding="utf-8"
    )
    (root / "README.md").write_text(
        "# blindtrial\nClean docs without em dashes.\n", encoding="utf-8"
    )
    (root / "STATUS.md").write_text(
        "# Status v0.3.0\n- `H03_probes`: 9/12 killed, 0/6 clean FP.\n", encoding="utf-8"
    )
    (root / "docs" / "blindtrial-rounds-playbook.md").write_text(
        "# Playbook\n| H03_probes | 9/12 | 0/6 |\n", encoding="utf-8"
    )

    sealed_file = root / "holdout_sealed" / "s1" / "run.py"
    sealed_file.write_text("print('sealed')\n", encoding="utf-8")
    (root / "protocol" / "sealed_holdout_manifest.tsv").write_text(
        f"relative_path\tsha256\tstatus\nholdout_sealed/s1/run.py\t{_sha256_file(sealed_file)}\tSEALED\n",
        encoding="utf-8",
    )
    (root / "protocol" / "look_ledger.tsv").write_text(
        "look_id\tdate\tround\tbank\ttag\tgit_commit\tartifact_path\tpre_registered_prediction\tobserved_summary\n"
        "C01\t2026-12-14\tround_1\tchecking_18\tblind\tabc1234\tresults/round_1/c.json\tpred\tobs\n",
        encoding="utf-8",
    )

    scores = [8.0, 8.0, 7.5, 8.0, 8.0, 8.0, 8.0, 8.0, 7.5, 8.5, 9.0, 8.5]
    mean_12 = sum(scores) / 12.0
    cards_html = "\n".join(
        f'<div data-dim="{i}" data-score="{sc:.1f}" '
        f'data-band="{"bic" if sc >= 9.0 else "front"}" data-round="Round 1">Dim {i}</div>'
        for i, sc in enumerate(scores, start=1)
    )
    svg_html = "\n".join(
        f'<rect data-svg-dim="{i}" width="{sc * 30.0:.1f}" height="12"/>'
        for i, sc in enumerate(scores, start=1)
    )
    scorecard_html = (
        "<!DOCTYPE html><html><head><title>Scorecard v0.3.0</title></head>"
        f'<body data-active-round="Round 1" data-kpi-composite="{mean_12:.2f}" '
        'data-kpi-crit="0" data-kpi-dev="0" data-kpi-front="12">'
        f'<svg data-svg-scale="30.0">{svg_html}</svg>'
        f"{cards_html}"
        '<table><tr data-rival-id="blindtrial_stack" data-rival-scores="8.0,8.0,8.0" '
        'data-rival-mean="8.00"><td>Stack</td></tr></table>'
        "</body></html>\n"
    )
    (root / "docs" / "scorecard" / "blindtrial-adversarial-scorecard.html").write_text(
        scorecard_html, encoding="utf-8"
    )
    cat_html = (
        "<!DOCTYPE html><html><body>"
        '<div data-idea-card="I1" data-rung="L3">Idea 1</div>'
        '<div data-idea-card="I2" data-rung="L2">Idea 2</div>'
        '<table><tr data-idea-row="I1" data-rung="L3"><td>1</td></tr>'
        '<tr data-idea-row="I2" data-rung="L2"><td>2</td></tr></table>'
        "</body></html>\n"
    )
    (root / "docs" / "scorecard" / "blindtrial-expansion-catalogue.html").write_text(
        cat_html, encoding="utf-8"
    )

    report = {
        "git_commit": "abc1234",
        "bank_name": "checking_18",
        "isolation_mode": "strict_container",
        "actual_backend": "bwrap",
        "arms": [
            {
                "arm_name": "H03_probes",
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_turns": 2,
                "total_wall_seconds": 1.2,
                "sum_verdict_wall_seconds": 1.2,
                "calibration": {
                    "killed": 9,
                    "total_faults": 12,
                    "clean_false_positives": 0,
                    "total_clean": 6,
                },
                "verdicts": [
                    {"input_tokens": 0, "output_tokens": 0, "turns_used": 1, "wall_seconds": 0.5},
                    {"input_tokens": 0, "output_tokens": 0, "turns_used": 1, "wall_seconds": 0.7},
                ],
            }
        ],
    }
    (root / "results" / "round_1" / "checking18.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


def run_self_test() -> int:
    """Prove clean fixture passes with 0 findings and 22/22 planted mutations fail loudly."""
    with tempfile.TemporaryDirectory(prefix="bt_vtest_clean_") as td:
        root = Path(td)
        _build_clean_synthetic_workspace(root)
        clean_findings = verify_all(root=root)
        if clean_findings:
            for f in clean_findings:
                print(f.format())
            print("SELF_TEST_FAIL: clean synthetic workspace produced unexpected findings")
            return 1

    mutations: list[tuple[str, str, Any]] = [
        (
            "m01_em_dash_readme",
            "em_dash",
            lambda r: (r / "README.md").write_text("Bad \u2014 dash\n", encoding="utf-8"),
        ),
        (
            "m02_em_dash_scorecard",
            "em_dash",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace("Dim 1", "Dim 1 &mdash; bad"),
                encoding="utf-8",
            ),
        ),
        (
            "m03_unclosed_html_tag",
            "html_tag_balance",
            lambda r: (r / "docs/scorecard/blindtrial-expansion-catalogue.html").write_text(
                (r / "docs/scorecard/blindtrial-expansion-catalogue.html")
                .read_text(encoding="utf-8")
                .replace("</table>", ""),
                encoding="utf-8",
            ),
        ),
        (
            "m04_stale_pyproject_version",
            "version_sync",
            lambda r: (r / "pyproject.toml").write_text(
                '[project]\nname = "blindtrial"\nversion = "0.1.0"\n', encoding="utf-8"
            ),
        ),
        (
            "m05_stale_status_version",
            "version_sync",
            lambda r: (r / "STATUS.md").write_text(
                "# Status v0.1.0\n- `H03_probes`: 9/12 killed, 0/6 clean FP.\n", encoding="utf-8"
            ),
        ),
        (
            "m06_missing_dim12_card",
            "card_completeness",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace(
                    '<div data-dim="12" data-score="8.5" '
                    'data-band="front" data-round="Round 1">Dim 12</div>',
                    "",
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m07_wrong_band_class",
            "band_class_mismatch",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace(
                    'data-dim="1" data-score="8.0" data-band="front"',
                    'data-dim="1" data-score="6.5" data-band="front"',
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m08_stale_card_round",
            "active_round_header",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace(
                    'data-dim="3" data-score="7.5" data-band="front" data-round="Round 1"',
                    'data-dim="3" data-score="7.5" data-band="front" data-round="Round 0"',
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m09_kpi_band_count_drift",
            "band_count_sync",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace('data-kpi-front="12"', 'data-kpi-front="10"'),
                encoding="utf-8",
            ),
        ),
        (
            "m10_composite_math_drift",
            "composite_math",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace('data-kpi-composite="8.08"', 'data-kpi-composite="9.50"'),
                encoding="utf-8",
            ),
        ),
        (
            "m11_svg_bar_width_drift",
            "svg_geometry",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace('data-svg-dim="1" width="240.0"', 'data-svg-dim="1" width="290.0"'),
                encoding="utf-8",
            ),
        ),
        (
            "m12_rival_mean_drift",
            "rival_matrix_sync",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace('data-rival-mean="8.00"', 'data-rival-mean="9.10"'),
                encoding="utf-8",
            ),
        ),
        (
            "m13_rival_weighted_label",
            "rival_weighted_label",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace("<td>Stack</td>", "<td>Weighted Composite</td>"),
                encoding="utf-8",
            ),
        ),
        (
            "m14_catalogue_row_missing",
            "catalogue_sync",
            lambda r: (r / "docs/scorecard/blindtrial-expansion-catalogue.html").write_text(
                (r / "docs/scorecard/blindtrial-expansion-catalogue.html")
                .read_text(encoding="utf-8")
                .replace('<tr data-idea-row="I2" data-rung="L2"><td>2</td></tr>', ""),
                encoding="utf-8",
            ),
        ),
        (
            "m15_catalogue_rung_mismatch",
            "catalogue_rung_sync",
            lambda r: (r / "docs/scorecard/blindtrial-expansion-catalogue.html").write_text(
                (r / "docs/scorecard/blindtrial-expansion-catalogue.html")
                .read_text(encoding="utf-8")
                .replace('data-idea-row="I2" data-rung="L2"', 'data-idea-row="I2" data-rung="L4"'),
                encoding="utf-8",
            ),
        ),
        (
            "m16_look_budget_overflow",
            "look_budget",
            lambda r: (r / "protocol/look_ledger.tsv").write_text(
                (r / "protocol/look_ledger.tsv").read_text(encoding="utf-8")
                + "C02\t2026-12-14\tround_1\tchecking_18\tblind\ta\tb\tp\to\n"
                + "C03\t2026-12-14\tround_1\tchecking_18\tblind\ta\tb\tp\to\n",
                encoding="utf-8",
            ),
        ),
        (
            "m17_sealed_holdout_tamper",
            "sealed_custody",
            lambda r: (r / "holdout_sealed/s1/run.py").write_text(
                "print('tampered')\n", encoding="utf-8"
            ),
        ),
        (
            "m18_json_missing_git_commit",
            "json_provenance",
            lambda r: (r / "results/round_1/checking18.json").write_text(
                (r / "results/round_1/checking18.json")
                .read_text(encoding="utf-8")
                .replace('"git_commit": "abc1234"', '"git_commit": "unknown"'),
                encoding="utf-8",
            ),
        ),
        (
            "m19_json_non_strict_backend_spoof",
            "json_strict_backend",
            lambda r: (r / "results/round_1/checking18.json").write_text(
                (r / "results/round_1/checking18.json")
                .read_text(encoding="utf-8")
                .replace('"actual_backend": "bwrap"', '"actual_backend": "subprocess_clean"'),
                encoding="utf-8",
            ),
        ),
        (
            "m20_json_token_sum_mismatch",
            "json_token_additivity",
            lambda r: (r / "results/round_1/checking18.json").write_text(
                (r / "results/round_1/checking18.json")
                .read_text(encoding="utf-8")
                .replace('"total_input_tokens": 0', '"total_input_tokens": 999'),
                encoding="utf-8",
            ),
        ),
        (
            "m21_status_kill_count_drift",
            "status_json_sync",
            lambda r: (r / "STATUS.md").write_text(
                "# Status v0.3.0\n- `H03_probes`: 12/12 killed, 0/6 clean FP.\n", encoding="utf-8"
            ),
        ),
        (
            "m22_playbook_kill_count_drift",
            "playbook_json_sync",
            lambda r: (r / "docs/blindtrial-rounds-playbook.md").write_text(
                "# Playbook\n| H03_probes | 12/12 | 0/6 |\n", encoding="utf-8"
            ),
        ),
    ]

    refused = 0
    for name, expected_id, mutate_fn in mutations:
        with tempfile.TemporaryDirectory(prefix=f"bt_vtest_{name}_") as td:
            root = Path(td)
            _build_clean_synthetic_workspace(root)
            mutate_fn(root)
            got = verify_all(root=root)
            ids = {f.check_id for f in got}
            if expected_id not in ids:
                print(f"SELF_TEST_FAIL [{name}]: expected {expected_id!r}, got {sorted(ids)}")
                return 1
            refused += 1

    print(f"SELF_TEST_OK refused={refused}/{len(mutations)} escapes=0")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BlindTrial deliverable verifier gate.")
    parser.add_argument("--self-test", action="store_true", help="Run 22-mutation self-test suite.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results" / "round_1",
        help="Path to harvested raw JSON directory.",
    )
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    findings = verify_all(root=REPO_ROOT, results_dir=args.results_dir)
    if findings:
        for f in findings:
            print(f.format())
        print(f"VERIFY_FAIL findings={len(findings)}")
        return 1
    print("VERIFY_OK findings=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
