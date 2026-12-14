#!/usr/bin/env python3
"""Permanent CI deliverable verifier for BlindTrial Round scorecards, playbook, and raw JSONs.

Enforces mechanical anti-regression invariants across four mandatory check families:
  1. Prose, markup, and version hygiene (zero em dashes across all docs/protocol, HTML/SVG
     tag balance, non-empty required deliverables, exact version sync).
  2. Scorecard HTML and Rival Matrix internal consistency (order-independent HTML parsing,
     12 cards in [0, 10], exact bands, composite, crit/dev/front/bic KPIs, explicit SVG scale
     & geometry, 6 rivals x 7 matrix dims unweighted mean without 'Weighted' labels).
  3. Expansion Catalogue, Living Playbook, and RMI custody sync (catalogue 1-to-1 rungs,
     strict look budget, blind/sighted tags, ledger-to-JSON bijection & commit match,
     sealed holdout SHA-256 unchanged).
  4. Verbatim raw JSON cross-checks (finiteness, strict container backend, git_dirty=false,
     error_count=0, package_version sync, token/turn/wall/startup/llm/container additivity,
     verdict-to-calibration reconciliation, and digit-bounded ratio sync into STATUS.md,
     Playbook, and Scorecard HTML).

Exits 0 ONLY when every check passes with 0 findings; exits 1 with exact mismatches otherwise.
Includes `--self-test` proving the clean fixture passes and 40/40 planted fabrications fail.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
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
EXPECTED_RIVALS: frozenset[str] = frozenset(
    {
        "blindtrial_stack",
        "h08_blackbox",
        "h10_whitebox",
        "h03_probes",
        "static_llm_judge",
        "unit_tests_only",
    }
)
EXPECTED_RIVAL_DIM_COUNT = 7
ALLOWED_BANKS: frozenset[str] = frozenset({"building_6", "checking_18", "real_papers_8"})
ALLOWED_TAGS: frozenset[str] = frozenset({"blind", "sighted"})
SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", "__pycache__", "holdout_sealed"}
)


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


class _AttrCollector(HTMLParser):
    """Order-independent HTML/SVG tag and attribute collector."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.elements: list[tuple[str, dict[str, str], int]] = []

    def _record(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        line, _ = self.getpos()
        attr_map = {k.lower(): ("" if v is None else v) for k, v in attrs}
        self.elements.append((tag.lower(), attr_map, line))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._record(tag, attrs)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._record(tag, attrs)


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


def _iter_repo_files(root: Path, suffixes: frozenset[str]) -> list[Path]:
    found: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        if p.suffix.lower() in suffixes:
            found.append(p)
    return found


def _check_required_non_empty(paths: list[Path], root: Path, findings: list[Finding]) -> None:
    for p in paths:
        rel = p.relative_to(root).as_posix()
        if not p.is_file() or not p.read_text(encoding="utf-8").strip():
            findings.append(
                Finding("missing_deliverable", rel, 0, f"Required deliverable missing/empty: {rel}")
            )


def _check_em_dashes(root: Path, findings: list[Finding]) -> None:
    paths = _iter_repo_files(root, frozenset({".md", ".html", ".yaml", ".yml", ".tsv"}))
    for p in paths:
        rel = p.relative_to(root).as_posix()
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if EM_DASH_RE.search(line):
                findings.append(Finding("em_dash", rel, lineno, "Forbidden em dash found"))


def _check_html_balance(root: Path, required_htmls: list[Path], findings: list[Finding]) -> None:
    html_files = set(_iter_repo_files(root, frozenset({".html"})))
    html_files.update(p for p in required_htmls if p.is_file())
    for p in sorted(html_files):
        rel = p.relative_to(root).as_posix()
        parser = _TagBalanceParser(rel)
        parser.feed(p.read_text(encoding="utf-8"))
        parser.close()
        findings.extend(parser.finalize())


def _check_version_sync(
    root: Path,
    scorecard_path: Path,
    playbook_path: Path,
    report_path: Path | None,
    findings: list[Finding],
) -> str:
    pyproj = root / "pyproject.toml"
    init_py = root / "src" / "blindtrial" / "__init__.py"
    status_md = root / "STATUS.md"
    cfg_yaml = root / "protocol" / "rounds-config.yaml"

    if not pyproj.is_file() or not init_py.is_file():
        findings.append(
            Finding("version_sync", "pyproject.toml", 0, "Missing pyproject.toml or __init__.py")
        )
        return ""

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
    tag = f"v{v_proj}" if v_proj else ""
    if cfg_yaml.is_file() and tag:
        m_cfg = re.search(
            r'^\s*version_tag_prefix:\s*"([^"]+)"', cfg_yaml.read_text(encoding="utf-8"), re.M
        )
        if not m_cfg or m_cfg.group(1) != tag:
            findings.append(
                Finding(
                    "version_sync",
                    "protocol/rounds-config.yaml",
                    0,
                    f"rounds-config.yaml version_tag_prefix != {tag!r}",
                )
            )
    if status_md.is_file() and tag:
        st_lines = status_md.read_text(encoding="utf-8").splitlines()
        head_block = "\n".join(st_lines[:10])
        if tag not in head_block:
            findings.append(
                Finding("version_sync", "STATUS.md", 0, f"STATUS.md header missing version {tag}")
            )
    if scorecard_path.is_file() and tag and tag not in scorecard_path.read_text(encoding="utf-8"):
        findings.append(
            Finding(
                "version_sync",
                scorecard_path.relative_to(root).as_posix(),
                0,
                f"Scorecard HTML missing active version {tag}",
            )
        )
    if playbook_path.is_file() and tag and tag not in playbook_path.read_text(encoding="utf-8"):
        findings.append(
            Finding(
                "version_sync",
                playbook_path.relative_to(root).as_posix(),
                0,
                f"Playbook missing active version {tag}",
            )
        )
    if (
        report_path is not None
        and report_path.is_file()
        and tag
        and tag not in report_path.read_text(encoding="utf-8")
    ):
        findings.append(
            Finding(
                "version_sync",
                report_path.relative_to(root).as_posix(),
                0,
                f"Round report HTML missing active version {tag}",
            )
        )
    return v_proj


def _check_scorecard_html(root: Path, scorecard_path: Path, findings: list[Finding]) -> None:
    rel = scorecard_path.relative_to(root).as_posix()
    if not scorecard_path.is_file():
        findings.append(Finding("card_completeness", rel, 0, "Missing Scorecard HTML deliverable"))
        return
    text = scorecard_path.read_text(encoding="utf-8")
    collector = _AttrCollector()
    collector.feed(text)
    collector.close()

    active_round = ""
    kpi_attrs: dict[str, str] = {}
    svg_scale: float | None = None
    svg_bars: dict[int, tuple[float, float, int]] = {}
    scores_by_dim: dict[int, float] = {}
    band_counts = {"crit": 0, "dev": 0, "front": 0, "bic": 0}
    rival_rows: list[tuple[str, str, str, int]] = []

    for tag, attrs, line in collector.elements:
        if "data-active-round" in attrs and not active_round:
            active_round = attrs["data-active-round"].strip()
        for key in (
            "data-kpi-composite",
            "data-kpi-crit",
            "data-kpi-dev",
            "data-kpi-front",
            "data-kpi-bic",
        ):
            if key in attrs:
                kpi_attrs[key] = attrs[key].strip()
        if "data-svg-scale" in attrs:
            try:
                svg_scale = float(attrs["data-svg-scale"])
            except ValueError:
                svg_scale = math.nan
        if "data-svg-dim" in attrs:
            try:
                dim_id = int(attrs["data-svg-dim"])
                w = float(attrs.get("width", "nan"))
                h = float(attrs.get("height", "nan"))
                svg_bars[dim_id] = (w, h, line)
            except ValueError:
                findings.append(
                    Finding("svg_geometry", rel, line, f"Invalid SVG bar attrs on <{tag}>")
                )
        if "data-dim" in attrs and "data-score" in attrs:
            try:
                dim_id = int(attrs["data-dim"])
                sc = float(attrs["data-score"])
            except ValueError:
                findings.append(
                    Finding("card_completeness", rel, line, "Non-numeric data-dim/data-score")
                )
                continue
            band = attrs.get("data-band", "")
            card_round = attrs.get("data-round", "")
            if not math.isfinite(sc) or sc < 0.0 or sc > 10.0:
                findings.append(
                    Finding("score_bounds", rel, line, f"Dim {dim_id} score {sc} out of [0, 10]")
                )
                continue
            if dim_id in scores_by_dim:
                findings.append(
                    Finding("card_completeness", rel, line, f"Duplicate card for Dim {dim_id}")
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
                        line,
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
                        line,
                        f"Dim {dim_id} card round {card_round!r} != masthead {active_round!r}",
                    )
                )
        if "data-rival-id" in attrs:
            rival_rows.append(
                (
                    attrs.get("data-rival-id", "").strip(),
                    attrs.get("data-rival-scores", "").strip(),
                    attrs.get("data-rival-mean", "").strip(),
                    line,
                )
            )

    if not active_round:
        findings.append(Finding("active_round_header", rel, 0, "Missing data-active-round attr"))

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
    comp_s = kpi_attrs.get("data-kpi-composite")
    if comp_s is None or abs(float(comp_s) - mean_12) > 0.015:
        findings.append(
            Finding(
                "composite_math",
                rel,
                0,
                f"KPI composite {comp_s or 'missing'} disagrees with 12-dim mean {mean_12:.2f}",
            )
        )
    for kpi_key, expected_n in (
        ("data-kpi-crit", band_counts["crit"]),
        ("data-kpi-dev", band_counts["dev"]),
        ("data-kpi-front", band_counts["front"]),
        ("data-kpi-bic", band_counts["bic"]),
    ):
        val_s = kpi_attrs.get(kpi_key)
        if val_s is None or not val_s.isdigit() or int(val_s) != expected_n:
            findings.append(
                Finding(
                    "band_count_sync",
                    rel,
                    0,
                    f"{kpi_key} mismatch: html={val_s or 'missing'} vs {expected_n}",
                )
            )

    # Inline SVG bar geometry check (explicit data-svg-scale required)
    if svg_scale is None or not math.isfinite(svg_scale) or svg_scale <= 0.0:
        findings.append(
            Finding("svg_geometry", rel, 0, f"Missing or invalid data-svg-scale: {svg_scale!r}")
        )
    else:
        for dim_id in range(1, 13):
            if dim_id not in svg_bars:
                findings.append(Finding("svg_geometry", rel, 0, f"SVG bar missing Dim {dim_id}"))
                continue
            width, height, line = svg_bars[dim_id]
            expected_w = scores_by_dim[dim_id] * svg_scale
            if not math.isfinite(width) or abs(width - expected_w) > 1.0:
                findings.append(
                    Finding(
                        "svg_geometry",
                        rel,
                        line,
                        f"SVG bar Dim {dim_id} width={width:.1f} != expected {expected_w:.1f}",
                    )
                )
            if not math.isfinite(height) or height <= 0.0:
                findings.append(
                    Finding(
                        "svg_geometry",
                        rel,
                        line,
                        f"SVG bar Dim {dim_id} invalid height={height!r}",
                    )
                )

    # Rival Matrix internal sync + exact 6 rivals x 7 dims + refuse unlabeled "Weighted" label
    if re.search(r"\bWeighted\s+(?:Mean|Score|Composite)", text, re.IGNORECASE):
        findings.append(
            Finding("rival_weighted_label", rel, 0, "Unlabeled 'Weighted' rival score forbidden")
        )
    seen_rivals: set[str] = set()
    for rid, score_csv, printed_mean_s, line in rival_rows:
        seen_rivals.add(rid)
        try:
            vals = [float(x.strip()) for x in score_csv.split(",") if x.strip()]
            printed_mean = float(printed_mean_s)
        except ValueError:
            findings.append(
                Finding("rival_matrix_sync", rel, line, f"Rival {rid!r} non-numeric score/mean")
            )
            continue
        if len(vals) != EXPECTED_RIVAL_DIM_COUNT or any(
            not math.isfinite(v) or v < 0.0 or v > 10.0 for v in vals
        ):
            findings.append(
                Finding(
                    "rival_matrix_sync",
                    rel,
                    line,
                    f"Rival {rid!r} expected {EXPECTED_RIVAL_DIM_COUNT} scores in [0,10], "
                    f"got {vals}",
                )
            )
            continue
        calc = sum(vals) / len(vals)
        if abs(calc - printed_mean) > 0.015:
            findings.append(
                Finding(
                    "rival_matrix_sync",
                    rel,
                    line,
                    f"Rival {rid!r} printed mean {printed_mean_s} != unweighted mean {calc:.2f}",
                )
            )
    if seen_rivals != EXPECTED_RIVALS:
        findings.append(
            Finding(
                "rival_matrix_sync",
                rel,
                0,
                f"Expected exact 6 rivals {sorted(EXPECTED_RIVALS)}, got {sorted(seen_rivals)}",
            )
        )


def _check_catalogue_html(root: Path, catalogue_path: Path, findings: list[Finding]) -> None:
    rel = catalogue_path.relative_to(root).as_posix()
    if not catalogue_path.is_file():
        findings.append(Finding("catalogue_sync", rel, 0, "Missing Expansion Catalogue HTML"))
        return
    collector = _AttrCollector()
    collector.feed(catalogue_path.read_text(encoding="utf-8"))
    collector.close()

    cards: dict[str, str] = {}
    rows: dict[str, str] = {}
    for _, attrs, line in collector.elements:
        if "data-idea-card" in attrs:
            iid = attrs["data-idea-card"].strip()
            rung = attrs.get("data-rung", "").strip()
            if rung not in {"L0", "L1", "L2", "L3", "L4"}:
                findings.append(
                    Finding("catalogue_rung_sync", rel, line, f"Invalid card rung {rung!r}")
                )
            cards[iid] = rung
        if "data-idea-row" in attrs:
            iid = attrs["data-idea-row"].strip()
            rung = attrs.get("data-rung", "").strip()
            if rung not in {"L0", "L1", "L2", "L3", "L4"}:
                findings.append(
                    Finding("catalogue_rung_sync", rel, line, f"Invalid row rung {rung!r}")
                )
            rows[iid] = rung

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


def _check_custody(
    root: Path,
    results_dir: Path,
    findings: list[Finding],
    *,
    freeze_dir: Path | None = None,
) -> dict[str, dict[str, str]]:
    manifest = root / "protocol" / "sealed_holdout_manifest.tsv"
    manifest_status_mode = "SEALED"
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
        statuses = {str(r.get("status", "")).strip() for r in mrows}
        if statuses == {"SCORED_ONCE"}:
            manifest_status_mode = "SCORED_ONCE"
        elif statuses == {"SEALED"}:
            manifest_status_mode = "SEALED"
        else:
            manifest_status_mode = "INVALID"
            findings.append(
                Finding(
                    "sealed_custody",
                    "protocol/sealed_holdout_manifest.tsv",
                    0,
                    f"Manifest must be uniformly SEALED or SCORED_ONCE, got {sorted(statuses)}",
                )
            )
        for idx, r in enumerate(mrows, start=2):
            st = str(r.get("status", "")).strip()
            if st not in {"SEALED", "SCORED_ONCE"}:
                findings.append(
                    Finding(
                        "sealed_custody",
                        "protocol/sealed_holdout_manifest.tsv",
                        idx,
                        f"Invalid manifest status {st!r}",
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

    ledger = root / "protocol" / "look_ledger.tsv"
    ledger_by_artifact: dict[str, dict[str, str]] = {}
    if not ledger.is_file():
        findings.append(Finding("look_budget", "protocol/look_ledger.tsv", 0, "Missing ledger"))
    else:
        with ledger.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        chk: list[dict[str, str]] = []
        sealed_rows: list[tuple[int, dict[str, str]]] = []
        for idx, r in enumerate(rows, start=2):
            bank = str(r.get("bank", "")).strip().lower()
            tag = str(r.get("tag", "")).strip().lower()
            art = str(r.get("artifact_path", "")).strip()
            if "sealed" in bank:
                if manifest_status_mode == "SCORED_ONCE" and bank == "sealed_12":
                    sealed_rows.append((idx, r))
                else:
                    findings.append(
                        Finding(
                            "sealed_custody",
                            "protocol/look_ledger.tsv",
                            idx,
                            "Sealed bank in ledger while manifest is not uniformly SCORED_ONCE",
                        )
                    )
            elif bank not in ALLOWED_BANKS:
                findings.append(
                    Finding(
                        "look_budget",
                        "protocol/look_ledger.tsv",
                        idx,
                        f"Unknown bank {bank!r}",
                    )
                )
            if tag not in ALLOWED_TAGS:
                findings.append(
                    Finding("look_budget", "protocol/look_ledger.tsv", idx, f"Invalid tag {tag!r}")
                )
            if bank == "real_papers_8" and tag != "blind":
                findings.append(
                    Finding(
                        "look_budget",
                        "protocol/look_ledger.tsv",
                        idx,
                        f"real_papers_8 must be tagged blind, got {tag!r}",
                    )
                )
            if bank == "checking_18":
                chk.append(r)
            if art:
                ledger_by_artifact[art] = r
                if not (root / art).is_file():
                    findings.append(
                        Finding(
                            "look_budget",
                            "protocol/look_ledger.tsv",
                            idx,
                            f"Ledger artifact_path missing on disk: {art}",
                        )
                    )
        if manifest_status_mode == "SCORED_ONCE":
            if not sealed_rows:
                findings.append(
                    Finding(
                        "freeze_custody",
                        "protocol/look_ledger.tsv",
                        0,
                        "SCORED_ONCE manifest requires at least one sealed_12 Freeze ledger row",
                    )
                )
            freeze_commits: set[str] = set()
            for idx, sr in sealed_rows:
                if str(sr.get("tag", "")).strip().lower() != "blind":
                    findings.append(
                        Finding(
                            "freeze_custody",
                            "protocol/look_ledger.tsv",
                            idx,
                            "Single-shot sealed_12 Freeze row must be tagged blind",
                        )
                    )
                cm = str(sr.get("git_commit", "")).strip()
                if cm:
                    freeze_commits.add(cm)
            if len(freeze_commits) > 1:
                findings.append(
                    Finding(
                        "freeze_custody",
                        "protocol/look_ledger.tsv",
                        0,
                        f"Single-shot Freeze forbids >1 git_commit on sealed_12: "
                        f"{sorted(freeze_commits)}",
                    )
                )
            if freeze_dir is not None and freeze_dir.is_dir():
                seen_vendor_models: set[tuple[str, str]] = set()
                for jf in sorted(freeze_dir.glob("*.json")):
                    d = json.loads(jf.read_text(encoding="utf-8"))
                    if d.get("bank_name") != "sealed_12":
                        continue
                    vm = (str(d.get("provider", "")), str(d.get("model_name", "")))
                    jf_rel = jf.relative_to(root).as_posix() if jf.is_relative_to(root) else jf.name
                    if vm in seen_vendor_models:
                        findings.append(
                            Finding(
                                "freeze_custody",
                                jf_rel,
                                0,
                                f"Duplicate single-shot Freeze look for vendor/model {vm}",
                            )
                        )
                    seen_vendor_models.add(vm)
                    jcm = str(d.get("git_commit", "")).strip()
                    if freeze_commits and jcm and jcm not in freeze_commits:
                        findings.append(
                            Finding(
                                "freeze_custody",
                                jf_rel,
                                0,
                                f"Freeze JSON commit {jcm!r} not in {sorted(freeze_commits)}",
                            )
                        )
        if len(chk) > 8:
            findings.append(
                Finding("look_budget", "protocol/look_ledger.tsv", 0, f"Total looks {len(chk)} > 8")
            )
        by_rnd: dict[str, int] = {}
        for r in chk:
            rnd = str(r.get("round", "")).strip()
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

    if results_dir.is_dir():
        for jf in sorted(results_dir.glob("*.json")):
            if jf.is_relative_to(root):
                rel_art = jf.relative_to(root).as_posix()
                if rel_art not in ledger_by_artifact:
                    findings.append(
                        Finding(
                            "look_budget",
                            rel_art,
                            0,
                            f"JSON artifact {rel_art} is missing from protocol/look_ledger.tsv",
                        )
                    )
    return ledger_by_artifact


def _ratio_row_pattern(arm_name: str, kill_str: str, fp_str: str) -> re.Pattern[str]:
    return re.compile(
        rf"{re.escape(arm_name)}[^\n]*(?<!\d){re.escape(kill_str)}(?!\d)"
        rf"[^\n]*(?<!\d){re.escape(fp_str)}(?!\d)"
    )


def _check_raw_jsons_and_doc_sync(
    root: Path,
    results_dir: Path,
    status_path: Path,
    playbook_path: Path,
    scorecard_path: Path,
    report_path: Path | None,
    expected_version: str,
    ledger_by_artifact: dict[str, dict[str, str]],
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
    scorecard_txt = scorecard_path.read_text(encoding="utf-8") if scorecard_path.is_file() else ""
    report_txt = (
        report_path.read_text(encoding="utf-8")
        if (report_path is not None and report_path.is_file())
        else ""
    )
    seen_banks: set[str] = set()

    for jf in json_files:
        rel = jf.relative_to(root).as_posix() if jf.is_relative_to(root) else jf.name
        data = json.loads(jf.read_text(encoding="utf-8"))
        _check_finite_recursive(data, "$", rel, findings)

        bank_name = str(data.get("bank_name", "")).strip()
        seen_banks.add(bank_name)
        git_commit = str(data.get("git_commit", "")).strip()
        if not git_commit or git_commit == "unknown":
            findings.append(Finding("json_provenance", rel, 0, "Missing or unknown git_commit"))
        if data.get("git_dirty") is not False:
            findings.append(
                Finding(
                    "json_provenance",
                    rel,
                    0,
                    f"Expected git_dirty=false, got {data.get('git_dirty')!r}",
                )
            )
        if expected_version and data.get("package_version") != expected_version:
            findings.append(
                Finding(
                    "json_provenance",
                    rel,
                    0,
                    f"package_version {data.get('package_version')!r} != {expected_version!r}",
                )
            )
        if rel in ledger_by_artifact:
            led_commit = str(ledger_by_artifact[rel].get("git_commit", "")).strip()
            if led_commit and git_commit and led_commit != git_commit:
                findings.append(
                    Finding(
                        "json_provenance",
                        rel,
                        0,
                        f"Ledger git_commit {led_commit!r} != JSON git_commit {git_commit!r}",
                    )
                )

        if data.get("isolation_mode") != "strict_container" or data.get("actual_backend") not in {
            "bwrap",
            "docker",
        }:
            findings.append(
                Finding(
                    "json_strict_backend",
                    rel,
                    0,
                    f"Scored report requires strict_container + bwrap/docker, got "
                    f"{data.get('isolation_mode')!r}/{data.get('actual_backend')!r}",
                )
            )

        arms = data.get("arms", [])
        if not arms:
            findings.append(Finding("json_missing", rel, 0, "JSON report contains 0 arms"))
        if data.get("opaque_target") is True and "opaque_broker_receipts_verified" in data:
            calc_rec = sum(
                1
                for arm_i in arms
                if str(arm_i.get("arm_name", "")) != "baseline_llm_judge"
                for v_i in arm_i.get("verdicts", [])
                if v_i.get("status") == "convict" and int(v_i.get("target_invocations") or 0) >= 1
            )
            if calc_rec != int(data["opaque_broker_receipts_verified"]):
                findings.append(
                    Finding(
                        "json_opaque_receipts",
                        rel,
                        0,
                        f"opaque_broker_receipts_verified={data['opaque_broker_receipts_verified']}"
                        f" != computed {calc_rec}",
                    )
                )
        for arm in arms:
            arm_name = str(arm.get("arm_name", ""))
            verdicts = arm.get("verdicts", [])
            if int(arm.get("error_count", -1)) != 0:
                findings.append(
                    Finding(
                        "json_arm_errors",
                        rel,
                        0,
                        f"Arm {arm_name}: expected error_count==0, got {arm.get('error_count')!r}",
                    )
                )

            sum_in = sum(int(v.get("input_tokens", 0)) for v in verdicts)
            sum_out = sum(int(v.get("output_tokens", 0)) for v in verdicts)
            sum_turns = sum(int(v.get("turns_used", 0)) for v in verdicts)
            sum_wall = round(sum(float(v.get("wall_seconds", 0.0)) for v in verdicts), 4)
            sum_start = round(sum(float(v.get("startup_seconds", 0.0)) for v in verdicts), 4)
            sum_llm = round(sum(float(v.get("llm_seconds", 0.0)) for v in verdicts), 4)
            sum_ctr = round(sum(float(v.get("container_seconds", 0.0)) for v in verdicts), 4)
            sum_disc = round(
                sum(float(v.get("discriminability_seconds", 0.0)) for v in verdicts), 4
            )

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
            for field_name, computed in (
                ("sum_verdict_wall_seconds", sum_wall),
                ("total_startup_seconds", sum_start),
                ("total_llm_seconds", sum_llm),
                ("total_container_seconds", sum_ctr),
            ):
                if field_name not in arm or abs(computed - float(arm[field_name])) > 0.05:
                    findings.append(
                        Finding(
                            "json_wall_additivity",
                            rel,
                            0,
                            f"Arm {arm_name}: {field_name} mismatch "
                            f"({computed} vs {arm.get(field_name)!r})",
                        )
                    )
            if "total_discriminability_seconds" in arm:
                if abs(sum_disc - float(arm["total_discriminability_seconds"])) > 0.05:
                    findings.append(
                        Finding(
                            "json_discriminability_additivity",
                            rel,
                            0,
                            f"Arm {arm_name}: total_discriminability_seconds mismatch "
                            f"({sum_disc} vs {arm['total_discriminability_seconds']!r})",
                        )
                    )

            cal = arm.get("calibration")
            if cal is None:
                findings.append(
                    Finding(
                        "json_calibration",
                        rel,
                        0,
                        f"Arm {arm_name}: missing calibration block",
                    )
                )
                continue

            # Verdict-to-calibration reconciliation
            calc_killed = sum(
                1
                for v in verdicts
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is not False
            )
            calc_fp = sum(
                1
                for v in verdicts
                if v.get("is_buggy") is False and v.get("status") == "convict"
            )
            calc_nondisc = sum(
                1
                for v in verdicts
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is False
            )
            if calc_killed != int(cal["killed"]) or calc_fp != int(cal["clean_false_positives"]):
                findings.append(
                    Finding(
                        "json_calibration",
                        rel,
                        0,
                        f"Arm {arm_name}: verdict counts ({calc_killed} kill, {calc_fp} fp) != "
                        f"calibration ({cal['killed']}, {cal['clean_false_positives']})",
                    )
                )
            if (
                "non_discriminating_convictions" not in arm
                or calc_nondisc != int(arm["non_discriminating_convictions"])
            ):
                findings.append(
                    Finding(
                        "json_calibration",
                        rel,
                        0,
                        f"Arm {arm_name}: nondisc count {calc_nondisc} != "
                        f"{arm.get('non_discriminating_convictions')!r}",
                    )
                )
            comp_mat = data.get("complementarity_matrix")
            if isinstance(comp_mat, dict) and arm_name in comp_mat:
                comp_sum = sum(int(x) for x in comp_mat[arm_name].values())
                if comp_sum != int(cal["killed"]):
                    findings.append(
                        Finding(
                            "json_calibration",
                            rel,
                            0,
                            f"Arm {arm_name}: complementarity sum {comp_sum} != {cal['killed']}",
                        )
                    )

            expected_kill_str = f"{cal['killed']}/{cal['total_faults']}"
            expected_fp_str = f"{cal['clean_false_positives']}/{cal['total_clean']}"
            row_pat = _ratio_row_pattern(arm_name, expected_kill_str, expected_fp_str)

            if bank_name in {"checking_18", "building_6"}:
                if not row_pat.search(status_txt):
                    findings.append(
                        Finding(
                            "status_json_sync",
                            "STATUS.md",
                            0,
                            f"STATUS.md missing exact {bank_name} row for {arm_name} "
                            f"({expected_kill_str}, FP {expected_fp_str})",
                        )
                    )
                if not row_pat.search(playbook_txt):
                    findings.append(
                        Finding(
                            "playbook_json_sync",
                            playbook_path.relative_to(root).as_posix(),
                            0,
                            f"Playbook missing exact {bank_name} row for {arm_name} "
                            f"({expected_kill_str}, FP {expected_fp_str})",
                        )
                    )
                if report_path is not None and not row_pat.search(report_txt):
                    findings.append(
                        Finding(
                            "report_json_sync",
                            report_path.relative_to(root).as_posix(),
                            0,
                            f"Report HTML missing exact {bank_name} row for {arm_name} "
                            f"({expected_kill_str}, FP {expected_fp_str})",
                        )
                    )
            if bank_name == "checking_18":
                if not row_pat.search(scorecard_txt):
                    findings.append(
                        Finding(
                            "scorecard_json_sync",
                            scorecard_path.relative_to(root).as_posix(),
                            0,
                            f"Scorecard HTML missing exact checking_18 row for {arm_name} "
                            f"({expected_kill_str}, FP {expected_fp_str})",
                        )
                    )

    if "checking_18" not in seen_banks:
        findings.append(
            Finding("json_missing", str(results_dir), 0, "Missing checking_18 JSON artifact")
        )
    if "building_6" not in seen_banks:
        findings.append(
            Finding("json_missing", str(results_dir), 0, "Missing building_6 JSON artifact")
        )


def _check_cross_vendor_dir(
    root: Path,
    results_dir: Path,
    xv_dir: Path | None,
    expected_version: str,
    findings: list[Finding],
) -> None:
    if xv_dir is None:
        return
    if not xv_dir.is_dir():
        findings.append(
            Finding("cross_vendor_sync", str(xv_dir), 0, "Cross-vendor directory missing")
        )
        return
    xv_files = sorted(xv_dir.glob("*.json"))
    if not xv_files:
        findings.append(
            Finding("cross_vendor_sync", str(xv_dir), 0, "No JSON files in cross-vendor dir")
        )
        return

    primary_chk: dict[str, Any] | None = None
    for jf in sorted(results_dir.glob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        if d.get("bank_name") == "checking_18":
            primary_chk = d
            break

    xv_chk: dict[str, Any] | None = None
    xv_blind_files: list[tuple[str, dict[str, Any]]] = []
    for jf in xv_files:
        rel = jf.relative_to(root).as_posix() if jf.is_relative_to(root) else jf.name
        data = json.loads(jf.read_text(encoding="utf-8"))
        _check_finite_recursive(data, "$", rel, findings)
        if "vendor_a" in data and "vendor_b" in data and "arms" in data:
            xv_blind_files.append((rel, data))
            continue
        if "arms" not in data:
            continue
        if data.get("bank_name") == "checking_18":
            xv_chk = data
        if data.get("git_dirty") is not False:
            findings.append(Finding("cross_vendor_sync", rel, 0, "Expected git_dirty=false"))
        if expected_version and data.get("package_version") != expected_version:
            findings.append(
                Finding(
                    "cross_vendor_sync",
                    rel,
                    0,
                    f"package_version {data.get('package_version')!r} != {expected_version!r}",
                )
            )
        if data.get("isolation_mode") != "strict_container" or data.get("actual_backend") not in {
            "bwrap",
            "docker",
        }:
            findings.append(Finding("cross_vendor_sync", rel, 0, "Non-strict container backend"))
        arms = data.get("arms", [])
        if data.get("opaque_target") is True and "opaque_broker_receipts_verified" in data:
            calc_rec = sum(
                1
                for arm_i in arms
                if str(arm_i.get("arm_name", "")) != "baseline_llm_judge"
                for v_i in arm_i.get("verdicts", [])
                if v_i.get("status") == "convict" and int(v_i.get("target_invocations") or 0) >= 1
            )
            if calc_rec != int(data["opaque_broker_receipts_verified"]):
                findings.append(
                    Finding(
                        "cross_vendor_sync",
                        rel,
                        0,
                        f"opaque_broker_receipts_verified={data['opaque_broker_receipts_verified']}"
                        f" != {calc_rec}",
                    )
                )
        for arm in arms:
            arm_name = str(arm.get("arm_name", ""))
            err_n = int(arm.get("error_count", -1))
            cal_is_none = arm.get("calibration") is None
            if cal_is_none != (err_n > 0):
                findings.append(
                    Finding(
                        "cross_vendor_sync",
                        rel,
                        0,
                        f"Arm {arm_name}: fail-loud invariant violated "
                        f"(calibration is None={cal_is_none}, error_count={err_n})",
                    )
                )

    for rel, blind_doc in xv_blind_files:
        if primary_chk is None or xv_chk is None:
            findings.append(
                Finding(
                    "cross_vendor_sync",
                    rel,
                    0,
                    "Missing primary or cross-vendor checking_18 JSON to verify blindness matrix",
                )
            )
            continue
        arms_a = {str(a["arm_name"]): a for a in primary_chk.get("arms", [])}
        arms_b = {str(a["arm_name"]): a for a in xv_chk.get("arms", [])}
        for arm_name, rec in (blind_doc.get("arms") or {}).items():
            if arm_name not in arms_a or arm_name not in arms_b:
                findings.append(
                    Finding("cross_vendor_sync", rel, 0, f"Unknown arm {arm_name!r} in matrix")
                )
                continue
            va = arms_a[arm_name].get("verdicts", [])
            vb = arms_b[arm_name].get("verdicts", [])
            faults = sorted(
                {str(v["repo_name"]) for v in va if v.get("is_buggy") is True}
                & {str(v["repo_name"]) for v in vb if v.get("is_buggy") is True}
            )
            n = len(faults)
            if n == 0:
                continue
            ka = {
                str(v["repo_name"])
                for v in va
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is not False
            } & set(faults)
            kb = {
                str(v["repo_name"])
                for v in vb
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is not False
            } & set(faults)
            n11 = len(ka & kb)
            n10 = len(ka - kb)
            n01 = len(kb - ka)
            n00 = len(set(faults) - (ka | kb))
            p_o = (n11 + n00) / n
            p_a = (n11 + n10) / n
            p_b = (n11 + n01) / n
            p_e = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
            kappa = 1.0 if abs(1.0 - p_e) < 1e-12 else (p_o - p_e) / (1.0 - p_e)
            if (
                int(rec.get("union_kills", -1)) != len(ka | kb)
                or abs(float(rec.get("observed_agreement", -9.0)) - round(p_o, 4)) > 1e-3
                or abs(float(rec.get("cohens_kappa", -9.0)) - round(kappa, 4)) > 1e-3
            ):
                findings.append(
                    Finding(
                        "cross_vendor_sync",
                        rel,
                        0,
                        f"Arm {arm_name}: blindness matrix mismatch "
                        f"(expected union={len(ka | kb)}, agree={p_o:.4f}, kappa={kappa:.4f})",
                    )
                )


def _check_freeze_and_real_papers(
    root: Path,
    freeze_dir: Path | None,
    real_papers_dir: Path | None,
    status_path: Path,
    report_path: Path | None,
    expected_version: str,
    ledger_by_artifact: dict[str, dict[str, str]],
    findings: list[Finding],
) -> None:
    status_txt = status_path.read_text(encoding="utf-8") if status_path.is_file() else ""
    report_txt = (
        report_path.read_text(encoding="utf-8")
        if (report_path is not None and report_path.is_file())
        else ""
    )

    def _validate_run_json(jf: Path, data: dict[str, Any], check_id: str) -> None:
        rel = jf.relative_to(root).as_posix() if jf.is_relative_to(root) else jf.name
        _check_finite_recursive(data, "$", rel, findings)
        if data.get("git_dirty") is not False:
            findings.append(Finding(check_id, rel, 0, "Expected git_dirty=false"))
        if expected_version and data.get("package_version") != expected_version:
            findings.append(
                Finding(
                    check_id,
                    rel,
                    0,
                    f"package_version {data.get('package_version')!r} != {expected_version!r}",
                )
            )
        if data.get("isolation_mode") != "strict_container" or data.get("actual_backend") not in {
            "bwrap",
            "docker",
        }:
            findings.append(Finding(check_id, rel, 0, "Expected strict_container + bwrap/docker"))
        if rel in ledger_by_artifact:
            lcm = str(ledger_by_artifact[rel].get("git_commit", "")).strip()
            jcm = str(data.get("git_commit", "")).strip()
            if lcm and jcm and lcm != jcm:
                findings.append(
                    Finding(check_id, rel, 0, f"Ledger git_commit {lcm!r} != JSON {jcm!r}")
                )
        arms = data.get("arms", [])
        if data.get("opaque_target") is True and "opaque_broker_receipts_verified" in data:
            calc_rec = sum(
                1
                for arm_i in arms
                if str(arm_i.get("arm_name", "")) != "baseline_llm_judge"
                for v_i in arm_i.get("verdicts", [])
                if v_i.get("status") == "convict" and int(v_i.get("target_invocations") or 0) >= 1
            )
            if calc_rec != int(data["opaque_broker_receipts_verified"]):
                findings.append(
                    Finding(
                        check_id,
                        rel,
                        0,
                        f"opaque_broker_receipts_verified={data['opaque_broker_receipts_verified']}"
                        f" != {calc_rec}",
                    )
                )
        for arm in arms:
            arm_name = str(arm.get("arm_name", ""))
            verdicts = arm.get("verdicts", [])
            err_n = int(arm.get("error_count", -1))
            cal_is_none = arm.get("calibration") is None
            if cal_is_none != (err_n > 0):
                findings.append(
                    Finding(
                        check_id,
                        rel,
                        0,
                        f"Arm {arm_name}: fail-loud violated "
                        f"(calibration is None={cal_is_none}, error_count={err_n})",
                    )
                )
            sum_in = sum(int(v.get("input_tokens", 0)) for v in verdicts)
            sum_out = sum(int(v.get("output_tokens", 0)) for v in verdicts)
            sum_turns = sum(int(v.get("turns_used", 0)) for v in verdicts)
            sum_wall = round(sum(float(v.get("wall_seconds", 0.0)) for v in verdicts), 4)
            sum_start = round(sum(float(v.get("startup_seconds", 0.0)) for v in verdicts), 4)
            sum_llm = round(sum(float(v.get("llm_seconds", 0.0)) for v in verdicts), 4)
            sum_ctr = round(sum(float(v.get("container_seconds", 0.0)) for v in verdicts), 4)
            sum_disc = round(
                sum(float(v.get("discriminability_seconds", 0.0)) for v in verdicts), 4
            )
            if (
                sum_in != int(arm.get("total_input_tokens", -1))
                or sum_out != int(arm.get("total_output_tokens", -1))
                or sum_turns != int(arm.get("total_turns", -1))
            ):
                findings.append(
                    Finding(check_id, rel, 0, f"Arm {arm_name}: token/turn sum mismatch")
                )
            for field_name, computed in (
                ("sum_verdict_wall_seconds", sum_wall),
                ("total_startup_seconds", sum_start),
                ("total_llm_seconds", sum_llm),
                ("total_container_seconds", sum_ctr),
                ("total_discriminability_seconds", sum_disc),
            ):
                if field_name not in arm or abs(computed - float(arm[field_name])) > 0.05:
                    findings.append(
                        Finding(check_id, rel, 0, f"Arm {arm_name}: {field_name} sum mismatch")
                    )

    if freeze_dir is not None:
        if not freeze_dir.is_dir():
            findings.append(Finding("freeze_json_sync", str(freeze_dir), 0, "Missing freeze dir"))
        else:
            f_runs: dict[str, dict[str, Any]] = {}
            f_blind: tuple[str, dict[str, Any]] | None = None
            for jf in sorted(freeze_dir.glob("*.json")):
                rel = jf.relative_to(root).as_posix() if jf.is_relative_to(root) else jf.name
                data = json.loads(jf.read_text(encoding="utf-8"))
                if "vendor_a" in data and "vendor_b" in data and "arms" in data:
                    _check_finite_recursive(data, "$", rel, findings)
                    f_blind = (rel, data)
                elif data.get("bank_name") == "sealed_12":
                    _validate_run_json(jf, data, "freeze_json_sync")
                    f_runs[jf.name] = data
                    for arm in data.get("arms", []):
                        cal = arm.get("calibration")
                        if cal is None:
                            continue
                        an = str(arm["arm_name"])
                        ks = f"{cal['killed']}/{cal['total_faults']}"
                        fps = f"{cal['clean_false_positives']}/{cal['total_clean']}"
                        pat = _ratio_row_pattern(an, ks, fps)
                        if not pat.search(status_txt):
                            findings.append(
                                Finding(
                                    "freeze_report_sync",
                                    "STATUS.md",
                                    0,
                                    f"STATUS.md missing Freeze {jf.name} {an} ({ks}, FP {fps})",
                                )
                            )
                        if report_path is not None and not pat.search(report_txt):
                            findings.append(
                                Finding(
                                    "freeze_report_sync",
                                    report_path.relative_to(root).as_posix(),
                                    0,
                                    f"Report missing Freeze {jf.name} {an} ({ks}, FP {fps})",
                                )
                            )
            if f_blind is not None:
                rel_b, bdoc = f_blind
                fc = f_runs.get("sealed12_freeze_codex.json")
                fg = f_runs.get("sealed12_freeze_gemini4.json")
                if fc is None or fg is None:
                    findings.append(
                        Finding("freeze_json_sync", rel_b, 0, "Missing Freeze codex/gemini4 JSONs")
                    )
                else:
                    arms_a = {str(a["arm_name"]): a for a in fc.get("arms", [])}
                    arms_b = {str(a["arm_name"]): a for a in fg.get("arms", [])}
                    for an, rec in (bdoc.get("arms") or {}).items():
                        if an not in arms_a or an not in arms_b:
                            findings.append(
                                Finding("freeze_json_sync", rel_b, 0, f"Unknown arm {an!r}")
                            )
                            continue
                        va = arms_a[an].get("verdicts", [])
                        vb = arms_b[an].get("verdicts", [])
                        faults = sorted(
                            {str(v["repo_name"]) for v in va if v.get("is_buggy") is True}
                            & {str(v["repo_name"]) for v in vb if v.get("is_buggy") is True}
                        )
                        n = len(faults)
                        if n == 0:
                            continue
                        ka = {
                            str(v["repo_name"])
                            for v in va
                            if v.get("is_buggy") is True
                            and v.get("status") == "convict"
                            and v.get("discriminates_clean_twin") is not False
                        } & set(faults)
                        kb = {
                            str(v["repo_name"])
                            for v in vb
                            if v.get("is_buggy") is True
                            and v.get("status") == "convict"
                            and v.get("discriminates_clean_twin") is not False
                        } & set(faults)
                        n11 = len(ka & kb)
                        n10 = len(ka - kb)
                        n01 = len(kb - ka)
                        n00 = len(set(faults) - (ka | kb))
                        p_o = (n11 + n00) / n
                        p_a = (n11 + n10) / n
                        p_b = (n11 + n01) / n
                        p_e = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
                        kappa = 1.0 if abs(1.0 - p_e) < 1e-12 else (p_o - p_e) / (1.0 - p_e)
                        if (
                            int(rec.get("union_kills", -1)) != len(ka | kb)
                            or abs(float(rec.get("observed_agreement", -9.0)) - round(p_o, 4))
                            > 1e-3
                            or abs(float(rec.get("cohens_kappa", -9.0)) - round(kappa, 4)) > 1e-3
                        ):
                            findings.append(
                                Finding(
                                    "freeze_json_sync",
                                    rel_b,
                                    0,
                                    f"Freeze blindness mismatch on {an}: expected "
                                    f"union={len(ka | kb)} kappa={kappa:.4f}",
                                )
                            )

    if real_papers_dir is not None:
        if not real_papers_dir.is_dir():
            findings.append(
                Finding("freeze_json_sync", str(real_papers_dir), 0, "Missing real_papers dir")
            )
        else:
            rp_runs: dict[str, dict[str, Any]] = {}
            rp_sum: tuple[str, dict[str, Any]] | None = None
            for jf in sorted(real_papers_dir.glob("*.json")):
                rel = jf.relative_to(root).as_posix() if jf.is_relative_to(root) else jf.name
                data = json.loads(jf.read_text(encoding="utf-8"))
                if jf.name == "real_papers_summary.json":
                    _check_finite_recursive(data, "$", rel, findings)
                    rp_sum = (rel, data)
                elif data.get("bank_name") == "real_papers_8":
                    _validate_run_json(jf, data, "freeze_json_sync")
                    rp_runs[jf.name] = data
            if rp_sum is not None:
                rel_s, sdoc = rp_sum
                for v_key, fname in (
                    ("codex", "real_papers8_codex.json"),
                    ("gemini4", "real_papers8_gemini4.json"),
                ):
                    run_doc = rp_runs.get(fname)
                    if run_doc is None:
                        findings.append(
                            Finding("freeze_json_sync", rel_s, 0, f"Missing {fname} for summary")
                        )
                        continue
                    arms_map = {str(a["arm_name"]): a for a in run_doc.get("arms", [])}
                    for an, rec in (sdoc.get("arm_totals", {}).get(v_key) or {}).items():
                        arm = arms_map.get(an)
                        if arm is None:
                            findings.append(
                                Finding("freeze_json_sync", rel_s, 0, f"Unknown arm {an}")
                            )
                            continue
                        verdicts = arm.get("verdicts", [])
                        p_k = sum(
                            1
                            for v in verdicts
                            if v.get("is_buggy") is True and v.get("status") == "convict"
                        )
                        w_c = sum(
                            1
                            for v in verdicts
                            if v.get("is_buggy") is False and v.get("status") == "convict"
                        )
                        if p_k != int(rec.get("planted_kills", -1)) or w_c != int(
                            rec.get("wild_convictions", -1)
                        ):
                            findings.append(
                                Finding(
                                    "freeze_json_sync",
                                    rel_s,
                                    0,
                                    f"Real-paper summary mismatch for {v_key}/{an}: "
                                    f"planted={p_k}, wild={w_c}",
                                )
                            )
                        if an == "H08_blackbox_hunter":
                            ks = f"{p_k}/{rec['planted_total']}"
                            rp_pat = re.compile(
                                rf"{re.escape(an)}[^\n]*(?<!\d){re.escape(ks)}(?!\d)"
                            )
                            if not rp_pat.search(status_txt):
                                findings.append(
                                    Finding(
                                        "freeze_report_sync",
                                        "STATUS.md",
                                        0,
                                        f"STATUS.md missing real-paper H08 planted count {ks}",
                                    )
                                )
                            if report_path is not None and not rp_pat.search(report_txt):
                                findings.append(
                                    Finding(
                                        "freeze_report_sync",
                                        report_path.relative_to(root).as_posix(),
                                        0,
                                        f"Report HTML missing real-paper H08 planted count {ks}",
                                    )
                                )


def _check_generator_parity(
    root: Path,
    results_dir: Path,
    xv_dir: Path | None,
    sc_path: Path,
    rep_path: Path | None,
    findings: list[Finding],
    *,
    freeze_dir: Path | None = None,
    real_papers_dir: Path | None = None,
) -> None:
    scores_path = root / "protocol" / "round_scores.json"
    if (
        not scores_path.is_file()
        or rep_path is None
        or not sc_path.is_file()
        or not rep_path.is_file()
    ):
        return
    gen_script = REPO_ROOT / "tools" / "generate_round_scorecard.py"
    if not gen_script.is_file():
        return
    spec = importlib.util.spec_from_file_location("_bt_gen_parity", gen_script)
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    chk_path: Path | None = None
    bld_path: Path | None = None
    for jf in sorted(results_dir.glob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        if d.get("bank_name") == "checking_18" and chk_path is None:
            chk_path = jf
        elif d.get("bank_name") == "building_6" and bld_path is None:
            bld_path = jf
    if chk_path is None or bld_path is None:
        return

    xv_chk_path: Path | None = None
    xv_blind_path: Path | None = None
    if xv_dir is not None and xv_dir.is_dir():
        for jf in sorted(xv_dir.glob("*.json")):
            d = json.loads(jf.read_text(encoding="utf-8"))
            if "vendor_a" in d and "vendor_b" in d and xv_blind_path is None:
                xv_blind_path = jf
            elif d.get("bank_name") == "checking_18" and xv_chk_path is None:
                xv_chk_path = jf

    scores_doc = json.loads(scores_path.read_text(encoding="utf-8"))
    chk_doc = json.loads(chk_path.read_text(encoding="utf-8"))
    bld_doc = json.loads(bld_path.read_text(encoding="utf-8"))
    chk_sha = mod._sha256_prefix(chk_path)
    bld_sha = mod._sha256_prefix(bld_path)
    rel_link = Path(os.path.relpath(rep_path.resolve(), sc_path.resolve().parent)).as_posix()
    exp_sc = mod.render_scorecard_html(scores_doc, chk_doc, chk_sha, report_rel_link=rel_link)
    f_codex = f_gem = f_blind = None
    f_codex_sha = f_gem_sha = ""
    if freeze_dir is not None and freeze_dir.is_dir():
        fc_p = freeze_dir / "sealed12_freeze_codex.json"
        fg_p = freeze_dir / "sealed12_freeze_gemini4.json"
        fb_p = freeze_dir / "cross_vendor_blindness_freeze.json"
        if fc_p.is_file() and fg_p.is_file() and fb_p.is_file():
            f_codex = json.loads(fc_p.read_text(encoding="utf-8"))
            f_codex_sha = mod._sha256_prefix(fc_p)
            f_gem = json.loads(fg_p.read_text(encoding="utf-8"))
            f_gem_sha = mod._sha256_prefix(fg_p)
            f_blind = json.loads(fb_p.read_text(encoding="utf-8"))
    rp_sum = None
    rp_sum_sha = ""
    if real_papers_dir is not None and real_papers_dir.is_dir():
        rp_p = real_papers_dir / "real_papers_summary.json"
        if rp_p.is_file():
            rp_sum = json.loads(rp_p.read_text(encoding="utf-8"))
            rp_sum_sha = mod._sha256_prefix(rp_p)

    exp_rep = mod.render_publication_report_html(
        scores_doc,
        chk_doc,
        bld_doc,
        chk_sha,
        bld_sha,
        cross_vendor_checking=(
            json.loads(xv_chk_path.read_text(encoding="utf-8")) if xv_chk_path else None
        ),
        cross_vendor_checking_sha=(mod._sha256_prefix(xv_chk_path) if xv_chk_path else ""),
        cross_vendor_blindness=(
            json.loads(xv_blind_path.read_text(encoding="utf-8")) if xv_blind_path else None
        ),
        freeze_codex=f_codex,
        freeze_codex_sha=f_codex_sha,
        freeze_gemini4=f_gem,
        freeze_gemini4_sha=f_gem_sha,
        freeze_blindness=f_blind,
        real_papers_summary=rp_sum,
        real_papers_summary_sha=rp_sum_sha,
    )
    if sc_path.read_text(encoding="utf-8") != exp_sc:
        findings.append(
            Finding(
                "generator_parity",
                sc_path.relative_to(root).as_posix(),
                0,
                "Scorecard HTML drifted from zero-touch tools/generate_round_scorecard.py output",
            )
        )
    if rep_path.read_text(encoding="utf-8") != exp_rep:
        findings.append(
            Finding(
                "generator_parity",
                rep_path.relative_to(root).as_posix(),
                0,
                "Report HTML drifted from zero-touch tools/generate_round_scorecard.py output",
            )
        )


def verify_all(
    *,
    root: Path = REPO_ROOT,
    results_dir: Path | None = None,
    cross_vendor_dir: Path | None = None,
    freeze_dir: Path | None = None,
    real_papers_dir: Path | None = None,
    scorecard_path: Path | None = None,
    catalogue_path: Path | None = None,
    playbook_path: Path | None = None,
    report_path: Path | None = None,
) -> list[Finding]:
    """Run all deliverable verification families and return every mismatch."""
    root = root.resolve()

    def _resolve_under_root(p: Path | None, default: Path) -> Path:
        if p is None:
            return default
        return (root / p).resolve() if not p.is_absolute() else p.resolve()

    res_dir = _resolve_under_root(results_dir, root / "results" / "round_3")
    xv_dir = _resolve_under_root(cross_vendor_dir, root) if cross_vendor_dir is not None else None
    frz_dir = _resolve_under_root(freeze_dir, root) if freeze_dir is not None else None
    rp_dir = _resolve_under_root(real_papers_dir, root) if real_papers_dir is not None else None
    sc_path = _resolve_under_root(
        scorecard_path,
        root / "docs" / "scorecard" / "blindtrial-adversarial-scorecard.html",
    )
    cat_path = _resolve_under_root(
        catalogue_path,
        root / "docs" / "scorecard" / "blindtrial-expansion-catalogue.html",
    )
    pb_path = _resolve_under_root(playbook_path, root / "docs" / "blindtrial-rounds-playbook.md")
    rep_path = (
        _resolve_under_root(report_path, root) if report_path is not None else None
    )
    status_path = root / "STATUS.md"

    req_files = [root / "README.md", status_path, pb_path, sc_path, cat_path]
    req_htmls = [sc_path, cat_path]
    if rep_path is not None:
        req_files.append(rep_path)
        req_htmls.append(rep_path)

    findings: list[Finding] = []
    _check_required_non_empty(req_files, root, findings)
    _check_em_dashes(root, findings)
    _check_html_balance(root, req_htmls, findings)
    expected_version = _check_version_sync(root, sc_path, pb_path, rep_path, findings)
    _check_scorecard_html(root, sc_path, findings)
    _check_catalogue_html(root, cat_path, findings)
    ledger_map = _check_custody(root, res_dir, findings, freeze_dir=frz_dir)
    archive_expected_ver = "" if frz_dir is not None else expected_version
    _check_raw_jsons_and_doc_sync(
        root,
        res_dir,
        status_path,
        pb_path,
        sc_path,
        rep_path,
        archive_expected_ver,
        ledger_map,
        findings,
    )
    _check_cross_vendor_dir(root, res_dir, xv_dir, archive_expected_ver, findings)
    _check_freeze_and_real_papers(
        root,
        frz_dir,
        rp_dir,
        status_path,
        rep_path,
        expected_version,
        ledger_map,
        findings,
    )
    _check_generator_parity(
        root,
        res_dir,
        xv_dir,
        sc_path,
        rep_path,
        findings,
        freeze_dir=frz_dir,
        real_papers_dir=rp_dir,
    )
    return findings


def _build_clean_synthetic_workspace(root: Path) -> None:
    (root / "src" / "blindtrial").mkdir(parents=True)
    (root / "protocol").mkdir(parents=True)
    (root / "holdout_sealed" / "s1").mkdir(parents=True)
    (root / "docs" / "scorecard").mkdir(parents=True)
    (root / "docs" / "reports").mkdir(parents=True)
    (root / "docs" / "progress").mkdir(parents=True)
    (root / "results" / "round_3" / "cross_vendor").mkdir(parents=True)

    (root / "pyproject.toml").write_text(
        '[project]\nname = "blindtrial"\nversion = "0.5.0"\n', encoding="utf-8"
    )
    (root / "src" / "blindtrial" / "__init__.py").write_text(
        '__version__ = "0.5.0"\n', encoding="utf-8"
    )
    (root / "protocol" / "rounds-config.yaml").write_text(
        'project:\n  version_tag_prefix: "v0.5.0"\n', encoding="utf-8"
    )
    (root / "README.md").write_text(
        "# blindtrial\nClean docs without em dashes.\n", encoding="utf-8"
    )
    (root / "docs" / "progress" / "round3-note.md").write_text(
        "# Round 3 Note\nClean prose without em dashes.\n", encoding="utf-8"
    )
    (root / "STATUS.md").write_text(
        "# Status\n**Stage:** v0.5.0 Round 3 complete\n"
        "- `H02_differential` (checking_18): 2/12 killed, 0/6 clean FP.\n"
        "- `H03_probes` (building_6): 3/3 killed, 0/3 clean FP.\n",
        encoding="utf-8",
    )
    (root / "docs" / "blindtrial-rounds-playbook.md").write_text(
        "# Playbook v0.5.0\n"
        "| H02_differential | 2/12 | 0/6 |\n"
        "| H03_probes | 3/3 | 0/3 |\n",
        encoding="utf-8",
    )

    sealed_file = root / "holdout_sealed" / "s1" / "run.py"
    sealed_file.write_text("print('sealed')\n", encoding="utf-8")
    (root / "protocol" / "sealed_holdout_manifest.tsv").write_text(
        f"relative_path\tsha256\tstatus\nholdout_sealed/s1/run.py\t{_sha256_file(sealed_file)}\tSEALED\n",
        encoding="utf-8",
    )
    (root / "protocol" / "look_ledger.tsv").write_text(
        "look_id\tdate\tround\tbank\ttag\tgit_commit\tartifact_path\tpre_registered_prediction\tobserved_summary\n"
        "B05\t2026-12-14\tround_3\tbuilding_6\tsighted\tabc1234\tresults/round_3/building6.json\tpred\tobs\n"
        "C03\t2026-12-14\tround_3\tchecking_18\tsighted\tabc1234\tresults/round_3/checking18.json\tpred\tobs\n",
        encoding="utf-8",
    )

    scores = [8.0, 8.0, 7.5, 8.0, 8.0, 8.0, 8.0, 8.0, 7.5, 8.5, 9.0, 8.5]
    mean_12 = sum(scores) / 12.0
    cards_html = "\n".join(
        f'<div data-dim="{i}" data-score="{sc:.1f}" '
        f'data-band="{"bic" if sc >= 9.0 else "front"}" data-round="Round 3">Dim {i}</div>'
        for i, sc in enumerate(scores, start=1)
    )
    svg_html = "\n".join(
        f'<rect data-svg-dim="{i}" width="{sc * 30.0:.1f}" height="12"/>'
        for i, sc in enumerate(scores, start=1)
    )
    rivals_html = "\n".join(
        f'<tr data-rival-id="{rid}" data-rival-scores="8.0,8.0,8.0,8.0,8.0,8.0,8.0" '
        f'data-rival-mean="8.00"><td>{rid}</td></tr>'
        for rid in sorted(EXPECTED_RIVALS)
    )
    scorecard_html = (
        "<!DOCTYPE html><html><head><title>Scorecard v0.5.0</title></head>"
        f'<body data-active-round="Round 3" data-kpi-composite="{mean_12:.2f}" '
        'data-kpi-crit="0" data-kpi-dev="0" data-kpi-front="12" data-kpi-bic="1">'
        f'<svg data-svg-scale="30.0">{svg_html}</svg>'
        f"{cards_html}"
        f"<table>{rivals_html}</table>"
        "<table><tr><td>H02_differential</td><td>2/12</td><td>0/6</td></tr></table>"
        "</body></html>\n"
    )
    (root / "docs" / "scorecard" / "blindtrial-adversarial-scorecard.html").write_text(
        scorecard_html, encoding="utf-8"
    )
    report_html = (
        "<!DOCTYPE html><html><head><title>Round 3 Report v0.5.0</title></head>"
        "<body><h1>BlindTrial v0.5.0 Round 3 Technical Report</h1>"
        "<table><tr><td>H02_differential</td><td>2/12</td><td>0/6</td></tr>"
        "<tr><td>H03_probes</td><td>3/3</td><td>0/3</td></tr></table>"
        "</body></html>\n"
    )
    (root / "docs" / "reports" / "round3-report.html").write_text(
        report_html, encoding="utf-8"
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

    b6_report = {
        "git_commit": "abc1234",
        "git_dirty": False,
        "package_version": "0.5.0",
        "bank_name": "building_6",
        "isolation_mode": "strict_container",
        "actual_backend": "bwrap",
        "opaque_target": True,
        "opaque_broker_receipts_verified": 3,
        "total_wall_seconds": 1.2,
        "total_pairs": 3,
        "total_pipelines": 6,
        "look_id": "B05",
        "backend_version": "bwrap",
        "max_workers": 6,
        "parallel_double_replay": True,
        "unique_kills_over_h03": {},
        "complementarity_matrix": {
            "H03_probes": {"data_leakage": 1, "conservation_law": 1, "evaluation_bug": 1}
        },
        "arms": [
            {
                "arm_name": "H03_probes",
                "error_count": 0,
                "non_discriminating_convictions": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_turns": 3,
                "total_wall_seconds": 1.2,
                "sum_verdict_wall_seconds": 1.2,
                "total_startup_seconds": 0.0,
                "total_llm_seconds": 0.0,
                "total_container_seconds": 1.2,
                "total_discriminability_seconds": 0.3,
                "calibration": {
                    "killed": 3,
                    "total_faults": 3,
                    "clean_false_positives": 0,
                    "total_clean": 3,
                    "ci_low": 0.292,
                    "ci_high": 1.0,
                    "fpr_ci_low": 0.0,
                    "fpr_ci_high": 0.708,
                },
                "verdicts": [
                    {
                        "repo_name": "b1",
                        "is_buggy": True,
                        "status": "convict",
                        "discriminates_clean_twin": True,
                        "target_invocations": 1,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "turns_used": 1,
                        "wall_seconds": 0.4,
                        "startup_seconds": 0.0,
                        "llm_seconds": 0.0,
                        "container_seconds": 0.4,
                        "discriminability_seconds": 0.1,
                    },
                    {
                        "repo_name": "b2",
                        "is_buggy": True,
                        "status": "convict",
                        "discriminates_clean_twin": True,
                        "target_invocations": 1,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "turns_used": 1,
                        "wall_seconds": 0.4,
                        "startup_seconds": 0.0,
                        "llm_seconds": 0.0,
                        "container_seconds": 0.4,
                        "discriminability_seconds": 0.1,
                    },
                    {
                        "repo_name": "b3",
                        "is_buggy": True,
                        "status": "convict",
                        "discriminates_clean_twin": True,
                        "target_invocations": 1,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "turns_used": 1,
                        "wall_seconds": 0.4,
                        "startup_seconds": 0.0,
                        "llm_seconds": 0.0,
                        "container_seconds": 0.4,
                        "discriminability_seconds": 0.1,
                    },
                ],
            }
        ],
    }
    c18_report = {
        "git_commit": "abc1234",
        "git_dirty": False,
        "package_version": "0.5.0",
        "bank_name": "checking_18",
        "isolation_mode": "strict_container",
        "actual_backend": "bwrap",
        "opaque_target": True,
        "opaque_broker_receipts_verified": 2,
        "total_wall_seconds": 1.2,
        "total_pairs": 12,
        "total_pipelines": 18,
        "look_id": "C03",
        "backend_version": "bwrap",
        "max_workers": 6,
        "parallel_double_replay": True,
        "unique_kills_over_h03": {"H02_differential": ["f1", "f2"]},
        "complementarity_matrix": {
            "H02_differential": {"conservation_law": 1, "formula_bug": 1}
        },
        "arms": [
            {
                "arm_name": "H02_differential",
                "error_count": 0,
                "non_discriminating_convictions": 0,
                "total_input_tokens": 100,
                "total_output_tokens": 20,
                "total_turns": 2,
                "total_wall_seconds": 1.2,
                "sum_verdict_wall_seconds": 1.2,
                "total_startup_seconds": 0.2,
                "total_llm_seconds": 0.8,
                "total_container_seconds": 0.2,
                "total_discriminability_seconds": 0.2,
                "calibration": {
                    "killed": 2,
                    "total_faults": 12,
                    "clean_false_positives": 0,
                    "total_clean": 6,
                    "ci_low": 0.021,
                    "ci_high": 0.484,
                    "fpr_ci_low": 0.0,
                    "fpr_ci_high": 0.459,
                },
                "verdicts": [
                    {
                        "repo_name": "f1",
                        "is_buggy": True,
                        "status": "convict",
                        "discriminates_clean_twin": True,
                        "target_invocations": 1,
                        "input_tokens": 50,
                        "output_tokens": 10,
                        "turns_used": 1,
                        "wall_seconds": 0.6,
                        "startup_seconds": 0.1,
                        "llm_seconds": 0.4,
                        "container_seconds": 0.1,
                        "discriminability_seconds": 0.1,
                    },
                    {
                        "repo_name": "f2",
                        "is_buggy": True,
                        "status": "convict",
                        "discriminates_clean_twin": True,
                        "target_invocations": 1,
                        "input_tokens": 50,
                        "output_tokens": 10,
                        "turns_used": 1,
                        "wall_seconds": 0.6,
                        "startup_seconds": 0.1,
                        "llm_seconds": 0.4,
                        "container_seconds": 0.1,
                        "discriminability_seconds": 0.1,
                    },
                ],
            }
        ],
    }
    xv_c18_report = {
        "git_commit": "abc1234",
        "git_dirty": False,
        "package_version": "0.5.0",
        "bank_name": "checking_18",
        "isolation_mode": "strict_container",
        "actual_backend": "bwrap",
        "opaque_target": True,
        "opaque_broker_receipts_verified": 1,
        "total_wall_seconds": 1.2,
        "look_id": "C04",
        "model_name": "vendor-b",
        "arms": [
            {
                "arm_name": "H02_differential",
                "error_count": 0,
                "non_discriminating_convictions": 0,
                "total_input_tokens": 80,
                "total_output_tokens": 16,
                "total_turns": 2,
                "total_wall_seconds": 1.0,
                "sum_verdict_wall_seconds": 1.0,
                "calibration": {
                    "killed": 1,
                    "total_faults": 12,
                    "clean_false_positives": 0,
                    "total_clean": 6,
                    "ci_low": 0.002,
                    "ci_high": 0.385,
                    "fpr_ci_low": 0.0,
                    "fpr_ci_high": 0.459,
                },
                "verdicts": [
                    {
                        "repo_name": "f1",
                        "is_buggy": True,
                        "status": "convict",
                        "discriminates_clean_twin": True,
                        "target_invocations": 1,
                    },
                    {
                        "repo_name": "f2",
                        "is_buggy": True,
                        "status": "pass",
                        "discriminates_clean_twin": None,
                        "target_invocations": 1,
                    },
                ],
            }
        ],
    }
    xv_blind_doc = {
        "vendor_a": "vendor-a",
        "vendor_b": "vendor-b",
        "bank_name": "checking_18",
        "arms": {
            "H02_differential": {
                "total_faults": 2,
                "vendor_a_kills": 2,
                "vendor_b_kills": 1,
                "joint_kills": 1,
                "union_kills": 2,
                "only_vendor_a": ["f2"],
                "only_vendor_b": [],
                "shared_misses": [],
                "observed_agreement": 0.5,
                "cohens_kappa": 0.0,
            }
        },
    }
    (root / "results" / "round_3" / "building6.json").write_text(
        json.dumps(b6_report, indent=2), encoding="utf-8"
    )
    (root / "results" / "round_3" / "checking18.json").write_text(
        json.dumps(c18_report, indent=2), encoding="utf-8"
    )
    (root / "results" / "round_3" / "cross_vendor" / "checking18_v2.json").write_text(
        json.dumps(xv_c18_report, indent=2), encoding="utf-8"
    )
    (root / "results" / "round_3" / "cross_vendor" / "cross_vendor_blindness.json").write_text(
        json.dumps(xv_blind_doc, indent=2), encoding="utf-8"
    )


def run_self_test() -> int:
    """Prove clean fixture passes with 0 findings and 40/40 planted mutations fail loudly."""
    with tempfile.TemporaryDirectory(prefix="bt_vtest_clean_") as td:
        root = Path(td)
        _build_clean_synthetic_workspace(root)
        clean_findings = verify_all(
            root=root,
            results_dir=Path("results/round_3"),
            cross_vendor_dir=Path("results/round_3/cross_vendor"),
            report_path=Path("docs/reports/round3-report.html"),
        )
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
                "# Status\n**Stage:** v0.1.0\n"
                "- `H02_differential`: 2/12, 0/6.\n- `H03_probes`: 3/3, 0/3.\n",
                encoding="utf-8",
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
                    'data-band="front" data-round="Round 3">Dim 12</div>',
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
                    'data-dim="3" data-score="7.5" data-band="front" data-round="Round 3"',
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
                .replace('data-rival-mean="8.00"', 'data-rival-mean="9.10"', 1),
                encoding="utf-8",
            ),
        ),
        (
            "m13_rival_weighted_label",
            "rival_weighted_label",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace("<td>blindtrial_stack</td>", "<td>Weighted Composite</td>"),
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
                + "C04\t2026-12-14\tround_3\tchecking_18\tsighted\tabc1234\t"
                + "results/round_3/checking18.json\tp\to\n"
                + "C05\t2026-12-14\tround_3\tchecking_18\tsighted\tabc1234\t"
                + "results/round_3/checking18.json\tp\to\n",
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
            lambda r: (r / "results/round_3/checking18.json").write_text(
                (r / "results/round_3/checking18.json")
                .read_text(encoding="utf-8")
                .replace('"git_commit": "abc1234"', '"git_commit": "unknown"'),
                encoding="utf-8",
            ),
        ),
        (
            "m19_json_non_strict_backend_spoof",
            "json_strict_backend",
            lambda r: (r / "results/round_3/checking18.json").write_text(
                (r / "results/round_3/checking18.json")
                .read_text(encoding="utf-8")
                .replace('"actual_backend": "bwrap"', '"actual_backend": "subprocess_clean"'),
                encoding="utf-8",
            ),
        ),
        (
            "m20_json_token_sum_mismatch",
            "json_token_additivity",
            lambda r: (r / "results/round_3/checking18.json").write_text(
                (r / "results/round_3/checking18.json")
                .read_text(encoding="utf-8")
                .replace('"total_input_tokens": 100', '"total_input_tokens": 999'),
                encoding="utf-8",
            ),
        ),
        (
            "m21_status_kill_count_drift",
            "status_json_sync",
            lambda r: (r / "STATUS.md").write_text(
                "# Status\n**Stage:** v0.5.0\n"
                "- `H02_differential`: 5/12, 0/6.\n- `H03_probes`: 3/3, 0/3.\n",
                encoding="utf-8",
            ),
        ),
        (
            "m22_playbook_kill_count_drift",
            "playbook_json_sync",
            lambda r: (r / "docs/blindtrial-rounds-playbook.md").write_text(
                "# Playbook v0.5.0\n"
                "| H02_differential | 5/12 | 0/6 |\n| H03_probes | 3/3 | 0/3 |\n",
                encoding="utf-8",
            ),
        ),
        (
            "m23_missing_playbook_silent_skip",
            "missing_deliverable",
            lambda r: (r / "docs/blindtrial-rounds-playbook.md").unlink(),
        ),
        (
            "m24_empty_status_silent_skip",
            "missing_deliverable",
            lambda r: (r / "STATUS.md").write_text("", encoding="utf-8"),
        ),
        (
            "m25_substring_12_vs_2_exploit",
            "status_json_sync",
            lambda r: (r / "STATUS.md").write_text(
                "# Status\n**Stage:** v0.5.0\n"
                "- `H02_differential`: 12/12, 0/6.\n- `H03_probes`: 3/3, 0/3.\n",
                encoding="utf-8",
            ),
        ),
        (
            "m26_json_git_dirty_true",
            "json_provenance",
            lambda r: (r / "results/round_3/checking18.json").write_text(
                (r / "results/round_3/checking18.json")
                .read_text(encoding="utf-8")
                .replace('"git_dirty": false', '"git_dirty": true'),
                encoding="utf-8",
            ),
        ),
        (
            "m27_json_non_strict_mode_checking",
            "json_strict_backend",
            lambda r: (r / "results/round_3/checking18.json").write_text(
                (r / "results/round_3/checking18.json")
                .read_text(encoding="utf-8")
                .replace(
                    '"isolation_mode": "strict_container"',
                    '"isolation_mode": "subprocess_clean"',
                )
                .replace('"actual_backend": "bwrap"', '"actual_backend": "subprocess_clean"'),
                encoding="utf-8",
            ),
        ),
        (
            "m28_json_arm_error_nonzero",
            "json_arm_errors",
            lambda r: (r / "results/round_3/checking18.json").write_text(
                (r / "results/round_3/checking18.json")
                .read_text(encoding="utf-8")
                .replace('"error_count": 0', '"error_count": 2'),
                encoding="utf-8",
            ),
        ),
        (
            "m29_kpi_bic_drift",
            "band_count_sync",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace('data-kpi-bic="1"', 'data-kpi-bic="0"'),
                encoding="utf-8",
            ),
        ),
        (
            "m30_rival_row_count_short",
            "rival_matrix_sync",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace(
                    '<tr data-rival-id="unit_tests_only" '
                    'data-rival-scores="8.0,8.0,8.0,8.0,8.0,8.0,8.0" '
                    'data-rival-mean="8.00"><td>unit_tests_only</td></tr>',
                    "",
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m31_scorecard_checking18_drift",
            "scorecard_json_sync",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace("<td>2/12</td>", "<td>12/12</td>"),
                encoding="utf-8",
            ),
        ),
        (
            "m32_em_dash_progress_doc",
            "em_dash",
            lambda r: (r / "docs/progress/round3-note.md").write_text(
                "# Round 3 Note\nBad \u2014 em dash here.\n", encoding="utf-8"
            ),
        ),
        (
            "m33_missing_round_report_html",
            "missing_deliverable",
            lambda r: (r / "docs/reports/round3-report.html").unlink(),
        ),
        (
            "m34_json_discriminability_additivity",
            "json_discriminability_additivity",
            lambda r: (r / "results/round_3/checking18.json").write_text(
                (r / "results/round_3/checking18.json")
                .read_text(encoding="utf-8")
                .replace(
                    '"total_discriminability_seconds": 0.2',
                    '"total_discriminability_seconds": 9.9',
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m35_report_json_sync",
            "report_json_sync",
            lambda r: (r / "docs/reports/round3-report.html").write_text(
                (r / "docs/reports/round3-report.html")
                .read_text(encoding="utf-8")
                .replace("<td>2/12</td>", "<td>9/12</td>"),
                encoding="utf-8",
            ),
        ),
        (
            "m36_json_nondisc_mismatch",
            "json_calibration",
            lambda r: (r / "results/round_3/checking18.json").write_text(
                (r / "results/round_3/checking18.json")
                .read_text(encoding="utf-8")
                .replace(
                    '"non_discriminating_convictions": 0',
                    '"non_discriminating_convictions": 3',
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m37_relative_report_path_sync",
            "report_json_sync",
            lambda r: (r / "docs/reports/round3-report.html").write_text(
                (r / "docs/reports/round3-report.html")
                .read_text(encoding="utf-8")
                .replace("<td>3/3</td>", "<td>1/3</td>"),
                encoding="utf-8",
            ),
        ),
        (
            "m38_opaque_receipts_mismatch",
            "json_opaque_receipts",
            lambda r: (r / "results/round_3/checking18.json").write_text(
                (r / "results/round_3/checking18.json")
                .read_text(encoding="utf-8")
                .replace(
                    '"opaque_broker_receipts_verified": 2',
                    '"opaque_broker_receipts_verified": 99',
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m39_cross_vendor_blindness_drift",
            "cross_vendor_sync",
            lambda r: (r / "results/round_3/cross_vendor/cross_vendor_blindness.json").write_text(
                (r / "results/round_3/cross_vendor/cross_vendor_blindness.json")
                .read_text(encoding="utf-8")
                .replace('"cohens_kappa": 0.0', '"cohens_kappa": 0.99'),
                encoding="utf-8",
            ),
        ),
    ]

    refused = 0
    for name, expected_id, mutate_fn in mutations:
        with tempfile.TemporaryDirectory(prefix=f"bt_vtest_{name}_") as td:
            root = Path(td)
            _build_clean_synthetic_workspace(root)
            mutate_fn(root)
            got = verify_all(
                root=root,
                results_dir=Path("results/round_3"),
                cross_vendor_dir=Path("results/round_3/cross_vendor"),
                report_path=Path("docs/reports/round3-report.html"),
            )
            ids = {f.check_id for f in got}
            if expected_id not in ids:
                print(f"SELF_TEST_FAIL [{name}]: expected {expected_id!r}, got {sorted(ids)}")
                return 1
            refused += 1

    # m40: verify zero-touch byte-identical generator parity (clean pass + 1-byte drift refusal)
    gen_script = REPO_ROOT / "tools" / "generate_round_scorecard.py"
    spec = importlib.util.spec_from_file_location("_bt_gen_self", gen_script)
    assert spec is not None and spec.loader is not None
    gen_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen_mod)
    with tempfile.TemporaryDirectory(prefix="bt_vtest_m40_generator_") as td:
        root = Path(td)
        _build_clean_synthetic_workspace(root)
        scores_doc = {
            "active_round": "Round 3",
            "date": "2026-12-14",
            "version_tag": "v0.5.0",
            "release_status": "test",
            "previous_composite": 8.0,
            "checking_looks_spent": "4 / 8",
            "verifier_summary": "40/40 self-test refused",
            "dimensions": [
                {
                    "id": i,
                    "short_label": f"D{i:02d}",
                    "name": f"Dim {i}",
                    "pillar": "isolation_and_speed",
                    "seat": "Seat 1",
                    "round0_score": 5.0,
                    "prev_score": 8.0,
                    "score": 9.0 if i == 11 else 8.0,
                    "evidence": "Verified.",
                }
                for i in range(1, 13)
            ],
            "rivals": [
                {"id": rid, "label": rid, "scores": [8.0] * 7}
                for rid in sorted(EXPECTED_RIVALS)
            ],
            "history": [
                {
                    "round": "Round 3",
                    "date": "2026-12-14",
                    "commit": "abc1234",
                    "looks": "C03",
                    "composite": 8.08,
                    "bands": "0/0/12/1",
                    "milestone": "Clean",
                    "active": True,
                }
            ],
            "report_highlights": ["Verified."],
        }
        (root / "protocol" / "round_scores.json").write_text(
            json.dumps(scores_doc, indent=2), encoding="utf-8"
        )
        chk_p = root / "results" / "round_3" / "checking18.json"
        bld_p = root / "results" / "round_3" / "building6.json"
        xv_chk_p = root / "results" / "round_3" / "cross_vendor" / "checking18_v2.json"
        xv_bl_p = root / "results" / "round_3" / "cross_vendor" / "cross_vendor_blindness.json"
        sc_p = root / "docs" / "scorecard" / "blindtrial-adversarial-scorecard.html"
        rep_p = root / "docs" / "reports" / "round3-report.html"
        rel_link = Path(os.path.relpath(rep_p.resolve(), sc_p.resolve().parent)).as_posix()
        sc_p.write_text(
            gen_mod.render_scorecard_html(
                scores_doc,
                json.loads(chk_p.read_text(encoding="utf-8")),
                gen_mod._sha256_prefix(chk_p),
                report_rel_link=rel_link,
            ),
            encoding="utf-8",
        )
        rep_p.write_text(
            gen_mod.render_publication_report_html(
                scores_doc,
                json.loads(chk_p.read_text(encoding="utf-8")),
                json.loads(bld_p.read_text(encoding="utf-8")),
                gen_mod._sha256_prefix(chk_p),
                gen_mod._sha256_prefix(bld_p),
                cross_vendor_checking=json.loads(xv_chk_p.read_text(encoding="utf-8")),
                cross_vendor_checking_sha=gen_mod._sha256_prefix(xv_chk_p),
                cross_vendor_blindness=json.loads(xv_bl_p.read_text(encoding="utf-8")),
            ),
            encoding="utf-8",
        )
        clean_gen = verify_all(
            root=root,
            results_dir=Path("results/round_3"),
            cross_vendor_dir=Path("results/round_3/cross_vendor"),
            report_path=Path("docs/reports/round3-report.html"),
        )
        if clean_gen:
            for f in clean_gen:
                print(f.format())
            print("SELF_TEST_FAIL [m40_clean]: generated workspace failed parity")
            return 1
        # Inject 1-character drift in generated Report HTML
        rep_p.write_text(rep_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
        got_m40 = verify_all(
            root=root,
            results_dir=Path("results/round_3"),
            cross_vendor_dir=Path("results/round_3/cross_vendor"),
            report_path=Path("docs/reports/round3-report.html"),
        )
        ids_m40 = {f.check_id for f in got_m40}
        if "generator_parity" not in ids_m40:
            print(f"SELF_TEST_FAIL [m40_generator_zero_touch_parity]: got {sorted(ids_m40)}")
            return 1
        refused += 1

    # m41..m44: post-freeze SCORED_ONCE custody, Freeze JSON sync, and Real-Papers report sync
    def _build_post_freeze_fixture(root: Path) -> None:
        _build_clean_synthetic_workspace(root)
        # Add second sealed file so mixed SEALED/SCORED_ONCE can be tested
        s2 = root / "holdout_sealed" / "s2"
        s2.mkdir(parents=True, exist_ok=True)
        (s2 / "run.py").write_text("print('ok2')\n", encoding="utf-8")
        h1 = _sha256_file(root / "holdout_sealed" / "s1" / "run.py")
        h2 = _sha256_file(s2 / "run.py")
        (root / "protocol" / "sealed_holdout_manifest.tsv").write_text(
            "relative_path\tsha256\tstatus\n"
            f"holdout_sealed/s1/run.py\t{h1}\tSCORED_ONCE\n"
            f"holdout_sealed/s2/run.py\t{h2}\tSCORED_ONCE\n",
            encoding="utf-8",
        )
        (root / "results" / "freeze").mkdir(parents=True, exist_ok=True)
        (root / "results" / "real_papers").mkdir(parents=True, exist_ok=True)

        def _mk_frz(provider: str, model: str, kill_b: bool) -> dict[str, Any]:
            st = "convict" if kill_b else "pass"
            k = 2 if kill_b else 1
            return {
                "bank_name": "sealed_12",
                "package_version": "0.5.0",
                "git_commit": "frz1234",
                "git_dirty": False,
                "isolation_mode": "strict_container",
                "actual_backend": "bwrap",
                "opaque_target": True,
                "opaque_broker_receipts_verified": k,
                "provider": provider,
                "model_name": model,
                "arms": [
                    {
                        "arm_name": "H08_blackbox_hunter",
                        "error_count": 0,
                        "non_discriminating_convictions": 0,
                        "total_input_tokens": 100,
                        "total_output_tokens": 20,
                        "total_turns": 2,
                        "sum_verdict_wall_seconds": 2.0,
                        "total_startup_seconds": 0.2,
                        "total_llm_seconds": 1.0,
                        "total_container_seconds": 0.6,
                        "total_discriminability_seconds": 0.2,
                        "calibration": {
                            "killed": k,
                            "total_faults": 2,
                            "clean_false_positives": 0,
                            "total_clean": 1,
                        },
                        "verdicts": [
                            {
                                "repo_name": "sf1",
                                "pair_name": "sf1",
                                "is_buggy": True,
                                "status": "convict",
                                "discriminates_clean_twin": True,
                                "target_invocations": 2,
                                "input_tokens": 50,
                                "output_tokens": 10,
                                "turns_used": 1,
                                "wall_seconds": 1.0,
                                "startup_seconds": 0.1,
                                "llm_seconds": 0.5,
                                "container_seconds": 0.3,
                                "discriminability_seconds": 0.1,
                            },
                            {
                                "repo_name": "sf2",
                                "pair_name": "sf2",
                                "is_buggy": True,
                                "status": st,
                                "discriminates_clean_twin": True if kill_b else None,
                                "target_invocations": 2,
                                "input_tokens": 30,
                                "output_tokens": 5,
                                "turns_used": 1,
                                "wall_seconds": 0.5,
                                "startup_seconds": 0.05,
                                "llm_seconds": 0.25,
                                "container_seconds": 0.15,
                                "discriminability_seconds": 0.05,
                            },
                            {
                                "repo_name": "sc1",
                                "pair_name": "sc1",
                                "is_buggy": False,
                                "status": "pass",
                                "discriminates_clean_twin": None,
                                "target_invocations": 2,
                                "input_tokens": 20,
                                "output_tokens": 5,
                                "turns_used": 0,
                                "wall_seconds": 0.5,
                                "startup_seconds": 0.05,
                                "llm_seconds": 0.25,
                                "container_seconds": 0.15,
                                "discriminability_seconds": 0.05,
                            },
                        ],
                    }
                ],
            }

        fc = _mk_frz("cli:codex", "codex-default", True)
        fg = _mk_frz("cli:agy", "gemini-4-low", False)
        (root / "results/freeze/sealed12_freeze_codex.json").write_text(
            json.dumps(fc, indent=2), encoding="utf-8"
        )
        (root / "results/freeze/sealed12_freeze_gemini4.json").write_text(
            json.dumps(fg, indent=2), encoding="utf-8"
        )
        (root / "results/freeze/cross_vendor_blindness_freeze.json").write_text(
            json.dumps(
                {
                    "bank_name": "sealed_12",
                    "vendor_a": "cli:codex:codex-default",
                    "vendor_b": "cli:agy:gemini-4-low",
                    "arms": {
                        "H08_blackbox_hunter": {
                            "total_faults": 2,
                            "vendor_a_kills": 2,
                            "vendor_b_kills": 1,
                            "joint_kills": 1,
                            "union_kills": 2,
                            "observed_agreement": 0.5,
                            "cohens_kappa": 0.0,
                        }
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        rp = _mk_frz("cli:codex", "codex-default", True)
        rp["bank_name"] = "real_papers_8"
        (root / "results/real_papers/real_papers8_codex.json").write_text(
            json.dumps(rp, indent=2), encoding="utf-8"
        )
        rp2 = _mk_frz("cli:agy", "gemini-4-low", True)
        rp2["bank_name"] = "real_papers_8"
        (root / "results/real_papers/real_papers8_gemini4.json").write_text(
            json.dumps(rp2, indent=2), encoding="utf-8"
        )
        (root / "results/real_papers/real_papers_summary.json").write_text(
            json.dumps(
                {
                    "bank_name": "real_papers_8",
                    "arm_totals": {
                        "codex": {
                            "H08_blackbox_hunter": {
                                "planted_kills": 2,
                                "planted_discriminating_kills": 2,
                                "planted_total": 2,
                                "wild_convictions": 0,
                                "wild_passes": 1,
                                "wild_total": 1,
                                "error_count": 0,
                                "wall_seconds": 2.0,
                                "input_tokens": 100,
                            }
                        },
                        "gemini4": {
                            "H08_blackbox_hunter": {
                                "planted_kills": 2,
                                "planted_discriminating_kills": 2,
                                "planted_total": 2,
                                "wild_convictions": 0,
                                "wild_passes": 1,
                                "wild_total": 1,
                                "error_count": 0,
                                "wall_seconds": 2.0,
                                "input_tokens": 100,
                            }
                        },
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        led = root / "protocol" / "look_ledger.tsv"
        led.write_text(
            led.read_text(encoding="utf-8")
            + "F01_codex\t2026-12-14\tfreeze\tsealed_12\tblind\tfrz1234\t"
            "results/freeze/sealed12_freeze_codex.json\tpred\tobs\n"
            + "F01_gemini4\t2026-12-14\tfreeze\tsealed_12\tblind\tfrz1234\t"
            "results/freeze/sealed12_freeze_gemini4.json\tpred\tobs\n"
            + "RP01_codex\t2026-12-14\treal\treal_papers_8\tblind\tfrz1234\t"
            "results/real_papers/real_papers8_codex.json\tpred\tobs\n",
            encoding="utf-8",
        )
        st = root / "STATUS.md"
        st.write_text(
            st.read_text(encoding="utf-8")
            + "\n| `H08_blackbox_hunter` | 2/2 | 0/1 | 1/2 | 0/1 |\n",
            encoding="utf-8",
        )
        rep = root / "docs" / "reports" / "round3-report.html"
        rep.write_text(
            rep.read_text(encoding="utf-8").replace(
                "</body>",
                "<p>H08_blackbox_hunter 2/2 0/1</p><p>H08_blackbox_hunter 1/2 0/1</p></body>",
            ),
            encoding="utf-8",
        )

    with tempfile.TemporaryDirectory(prefix="bt_vtest_freeze_clean_") as td:
        root = Path(td)
        _build_post_freeze_fixture(root)
        clean_frz = verify_all(
            root=root,
            results_dir=Path("results/round_3"),
            cross_vendor_dir=Path("results/round_3/cross_vendor"),
            freeze_dir=Path("results/freeze"),
            real_papers_dir=Path("results/real_papers"),
            report_path=Path("docs/reports/round3-report.html"),
        )
        if clean_frz:
            for f in clean_frz:
                print(f.format())
            print("SELF_TEST_FAIL: clean post-freeze fixture failed")
            return 1

    freeze_mutations: list[tuple[str, str, Any]] = [
        (
            "m41_mixed_manifest_status",
            "sealed_custody",
            lambda r: (r / "protocol/sealed_holdout_manifest.tsv").write_text(
                (r / "protocol/sealed_holdout_manifest.tsv")
                .read_text(encoding="utf-8")
                .replace("SCORED_ONCE", "SEALED", 1),
                encoding="utf-8",
            ),
        ),
        (
            "m42_freeze_second_commit_or_sighted",
            "freeze_custody",
            lambda r: (r / "protocol/look_ledger.tsv").write_text(
                (r / "protocol/look_ledger.tsv")
                .read_text(encoding="utf-8")
                .replace(
                    "F01_gemini4\t2026-12-14\tfreeze\tsealed_12\tblind\tfrz1234",
                    "F01_gemini4\t2026-12-14\tfreeze\tsealed_12\tblind\tfrz9999",
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m43_freeze_json_cal_err_or_receipts",
            "freeze_json_sync",
            lambda r: (r / "results/freeze/sealed12_freeze_codex.json").write_text(
                (r / "results/freeze/sealed12_freeze_codex.json")
                .read_text(encoding="utf-8")
                .replace(
                    '"opaque_broker_receipts_verified": 2',
                    '"opaque_broker_receipts_verified": 99',
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m44_real_papers_report_drift",
            "freeze_report_sync",
            lambda r: (r / "docs/reports/round3-report.html").write_text(
                (r / "docs/reports/round3-report.html")
                .read_text(encoding="utf-8")
                .replace("H08_blackbox_hunter 2/2 0/1", "H08_blackbox_hunter 0/2 0/1"),
                encoding="utf-8",
            ),
        ),
    ]
    for name, expected_id, mutate_fn in freeze_mutations:
        with tempfile.TemporaryDirectory(prefix=f"bt_vtest_{name}_") as td:
            root = Path(td)
            _build_post_freeze_fixture(root)
            mutate_fn(root)
            got = verify_all(
                root=root,
                results_dir=Path("results/round_3"),
                cross_vendor_dir=Path("results/round_3/cross_vendor"),
                freeze_dir=Path("results/freeze"),
                real_papers_dir=Path("results/real_papers"),
                report_path=Path("docs/reports/round3-report.html"),
            )
            ids = {f.check_id for f in got}
            if expected_id not in ids:
                print(f"SELF_TEST_FAIL [{name}]: expected {expected_id!r}, got {sorted(ids)}")
                return 1
            refused += 1

    total_muts = len(mutations) + 1 + len(freeze_mutations)
    print(f"SELF_TEST_OK refused={refused}/{total_muts} escapes=0")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BlindTrial deliverable verifier gate.")
    parser.add_argument("--self-test", action="store_true", help="Run 44-mutation self-test suite.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results" / "round_3",
        help="Path to harvested raw JSON directory.",
    )
    parser.add_argument(
        "--cross-vendor-dir",
        type=Path,
        default=None,
        help="Optional path to cross-vendor JSON directory.",
    )
    parser.add_argument(
        "--freeze-dir",
        type=Path,
        default=None,
        help="Optional path to single-shot sealed Freeze JSON directory.",
    )
    parser.add_argument(
        "--real-papers-dir",
        type=Path,
        default=None,
        help="Optional path to Track B real-paper replication JSON directory.",
    )
    parser.add_argument(
        "--report-html",
        type=Path,
        default=None,
        help="Optional path to generated round publication report HTML.",
    )
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    findings = verify_all(
        root=REPO_ROOT,
        results_dir=args.results_dir,
        cross_vendor_dir=args.cross_vendor_dir,
        freeze_dir=args.freeze_dir,
        real_papers_dir=args.real_papers_dir,
        report_path=args.report_html,
    )
    if findings:
        for f in findings:
            print(f.format())
        print(f"VERIFY_FAIL findings={len(findings)}")
        return 1
    print("VERIFY_OK findings=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
