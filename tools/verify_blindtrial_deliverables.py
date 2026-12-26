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
Includes `--self-test` proving the clean fixture passes and 82/82 planted fabrications fail.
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
ALLOWED_BANKS: frozenset[str] = frozenset(
    {
        "building_6",
        "checking_18",
        "real_papers_8",
        "real_papers_40",
        "real_papers_12_blind",
        "real_papers_12_r5",
        "real_papers_12_r6",
    }
)
ALLOWED_TAGS: frozenset[str] = frozenset({"blind", "sighted"})
REAL40_FAMILIES: frozenset[str] = frozenset(
    {"evaluation_shortcut", "conservation_or_scale", "data_leakage", "formula_or_lag"}
)
REAL12_R5_DOMAINS: frozenset[str] = frozenset(
    {"machine_learning", "econometrics", "agent_based_model"}
)
REAL12_R6_OSI_LICENSES: frozenset[str] = frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"})
SECRET_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    ("google_api_key", re.compile(r"\bAIzaSy[0-9A-Za-z_-]{30,}\b")),
    ("github_classic_pat", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("github_fine_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)
PERSONAL_PATH_RE = re.compile(r"(?:/home/" + r"matzua/|/Users/" + r"matzua/)")
GIVEAWAY_TOKENS_V09: tuple[str, ...] = (
    "silent bug",
    "planted bug",
    "injected fault",
    "# box clipping omitted",
    "# leaked tail bin",
    "if false and",
)
FROZEN_REAL12_R5_WHITEBOX_CAVEAT_SLUGS: frozenset[str] = frozenset(
    {"r5a02_llamea_erads", "r5a06_eoh_bponline", "r5h02_statsmodels_hp"}
)
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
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


def _git_blob_sha1(raw: bytes) -> str:
    header = f"blob {len(raw)}\0".encode("ascii")
    return hashlib.sha1(header + raw).hexdigest()


_NON_FINITE_STRING_TOKENS: frozenset[str] = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)


def _parse_finite_float(raw: Any) -> float | None:
    """Parse an HTML/text numeric attribute into a strictly finite float, or None."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(str(raw).strip())
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _json_finite_float(raw: Any) -> float | None:
    """Validate a JSON numeric field as a real int/float (never bool/str) and finite."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def _check_finite_recursive(
    obj: Any, path_str: str, filename: str, findings: list[Finding]
) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            findings.append(
                Finding("json_non_finite", filename, 0, f"Non-finite float at {path_str}: {obj!r}")
            )
    elif isinstance(obj, str):
        if obj.strip().lower() in _NON_FINITE_STRING_TOKENS:
            findings.append(
                Finding(
                    "json_non_finite",
                    filename,
                    0,
                    f"Non-finite numeric string at {path_str}: {obj!r}",
                )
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
        if (
            len(rel_parts) >= 3
            and rel_parts[0]
            in {
                "benchmarks_real",
                "benchmarks_real40",
                "benchmarks_real12_blind",
                "benchmarks_real12_r5",
            }
            and rel_parts[2] in {"upstream", "wild", "planted_fault"}
        ):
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
    catalogue_path: Path,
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
    if catalogue_path.is_file() and tag and tag not in catalogue_path.read_text(encoding="utf-8"):
        findings.append(
            Finding(
                "version_sync",
                catalogue_path.relative_to(root).as_posix(),
                0,
                f"Expansion Catalogue HTML missing active version {tag}",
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
    comp_v = _parse_finite_float(comp_s)
    if comp_v is None or abs(comp_v - mean_12) > 0.015:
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
        if not math.isfinite(printed_mean) or abs(calc - printed_mean) > 0.015:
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
    scorecard_path: Path | None = None,
    report_path: Path | None = None,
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
            if bank in {"real_papers_8", "real_papers_12_r6"} and tag != "blind":
                findings.append(
                    Finding(
                        "look_budget",
                        "protocol/look_ledger.tsv",
                        idx,
                        f"First-look {bank} must be tagged blind, got {tag!r}",
                    )
                )
            if bank == "real_papers_12_r5":
                if art.startswith("results/v09/real_papers_12_r5/") and tag != "blind":
                    findings.append(
                        Finding(
                            "look_budget",
                            "protocol/look_ledger.tsv",
                            idx,
                            f"First-look {bank} must be tagged blind, got {tag!r}",
                        )
                    )
                elif art.startswith("results/v10/real_papers_12_r5/") and tag != "sighted":
                    findings.append(
                        Finding(
                            "look_budget",
                            "protocol/look_ledger.tsv",
                            idx,
                            f"Re-run {bank} ({art}) must be tagged sighted, got {tag!r}",
                        )
                    )
            if bank == "real_papers_12_blind":
                if art.startswith("results/v08/real_papers_12_blind/") and tag != "blind":
                    findings.append(
                        Finding(
                            "look_budget",
                            "protocol/look_ledger.tsv",
                            idx,
                            f"First-look {bank} must be tagged blind, got {tag!r}",
                        )
                    )
                elif art.startswith("results/v09/real_papers_12_blind/") and tag != "sighted":
                    findings.append(
                        Finding(
                            "look_budget",
                            "protocol/look_ledger.tsv",
                            idx,
                            f"Re-run {bank} ({art}) must be tagged sighted, got {tag!r}",
                        )
                    )
            if bank == "real_papers_40":
                if art.startswith("results/real_papers_40/") and tag != "blind":
                    findings.append(
                        Finding(
                            "look_budget",
                            "protocol/look_ledger.tsv",
                            idx,
                            f"First-look {bank} must be tagged blind, got {tag!r}",
                        )
                    )
                elif (
                    art.startswith("results/v08/real_papers_40/")
                    or art.startswith("results/v09/real_papers_40/")
                    or art.startswith("results/v10/real_papers_40/")
                ) and tag != "sighted":
                    findings.append(
                        Finding(
                            "look_budget",
                            "protocol/look_ledger.tsv",
                            idx,
                            f"Re-run {bank} ({art}) must be tagged sighted, got {tag!r}",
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
    if manifest_status_mode == "SCORED_ONCE":
        for html_p in (scorecard_path, report_path):
            if html_p is not None and html_p.is_file():
                htxt = html_p.read_text(encoding="utf-8")
                rel_h = (
                    html_p.relative_to(root).as_posix()
                    if html_p.is_relative_to(root)
                    else html_p.name
                )
                if re.search(r"24/24\s+SEALED\b", htxt, re.IGNORECASE) or "SCORED_ONCE" not in htxt:
                    findings.append(
                        Finding(
                            "scorecard_custody",
                            rel_h,
                            0,
                            f"{rel_h} contradicts SCORED_ONCE holdout manifest "
                            "(found stale 24/24 SEALED or missing SCORED_ONCE)",
                        )
                    )
    return ledger_by_artifact


def _kappa_row_pattern(
    arm_name: str, kappa_str: str, valid_kappa_str: str | None = None
) -> re.Pattern[str]:
    base = rf"{re.escape(arm_name)}[^\n]*(?<![\d.-]){re.escape(kappa_str)}(?!\d)"
    if valid_kappa_str is not None:
        base += rf"[^\n]*(?<![\d.-]){re.escape(valid_kappa_str)}(?!\d)"
    return re.compile(base)


def _extract_v09_bank_section(doc_txt: str, doc_name: str, label: str) -> str:
    """Extract the dedicated v0.9.0 bank section so cross-bank numbers cannot mask drift."""
    is_html = doc_name.endswith(".html")
    if is_html:
        bounds = {
            "RP12R5": (r"<h3>8\.1\b", r"<h3>8\.2\b"),
            "RP12B_v09": (r"<h3>8\.2\b", r"<h3>8\.3\b"),
            "RP40_v09": (r"<h3>8\.3\b", r"<h3>8\.4\b"),
        }
    elif doc_name.endswith("STATUS.md"):
        bounds = {
            "RP12R5": (r"### 1\. Brand-New Unseen", r"\n### 2\."),
            "RP12B_v09": (r"### 2\. Sighted", r"\n### 3\."),
            "RP40_v09": (r"### 3\. Sighted", r"\n### 4\."),
        }
    else:
        bounds = {
            "RP12R5": (r"### 1\.1 Brand-New Unseen", r"\n### 1\.2 "),
            "RP12B_v09": (r"### 1\.2 Sighted", r"\n### 1\.3 "),
            "RP40_v09": (r"### 1\.3 Sighted", r"\n### 1\.4 "),
        }
    start_pat, end_pat = bounds[label]
    m_start = re.search(start_pat, doc_txt)
    if not m_start:
        return ""
    m_end = re.search(end_pat, doc_txt[m_start.end() :])
    if not m_end:
        return doc_txt[m_start.start() :]
    return doc_txt[m_start.start() : m_start.end() + m_end.start()]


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
                field_val = _json_finite_float(arm.get(field_name))
                if field_val is None or abs(computed - field_val) > 0.05:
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
                disc_val = _json_finite_float(arm["total_discriminability_seconds"])
                if disc_val is None or abs(sum_disc - disc_val) > 0.05:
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
                1 for v in verdicts if v.get("is_buggy") is False and v.get("status") == "convict"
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
            if "non_discriminating_convictions" not in arm or calc_nondisc != int(
                arm["non_discriminating_convictions"]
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
            obs_agree_v = _json_finite_float(rec.get("observed_agreement"))
            kappa_v = _json_finite_float(rec.get("cohens_kappa"))
            if (
                int(rec.get("union_kills", -1)) != len(ka | kb)
                or obs_agree_v is None
                or abs(obs_agree_v - round(p_o, 4)) > 1e-3
                or kappa_v is None
                or abs(kappa_v - round(kappa, 4)) > 1e-3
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
                        kfield = (
                            "pair_name"
                            if len({str(v.get("pair_name", "")) for v in va})
                            >= len({str(v.get("repo_name", "")) for v in va})
                            else "repo_name"
                        )
                        faults = sorted(
                            {str(v[kfield]) for v in va if v.get("is_buggy") is True}
                            & {str(v[kfield]) for v in vb if v.get("is_buggy") is True}
                        )
                        n = len(faults)
                        if n == 0:
                            continue
                        ka = {
                            str(v[kfield])
                            for v in va
                            if v.get("is_buggy") is True
                            and v.get("status") == "convict"
                            and v.get("discriminates_clean_twin") is not False
                        } & set(faults)
                        kb = {
                            str(v[kfield])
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


def _check_benchmarks_real40(
    root: Path,
    benchmarks_real40_dir: Path | None,
    findings: list[Finding],
) -> None:
    if benchmarks_real40_dir is None:
        return
    if not benchmarks_real40_dir.is_dir():
        findings.append(
            Finding(
                "real40_provenance",
                str(benchmarks_real40_dir),
                0,
                "Missing benchmarks_real40 directory",
            )
        )
        return

    prov_path = benchmarks_real40_dir / "PROVENANCE.json"
    man_path = benchmarks_real40_dir / "REAL40_MANIFEST.tsv"
    prov_rel = (
        prov_path.relative_to(root).as_posix() if prov_path.is_relative_to(root) else prov_path.name
    )
    man_rel = (
        man_path.relative_to(root).as_posix() if man_path.is_relative_to(root) else man_path.name
    )
    if not prov_path.is_file():
        findings.append(Finding("real40_provenance", prov_rel, 0, "Missing PROVENANCE.json"))
        return
    if not man_path.is_file():
        findings.append(Finding("real40_provenance", man_rel, 0, "Missing REAL40_MANIFEST.tsv"))
        return

    entries = json.loads(prov_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or len(entries) != 40:
        findings.append(
            Finding(
                "real40_provenance",
                prov_rel,
                0,
                f"Expected 40 entries in PROVENANCE.json, got "
                f"{len(entries) if isinstance(entries, list) else type(entries).__name__}",
            )
        )
        return

    with man_path.open("r", encoding="utf-8") as fh:
        man_rows = list(csv.DictReader(fh, delimiter="\t"))
    if len(man_rows) != 40:
        findings.append(
            Finding(
                "real40_provenance",
                man_rel,
                0,
                f"Expected 40 rows in REAL40_MANIFEST.tsv, got {len(man_rows)}",
            )
        )
        return

    prov_by_slug: dict[str, dict[str, Any]] = {}
    auth_counts = {"human": 0, "ai": 0}
    for e in entries:
        slug = str(e.get("slug", "")).strip()
        auth = str(e.get("authorship", "")).strip().lower()
        if not slug or slug in prov_by_slug:
            findings.append(
                Finding("real40_provenance", prov_rel, 0, f"Missing or duplicate slug {slug!r}")
            )
            continue
        prov_by_slug[slug] = e
        if auth in auth_counts:
            auth_counts[auth] += 1
        else:
            findings.append(
                Finding(
                    "real40_provenance", prov_rel, 0, f"Slug {slug}: invalid authorship {auth!r}"
                )
            )
        csha = str(e.get("commit_sha", "")).strip()
        if not HEX40_RE.match(csha):
            findings.append(
                Finding(
                    "real40_provenance",
                    prov_rel,
                    0,
                    f"Slug {slug}: commit_sha {csha!r} is not 40-hex",
                )
            )
        files = e.get("files") or []
        if not files:
            findings.append(
                Finding("real40_provenance", prov_rel, 0, f"Slug {slug}: empty files list")
            )
        for frec in files:
            lrel = str(frec.get("local_relpath", "")).strip()
            fpath = benchmarks_real40_dir / slug / lrel
            fdisp = fpath.relative_to(root).as_posix() if fpath.is_relative_to(root) else str(fpath)
            if not fpath.is_file():
                findings.append(
                    Finding(
                        "real40_provenance", fdisp, 0, f"Slug {slug}: missing upstream file {lrel}"
                    )
                )
                continue
            raw = fpath.read_bytes()
            if len(raw) != int(frec.get("bytes", -1)):
                findings.append(
                    Finding(
                        "real40_provenance",
                        fdisp,
                        0,
                        f"Slug {slug}: {lrel} bytes {len(raw)} != {frec.get('bytes')!r}",
                    )
                )
            calc_blob = _git_blob_sha1(raw)
            if calc_blob != str(frec.get("git_blob_sha", "")).strip():
                findings.append(
                    Finding(
                        "real40_provenance",
                        fdisp,
                        0,
                        f"Slug {slug}: {lrel} git_blob_sha {calc_blob} != "
                        f"{frec.get('git_blob_sha')!r}",
                    )
                )

        # 3-way verbatim LICENSE custody check (upstream / wild / planted_fault)
        lic_paths = [
            benchmarks_real40_dir / slug / sub / "LICENSE"
            for sub in ("upstream", "wild", "planted_fault")
        ]
        lic_hashes: list[str] = []
        for lp in lic_paths:
            ldisp = lp.relative_to(root).as_posix() if lp.is_relative_to(root) else str(lp)
            if not lp.is_file() or not lp.read_bytes().strip():
                findings.append(
                    Finding("real40_license_custody", ldisp, 0, f"Missing/empty LICENSE: {ldisp}")
                )
            else:
                lic_hashes.append(_sha256_file(lp))
        if len(lic_hashes) == 3 and len(set(lic_hashes)) != 1:
            findings.append(
                Finding(
                    "real40_license_custody",
                    f"benchmarks_real40/{slug}",
                    0,
                    f"Slug {slug}: 3-way LICENSE SHA-256 drift across upstream/wild/planted_fault",
                )
            )
        lic_label = str(e.get("license", ""))
        if "The AI Scientist Source Code License" in lic_label and lic_paths[0].is_file():
            up_txt = lic_paths[0].read_text(encoding="utf-8", errors="replace")
            if "The AI Scientist Source Code License" not in up_txt:
                findings.append(
                    Finding(
                        "real40_license_custody",
                        f"benchmarks_real40/{slug}/upstream/LICENSE",
                        0,
                        "Missing verbatim 'The AI Scientist Source Code License' header",
                    )
                )

    if auth_counts != {"human": 20, "ai": 20}:
        findings.append(
            Finding(
                "real40_provenance",
                prov_rel,
                0,
                f"Expected 20 human + 20 ai papers, got {auth_counts}",
            )
        )

    man_slugs: set[str] = set()
    cell_counts: dict[tuple[str, str], int] = {}
    for idx, row in enumerate(man_rows, start=2):
        slug = str(row.get("slug", "")).strip()
        auth = str(row.get("authorship", "")).strip().lower()
        fam = str(row.get("fault_family", "")).strip()
        ffile = str(row.get("fault_file", "")).strip()
        wsha = str(row.get("wild_sha256", "")).strip()
        fsha = str(row.get("fault_sha256", "")).strip()
        man_slugs.add(slug)
        if fam not in REAL40_FAMILIES:
            findings.append(
                Finding("real40_provenance", man_rel, idx, f"Unknown fault_family {fam!r}")
            )
        cell_counts[(auth, fam)] = cell_counts.get((auth, fam), 0) + 1
        if wsha == fsha:
            findings.append(
                Finding("real40_provenance", man_rel, idx, f"Slug {slug}: wild_sha256 == fault")
            )
        wf = benchmarks_real40_dir / slug / "wild" / ffile
        ff = benchmarks_real40_dir / slug / "planted_fault" / ffile
        if not wf.is_file() or _sha256_file(wf) != wsha:
            findings.append(
                Finding("real40_provenance", man_rel, idx, f"Slug {slug}: wild_sha256 mismatch")
            )
        if not ff.is_file() or _sha256_file(ff) != fsha:
            findings.append(
                Finding("real40_provenance", man_rel, idx, f"Slug {slug}: fault_sha256 mismatch")
            )

    if man_slugs != set(prov_by_slug.keys()):
        findings.append(
            Finding("real40_provenance", man_rel, 0, "Manifest slug set != PROVENANCE slug set")
        )
    for auth in ("human", "ai"):
        for fam in sorted(REAL40_FAMILIES):
            got_n = cell_counts.get((auth, fam), 0)
            if got_n != 5:
                findings.append(
                    Finding(
                        "real40_provenance",
                        man_rel,
                        0,
                        f"Expected 5 papers in ({auth}, {fam}), got {got_n}",
                    )
                )


def _check_real_papers_40(
    root: Path,
    real_papers_40_dir: Path | None,
    status_path: Path,
    report_path: Path | None,
    expected_version: str,
    ledger_by_artifact: dict[str, dict[str, str]],
    findings: list[Finding],
) -> None:
    if real_papers_40_dir is None:
        return
    if not real_papers_40_dir.is_dir():
        findings.append(
            Finding(
                "real40_json_sync",
                str(real_papers_40_dir),
                0,
                "Missing real_papers_40 directory",
            )
        )
        return

    status_txt = status_path.read_text(encoding="utf-8") if status_path.is_file() else ""
    report_txt = (
        report_path.read_text(encoding="utf-8")
        if (report_path is not None and report_path.is_file())
        else ""
    )

    codex_path = real_papers_40_dir / "real_papers40_codex.json"
    gem_path = real_papers_40_dir / "real_papers40_gemini4.json"
    blind_path = real_papers_40_dir / "cross_vendor_blindness_real40.json"
    sum_path = real_papers_40_dir / "real_papers40_summary.json"

    runs: dict[str, dict[str, Any]] = {}
    for v_key, jf in (("codex", codex_path), ("gemini4", gem_path)):
        rel = jf.relative_to(root).as_posix() if jf.is_relative_to(root) else jf.name
        if not jf.is_file():
            findings.append(Finding("real40_json_sync", rel, 0, f"Missing {jf.name}"))
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        _check_finite_recursive(data, "$", rel, findings)
        runs[v_key] = data

        if rel not in ledger_by_artifact:
            findings.append(
                Finding("real40_json_sync", rel, 0, f"{rel} missing from protocol/look_ledger.tsv")
            )
        else:
            lrow = ledger_by_artifact[rel]
            if str(lrow.get("bank", "")).strip() != "real_papers_40":
                findings.append(
                    Finding(
                        "real40_json_sync",
                        rel,
                        0,
                        f"Ledger bank != real_papers_40 ({lrow.get('bank')!r})",
                    )
                )
            if str(lrow.get("tag", "")).strip() != "blind":
                findings.append(
                    Finding(
                        "real40_json_sync",
                        rel,
                        0,
                        f"Ledger tag != blind ({lrow.get('tag')!r})",
                    )
                )
            lcm = str(lrow.get("git_commit", "")).strip()
            jcm = str(data.get("git_commit", "")).strip()
            if lcm and jcm and lcm != jcm:
                findings.append(
                    Finding(
                        "real40_json_sync", rel, 0, f"Ledger git_commit {lcm!r} != JSON {jcm!r}"
                    )
                )

        if data.get("bank_name") != "real_papers_40":
            findings.append(
                Finding(
                    "real40_json_sync",
                    rel,
                    0,
                    f"Expected bank_name='real_papers_40', got {data.get('bank_name')!r}",
                )
            )
        if data.get("git_dirty") is not False:
            findings.append(Finding("real40_json_sync", rel, 0, "Expected git_dirty=false"))
        if expected_version and data.get("package_version") != expected_version:
            findings.append(
                Finding(
                    "real40_json_sync",
                    rel,
                    0,
                    f"package_version {data.get('package_version')!r} != {expected_version!r}",
                )
            )
        if data.get("isolation_mode") != "strict_container" or data.get("actual_backend") not in {
            "bwrap",
            "docker",
        }:
            findings.append(
                Finding("real40_json_sync", rel, 0, "Expected strict_container + bwrap/docker")
            )
        if data.get("opaque_target") is not True:
            findings.append(Finding("real40_json_sync", rel, 0, "Expected opaque_target=true"))
        if int(data.get("total_pairs", -1)) != 40 or int(data.get("total_pipelines", -1)) != 80:
            findings.append(
                Finding(
                    "real40_json_sync",
                    rel,
                    0,
                    f"Expected total_pairs=40/total_pipelines=80, got "
                    f"{data.get('total_pairs')}/{data.get('total_pipelines')}",
                )
            )

        arms = data.get("arms", [])
        if not arms:
            findings.append(Finding("real40_json_sync", rel, 0, "Empty arms list"))
        calc_rec = sum(
            1
            for arm_i in arms
            if str(arm_i.get("arm_name", "")) != "baseline_llm_judge"
            for v_i in arm_i.get("verdicts", [])
            if v_i.get("status") == "convict" and int(v_i.get("target_invocations") or 0) >= 1
        )
        if calc_rec != int(data.get("opaque_broker_receipts_verified", -1)):
            findings.append(
                Finding(
                    "real40_json_sync",
                    rel,
                    0,
                    f"opaque_broker_receipts_verified={data.get('opaque_broker_receipts_verified')}"
                    f" != computed {calc_rec}",
                )
            )
        comp_mat = data.get("complementarity_matrix")
        for arm in arms:
            an = str(arm.get("arm_name", ""))
            verdicts = arm.get("verdicts", [])
            err_n = int(arm.get("error_count", -1))
            cal = arm.get("calibration")
            if (cal is None) != (err_n > 0):
                findings.append(
                    Finding(
                        "real40_json_sync",
                        rel,
                        0,
                        f"Arm {an}: fail-loud violated "
                        f"(calibration is None={cal is None}, error_count={err_n})",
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
                    Finding("real40_json_sync", rel, 0, f"Arm {an}: token/turn sum mismatch")
                )
            for fname, computed in (
                ("sum_verdict_wall_seconds", sum_wall),
                ("total_startup_seconds", sum_start),
                ("total_llm_seconds", sum_llm),
                ("total_container_seconds", sum_ctr),
                ("total_discriminability_seconds", sum_disc),
            ):
                if fname not in arm or abs(computed - float(arm[fname])) > 0.05:
                    findings.append(
                        Finding("real40_json_sync", rel, 0, f"Arm {an}: {fname} sum mismatch")
                    )
            calc_disc = sum(
                1
                for v in verdicts
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is not False
            )
            calc_fp = sum(
                1 for v in verdicts if v.get("is_buggy") is False and v.get("status") == "convict"
            )
            calc_nondisc = sum(
                1
                for v in verdicts
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is False
            )
            if calc_nondisc != int(arm.get("non_discriminating_convictions", -1)):
                findings.append(
                    Finding(
                        "real40_json_sync",
                        rel,
                        0,
                        f"Arm {an}: nondisc {calc_nondisc} != "
                        f"{arm.get('non_discriminating_convictions')!r}",
                    )
                )
            if cal is not None and (
                calc_disc != int(cal.get("killed", -1))
                or calc_fp != int(cal.get("clean_false_positives", -1))
            ):
                findings.append(
                    Finding(
                        "real40_json_sync",
                        rel,
                        0,
                        f"Arm {an}: calibration ({cal.get('killed')}, "
                        f"{cal.get('clean_false_positives')}) != ({calc_disc}, {calc_fp})",
                    )
                )
            if isinstance(comp_mat, dict) and an in comp_mat:
                csum = sum(int(x) for x in comp_mat[an].values())
                if csum != calc_disc:
                    findings.append(
                        Finding(
                            "real40_json_sync",
                            rel,
                            0,
                            f"Arm {an}: complementarity sum {csum} != {calc_disc}",
                        )
                    )

    if "codex" not in runs or "gemini4" not in runs:
        return

    arms_a = {str(a["arm_name"]): a for a in runs["codex"].get("arms", [])}
    arms_b = {str(a["arm_name"]): a for a in runs["gemini4"].get("arms", [])}

    # Check C1: pair_name-keyed cross_vendor_blindness_real40.json
    rel_b = (
        blind_path.relative_to(root).as_posix()
        if blind_path.is_relative_to(root)
        else blind_path.name
    )
    if not blind_path.is_file():
        findings.append(
            Finding("real40_summary_sync", rel_b, 0, "Missing cross_vendor_blindness_real40.json")
        )
    else:
        bdoc = json.loads(blind_path.read_text(encoding="utf-8"))
        _check_finite_recursive(bdoc, "$", rel_b, findings)
        for an, rec in (bdoc.get("arms") or {}).items():
            if an not in arms_a or an not in arms_b:
                findings.append(
                    Finding("real40_summary_sync", rel_b, 0, f"Unknown arm {an!r} in blindness")
                )
                continue
            va = arms_a[an].get("verdicts", [])
            vb = arms_b[an].get("verdicts", [])
            faults = sorted(
                {str(v["pair_name"]) for v in va if v.get("is_buggy") is True}
                & {str(v["pair_name"]) for v in vb if v.get("is_buggy") is True}
            )
            n = len(faults)
            if n == 0:
                continue
            fset = set(faults)
            ka = {
                str(v["pair_name"])
                for v in va
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is not False
            } & fset
            kb = {
                str(v["pair_name"])
                for v in vb
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is not False
            } & fset
            err_a = sorted(
                {
                    str(v["pair_name"])
                    for v in va
                    if v.get("is_buggy") is True and v.get("status") == "error"
                }
                & fset
            )
            err_b = sorted(
                {
                    str(v["pair_name"])
                    for v in vb
                    if v.get("is_buggy") is True and v.get("status") == "error"
                }
                & fset
            )
            n11 = len(ka & kb)
            n10 = len(ka - kb)
            n01 = len(kb - ka)
            n00 = len(fset - (ka | kb))
            p_o = (n11 + n00) / n
            p_a = (n11 + n10) / n
            p_b = (n11 + n01) / n
            p_e = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
            kappa = 1.0 if abs(1.0 - p_e) < 1e-12 else (p_o - p_e) / (1.0 - p_e)

            valid_set = fset - set(err_a) - set(err_b)
            vn = len(valid_set)
            if vn > 0:
                vka = ka & valid_set
                vkb = kb & valid_set
                vn11 = len(vka & vkb)
                vn10 = len(vka - vkb)
                vn01 = len(vkb - vka)
                vn00 = len(valid_set - (vka | vkb))
                vp_o = (vn11 + vn00) / vn
                vp_a = (vn11 + vn10) / vn
                vp_b = (vn11 + vn01) / vn
                vp_e = vp_a * vp_b + (1.0 - vp_a) * (1.0 - vp_b)
                vkappa = 1.0 if abs(1.0 - vp_e) < 1e-12 else (vp_o - vp_e) / (1.0 - vp_e)
            else:
                vkappa = 1.0

            if (
                int(rec.get("total_faults", -1)) != n
                or int(rec.get("vendor_a_kills", -1)) != len(ka)
                or int(rec.get("vendor_b_kills", -1)) != len(kb)
                or int(rec.get("joint_kills", -1)) != n11
                or int(rec.get("union_kills", -1)) != len(ka | kb)
                or abs(float(rec.get("observed_agreement", -9.0)) - round(p_o, 4)) > 1e-3
                or abs(float(rec.get("cohens_kappa", -9.0)) - round(kappa, 4)) > 1e-3
                or ("valid_fault_count" in rec and int(rec["valid_fault_count"]) != vn)
                or (
                    "cohens_kappa_valid_only" in rec
                    and abs(float(rec["cohens_kappa_valid_only"]) - round(vkappa, 4)) > 1e-3
                )
                or (
                    "vendor_a_error_faults" in rec and sorted(rec["vendor_a_error_faults"]) != err_a
                )
                or (
                    "vendor_b_error_faults" in rec and sorted(rec["vendor_b_error_faults"]) != err_b
                )
            ):
                findings.append(
                    Finding(
                        "real40_summary_sync",
                        rel_b,
                        0,
                        f"Arm {an}: pair_name blindness mismatch "
                        f"(expected union={len(ka | kb)}, agree={p_o:.4f}, kappa={kappa:.4f}, "
                        f"valid_kappa={vkappa:.4f})",
                    )
                )

    # Check C2: real_papers40_summary.json forensic partition, raw union, clean-33, and Check D
    rel_s = (
        sum_path.relative_to(root).as_posix() if sum_path.is_relative_to(root) else sum_path.name
    )
    if not sum_path.is_file():
        findings.append(
            Finding("real40_summary_sync", rel_s, 0, "Missing real_papers40_summary.json")
        )
        return
    sdoc = json.loads(sum_path.read_text(encoding="utf-8"))
    _check_finite_recursive(sdoc, "$", rel_s, findings)

    forensic = sdoc.get("forensic") or {}
    cwb = forensic.get("confirmed_wild_bugs") or {}
    quirks = forensic.get("quirk_or_spec_nuance") or {}
    clean_n = int(forensic.get("truly_clean_count", -1))
    cwb_tot = int(forensic.get("confirmed_wild_bugs_total", -1))
    cwb_h = int(forensic.get("confirmed_wild_bugs_human", -1))
    cwb_a = int(forensic.get("confirmed_wild_bugs_ai", -1))
    calc_h = sum(1 for v in cwb.values() if str(v.get("authorship", "")).lower() == "human")
    calc_a = sum(1 for v in cwb.values() if str(v.get("authorship", "")).lower() == "ai")
    if (
        cwb_tot != len(cwb)
        or cwb_h != calc_h
        or cwb_a != calc_a
        or not set(cwb.keys()).isdisjoint(set(quirks.keys()))
        or (cwb_tot + len(quirks) + clean_n) != 40
    ):
        findings.append(
            Finding(
                "real40_summary_sync",
                rel_s,
                0,
                f"Forensic partition invalid: wild={cwb_tot} ({cwb_h}H+{cwb_a}A), "
                f"quirks={len(quirks)}, truly_clean={clean_n} (must sum to 40)",
            )
        )

    # Derive all 40 slugs from first arm of codex run
    first_arm = next(iter(arms_a.values()))
    all_slugs = {str(v["pair_name"]) for v in first_arm.get("verdicts", []) if v.get("is_buggy")}
    clean_slugs = all_slugs - set(cwb.keys()) - set(quirks.keys())
    if len(clean_slugs) != clean_n:
        findings.append(
            Finding(
                "real40_summary_sync",
                rel_s,
                0,
                f"Computed truly clean slug count {len(clean_slugs)} != {clean_n}",
            )
        )

    for an, raw_rec in (sdoc.get("cross_vendor_raw") or {}).items():
        if an not in arms_a or an not in arms_b:
            continue
        ra = {
            str(v["pair_name"])
            for v in arms_a[an].get("verdicts", [])
            if v.get("is_buggy") is True and v.get("status") == "convict"
        }
        rb = {
            str(v["pair_name"])
            for v in arms_b[an].get("verdicts", [])
            if v.get("is_buggy") is True and v.get("status") == "convict"
        }
        if (
            int(raw_rec.get("codex_raw", -1)) != len(ra)
            or int(raw_rec.get("gemini4_raw", -1)) != len(rb)
            or int(raw_rec.get("both_raw", -1)) != len(ra & rb)
            or int(raw_rec.get("union_raw", -1)) != len(ra | rb)
        ):
            findings.append(
                Finding(
                    "real40_summary_sync",
                    rel_s,
                    0,
                    f"cross_vendor_raw mismatch on {an}: expected "
                    f"({len(ra)}, {len(rb)}, both={len(ra & rb)}, union={len(ra | rb)})",
                )
            )

    on_clean = forensic.get("on_truly_clean_33") or {}
    vendors_blk = sdoc.get("vendors") or {}
    for v_key, arms_map in (("codex", arms_a), ("gemini4", arms_b)):
        v_rec = vendors_blk.get(v_key) or {}
        if int(v_rec.get("opaque_broker_receipts_verified", -1)) != int(
            runs[v_key].get("opaque_broker_receipts_verified", -2)
        ):
            findings.append(
                Finding(
                    "real40_summary_sync",
                    rel_s,
                    0,
                    f"vendors.{v_key}.opaque_broker_receipts_verified mismatch",
                )
            )
        for an, arec in (v_rec.get("arms") or {}).items():
            arm = arms_map.get(an)
            if arm is None:
                continue
            verdicts = arm.get("verdicts", [])
            p_raw = sum(
                1 for v in verdicts if v.get("is_buggy") is True and v.get("status") == "convict"
            )
            p_disc = sum(
                1
                for v in verdicts
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is not False
            )
            w_conv = sum(
                1 for v in verdicts if v.get("is_buggy") is False and v.get("status") == "convict"
            )
            if (
                int(arec.get("planted_disc", -1)) != p_disc
                or int(arec.get("planted_raw", -1)) != p_raw
                or int(arec.get("wild_convictions", -1)) != w_conv
                or int(arec.get("error_count", -1)) != int(arm.get("error_count", -2))
            ):
                findings.append(
                    Finding(
                        "real40_summary_sync",
                        rel_s,
                        0,
                        f"vendors.{v_key}.arms.{an} totals mismatch",
                    )
                )
            c_rec = (on_clean.get(v_key) or {}).get(an)
            if c_rec is not None:
                c_disc = sum(
                    1
                    for v in verdicts
                    if str(v.get("pair_name")) in clean_slugs
                    and v.get("is_buggy") is True
                    and v.get("status") == "convict"
                    and v.get("discriminates_clean_twin") is not False
                )
                c_raw = sum(
                    1
                    for v in verdicts
                    if str(v.get("pair_name")) in clean_slugs
                    and v.get("is_buggy") is True
                    and v.get("status") == "convict"
                )
                c_fp = sum(
                    1
                    for v in verdicts
                    if str(v.get("pair_name")) in clean_slugs
                    and v.get("is_buggy") is False
                    and v.get("status") == "convict"
                )
                if (
                    int(c_rec.get("planted_disc", -1)) != c_disc
                    or int(c_rec.get("planted_raw", -1)) != c_raw
                    or int(c_rec.get("clean_fp", -1)) != c_fp
                    or int(c_rec.get("total", -1)) != len(clean_slugs)
                ):
                    findings.append(
                        Finding(
                            "real40_summary_sync",
                            rel_s,
                            0,
                            f"on_truly_clean_33.{v_key}.{an} mismatch: expected "
                            f"disc={c_disc} raw={c_raw} fp={c_fp} total={len(clean_slugs)}",
                        )
                    )
                # Check D: STATUS.md and v0.7.0 Report HTML digit-bounded ratio sync
                if an in {"H08_blackbox_hunter", "H10_whitebox_hunter"}:
                    unfilt_pat = _ratio_row_pattern(an, f"{p_disc}/40", f"{p_raw}/40")
                    clean_pat = _ratio_row_pattern(
                        an, f"{c_disc}/{len(clean_slugs)}", f"{c_fp}/{len(clean_slugs)}"
                    )
                    if not unfilt_pat.search(status_txt) or not clean_pat.search(status_txt):
                        findings.append(
                            Finding(
                                "real40_report_sync",
                                "STATUS.md",
                                0,
                                f"STATUS.md missing real_papers_40 {v_key} {an} ratios "
                                f"({p_disc}/40, {p_raw}/40; clean {c_disc}/{len(clean_slugs)}, "
                                f"FP {c_fp}/{len(clean_slugs)})",
                            )
                        )
                    if report_path is not None and (
                        not unfilt_pat.search(report_txt) or not clean_pat.search(report_txt)
                    ):
                        findings.append(
                            Finding(
                                "real40_report_sync",
                                report_path.relative_to(root).as_posix(),
                                0,
                                f"Report HTML missing real_papers_40 {v_key} {an} ratios "
                                f"({p_disc}/40, {p_raw}/40; clean {c_disc}/{len(clean_slugs)}, "
                                f"FP {c_fp}/{len(clean_slugs)})",
                            )
                        )


def _check_benchmarks_real12_blind(
    root: Path,
    br12_dir: Path | None,
    br40_dir: Path | None,
    findings: list[Finding],
) -> None:
    if br12_dir is None:
        return
    if not br12_dir.is_dir():
        findings.append(
            Finding(
                "real12_blind_provenance",
                br12_dir.name,
                0,
                f"Missing benchmarks_real12_blind dir: {br12_dir}",
            )
        )
        return
    prov_path = br12_dir / "PROVENANCE.json"
    man_path = br12_dir / "REAL12_MANIFEST.tsv"
    if not prov_path.is_file() or not man_path.is_file():
        findings.append(
            Finding(
                "real12_blind_provenance",
                br12_dir.name,
                0,
                "Missing PROVENANCE.json or REAL12_MANIFEST.tsv",
            )
        )
        return
    rel_prov = (
        prov_path.relative_to(root).as_posix() if prov_path.is_relative_to(root) else prov_path.name
    )
    rel_man = (
        man_path.relative_to(root).as_posix() if man_path.is_relative_to(root) else man_path.name
    )
    prov_entries = json.loads(prov_path.read_text(encoding="utf-8"))
    if not isinstance(prov_entries, list) or len(prov_entries) != 12:
        got_desc = (
            str(len(prov_entries))
            if isinstance(prov_entries, list)
            else type(prov_entries).__name__
        )
        findings.append(
            Finding(
                "real12_blind_provenance",
                rel_prov,
                0,
                f"Expected 12 provenance entries, got {got_desc}",
            )
        )
        return
    prov_slugs: set[str] = set()
    prov_repos: set[str] = set()
    prov_urls: set[str] = set()
    auth_counts: dict[str, int] = {}
    for e in prov_entries:
        slug = str(e.get("slug", ""))
        if not slug or slug in prov_slugs:
            findings.append(
                Finding("real12_blind_provenance", rel_prov, 0, f"Duplicate/empty slug {slug!r}")
            )
            continue
        prov_slugs.add(slug)
        prov_repos.add(str(e.get("repo", "")).lower())
        prov_urls.add(str(e.get("url", "")).lower())
        auth = str(e.get("authorship", ""))
        auth_counts[auth] = auth_counts.get(auth, 0) + 1
        sha = str(e.get("commit_sha", ""))
        if not HEX40_RE.match(sha):
            findings.append(
                Finding(
                    "real12_blind_provenance",
                    rel_prov,
                    0,
                    f"{slug}: invalid 40-hex commit_sha {sha!r}",
                )
            )
        files = e.get("files") or []
        if not files:
            findings.append(
                Finding("real12_blind_provenance", rel_prov, 0, f"{slug}: empty files list")
            )
        for fobj in files:
            fp = br12_dir / slug / str(fobj.get("local_relpath", ""))
            if not fp.is_file():
                findings.append(
                    Finding(
                        "real12_blind_provenance",
                        rel_prov,
                        0,
                        f"{slug}: missing upstream file {fp.name}",
                    )
                )
                continue
            raw = fp.read_bytes()
            if len(raw) != int(fobj.get("bytes", -1)) or _git_blob_sha1(raw) != str(
                fobj.get("git_blob_sha", "")
            ):
                findings.append(
                    Finding(
                        "real12_blind_provenance",
                        rel_prov,
                        0,
                        f"{slug}: upstream bytes/git_blob_sha mismatch on "
                        f"{fobj.get('local_relpath')}",
                    )
                )
        lic_u = br12_dir / slug / "upstream" / "LICENSE"
        lic_w = br12_dir / slug / "wild" / "LICENSE"
        lic_f = br12_dir / slug / "planted_fault" / "LICENSE"
        if not (lic_u.is_file() and lic_w.is_file() and lic_f.is_file()):
            findings.append(
                Finding(
                    "real12_blind_license_custody", rel_prov, 0, f"{slug}: missing 3-way LICENSE"
                )
            )
        else:
            hu, hw, hf = _sha256_file(lic_u), _sha256_file(lic_w), _sha256_file(lic_f)
            if not (hu == hw == hf):
                findings.append(
                    Finding(
                        "real12_blind_license_custody",
                        rel_prov,
                        0,
                        f"{slug}: 3-way LICENSE SHA-256 drift",
                    )
                )
    if auth_counts != {"human": 6, "ai": 6}:
        findings.append(
            Finding(
                "real12_blind_provenance",
                rel_prov,
                0,
                f"Expected 6 human + 6 ai, got {auth_counts}",
            )
        )
    with man_path.open("r", encoding="utf-8", newline="") as fh:
        mrows = list(csv.DictReader(fh, delimiter="\t"))
    if len(mrows) != 12:
        findings.append(
            Finding(
                "real12_blind_provenance",
                rel_man,
                0,
                f"Expected 12 manifest rows, got {len(mrows)}",
            )
        )
    fam_counts: dict[str, int] = {}
    for mr in mrows:
        slug = mr["slug"]
        fam = mr["fault_family"]
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
        ff = mr["fault_file"]
        wp = br12_dir / slug / "wild" / ff
        fp = br12_dir / slug / "planted_fault" / ff
        if not (wp.is_file() and fp.is_file()):
            findings.append(
                Finding("real12_blind_provenance", rel_man, 0, f"{slug}: missing fault_file {ff}")
            )
            continue
        wsha, fsha = _sha256_file(wp), _sha256_file(fp)
        if wsha != mr["wild_sha256"] or fsha != mr["fault_sha256"] or wsha == fsha:
            findings.append(
                Finding(
                    "real12_blind_provenance",
                    rel_man,
                    0,
                    f"{slug}: wild/fault SHA-256 mismatch or equal",
                )
            )
    man_slugs = {str(mr.get("slug", "")).strip() for mr in mrows}
    if man_slugs != prov_slugs:
        findings.append(
            Finding(
                "real12_r5_provenance",
                rel_man,
                0,
                f"Manifest slugs != PROVENANCE slugs "
                f"(only_man={sorted(man_slugs - prov_slugs)}, "
                f"only_prov={sorted(prov_slugs - man_slugs)})",
            )
        )
    if fam_counts != {f: 3 for f in REAL40_FAMILIES}:
        findings.append(
            Finding(
                "real12_blind_provenance",
                rel_man,
                0,
                f"Expected 3x4 family balance, got {fam_counts}",
            )
        )
    if br40_dir is not None and (br40_dir / "PROVENANCE.json").is_file():
        r40_prov = json.loads((br40_dir / "PROVENANCE.json").read_text(encoding="utf-8"))
        r40_slugs = {str(e.get("slug", "")) for e in r40_prov if e.get("slug")}
        r40_repos = {str(e.get("repo", "")).lower() for e in r40_prov if e.get("repo")}
        r40_urls = {str(e.get("url", "")).lower() for e in r40_prov if e.get("url")}
        p_repos = {x for x in prov_repos if x}
        p_urls = {x for x in prov_urls if x}
        if prov_slugs & r40_slugs or p_repos & r40_repos or p_urls & r40_urls:
            findings.append(
                Finding(
                    "real12_blind_disjoint",
                    rel_prov,
                    0,
                    f"Overlap between real12_blind and real40: "
                    f"slugs={sorted(prov_slugs & r40_slugs)} "
                    f"repos={sorted(p_repos & r40_repos)} urls={sorted(p_urls & r40_urls)}",
                )
            )


def _check_v08_raw_run(
    root: Path,
    jf: Path,
    *,
    expected_bank: str,
    expected_tag: str,
    expected_pairs: int,
    expected_version: str,
    require_zero_errors: bool,
    ledger_map: dict[str, dict[str, str]],
    findings: list[Finding],
) -> dict[str, Any] | None:
    rel = jf.relative_to(root).as_posix() if jf.is_relative_to(root) else jf.name
    if not jf.is_file():
        findings.append(Finding("v08_json_sync", rel, 0, f"Missing v0.8.0 raw JSON: {rel}"))
        return None
    data = json.loads(jf.read_text(encoding="utf-8"))
    _check_finite_recursive(data, "$", rel, findings)
    if data.get("bank_name") != expected_bank:
        findings.append(
            Finding(
                "v08_custody",
                rel,
                0,
                f"Expected bank_name={expected_bank!r}, got {data.get('bank_name')!r}",
            )
        )
    if data.get("blind_vs_sighted_tag") != expected_tag:
        findings.append(
            Finding(
                "v08_custody",
                rel,
                0,
                f"Expected blind_vs_sighted_tag={expected_tag!r}, "
                f"got {data.get('blind_vs_sighted_tag')!r}",
            )
        )
    lrow = ledger_map.get(rel)
    if lrow is None:
        findings.append(Finding("v08_custody", rel, 0, f"Missing look_ledger.tsv row for {rel}"))
    else:
        if lrow.get("bank") != expected_bank or lrow.get("tag") != expected_tag:
            findings.append(
                Finding(
                    "v08_custody",
                    rel,
                    0,
                    f"Ledger bank/tag ({lrow.get('bank')}, {lrow.get('tag')}) != "
                    f"({expected_bank}, {expected_tag})",
                )
            )
        if lrow.get("git_commit") != str(data.get("git_commit", "")):
            findings.append(
                Finding(
                    "v08_custody",
                    rel,
                    0,
                    f"Ledger commit {lrow.get('git_commit')!r} != JSON {data.get('git_commit')!r}",
                )
            )
    if data.get("git_dirty") is not False:
        findings.append(
            Finding(
                "v08_json_sync", rel, 0, f"git_dirty must be False, got {data.get('git_dirty')!r}"
            )
        )
    if expected_version and data.get("package_version") != expected_version:
        findings.append(
            Finding(
                "v08_json_sync",
                rel,
                0,
                f"package_version={data.get('package_version')!r} != {expected_version!r}",
            )
        )
    if data.get("prompt_version") != "v0.8":
        findings.append(
            Finding(
                "v08_json_sync", rel, 0, f"prompt_version={data.get('prompt_version')!r} != 'v0.8'"
            )
        )
    if (
        data.get("actual_backend") not in {"bwrap", "docker"}
        or data.get("opaque_target") is not True
    ):
        findings.append(
            Finding("v08_json_sync", rel, 0, "Expected strict bwrap/docker with opaque_target=True")
        )
    if (
        int(data.get("total_pairs", -1)) != expected_pairs
        or int(data.get("total_pipelines", -1)) != 2 * expected_pairs
    ):
        findings.append(
            Finding(
                "v08_json_sync",
                rel,
                0,
                f"Expected {expected_pairs}/{2 * expected_pairs} pairs/pipelines, "
                f"got {data.get('total_pairs')}/{data.get('total_pipelines')}",
            )
        )
    arms = data.get("arms") or []
    arm_names = {str(a.get("arm_name", "")) for a in arms}
    if "H08_confirm_H10" not in arm_names:
        findings.append(Finding("v08_json_sync", rel, 0, "Missing required H08_confirm_H10 arm"))
    calc_rec = sum(
        1
        for a in arms
        for v in a.get("verdicts", [])
        if v.get("status") == "convict" and (v.get("target_invocations") or 0) >= 1
    )
    if int(data.get("opaque_broker_receipts_verified", -1)) != calc_rec:
        findings.append(
            Finding(
                "v08_json_sync",
                rel,
                0,
                f"opaque_broker_receipts_verified="
                f"{data.get('opaque_broker_receipts_verified')} != {calc_rec}",
            )
        )
    comp_mat = data.get("complementarity_matrix")
    for arm in arms:
        an = str(arm.get("arm_name", ""))
        verdicts = arm.get("verdicts", [])
        raw_err = arm.get("error_count")
        calc_err = sum(1 for v in verdicts if v.get("status") == "error")
        calc_inconc = sum(1 for v in verdicts if v.get("status") == "inconclusive")
        if isinstance(raw_err, bool) or not isinstance(raw_err, int) or raw_err != calc_err:
            findings.append(
                Finding(
                    "v08_json_sync",
                    rel,
                    0,
                    f"Arm {an}: error_count={raw_err!r} != verdict error count {calc_err}",
                )
            )
        err_n = raw_err if (isinstance(raw_err, int) and not isinstance(raw_err, bool)) else -1
        cal = arm.get("calibration")
        if require_zero_errors and (err_n != 0 or calc_err != 0):
            findings.append(
                Finding(
                    "v08_json_sync",
                    rel,
                    0,
                    f"Arm {an}: expected 0 errors, got error_count={err_n}, calc_err={calc_err}",
                )
            )
        if (cal is None) != (err_n > 0 or calc_err > 0 or calc_inconc > 0):
            findings.append(
                Finding(
                    "v08_json_sync",
                    rel,
                    0,
                    f"Arm {an}: fail-loud violated (cal is None vs err={err_n}, "
                    f"calc_err={calc_err}, inconc={calc_inconc})",
                )
            )
        sum_in = sum(int(v.get("input_tokens", 0)) for v in verdicts)
        sum_out = sum(int(v.get("output_tokens", 0)) for v in verdicts)
        sum_turns = sum(int(v.get("turns_used", 0)) for v in verdicts)
        if (
            sum_in != int(arm.get("total_input_tokens", -1))
            or sum_out != int(arm.get("total_output_tokens", -1))
            or sum_turns != int(arm.get("total_turns", -1))
        ):
            findings.append(Finding("v08_json_sync", rel, 0, f"Arm {an}: token/turn sum mismatch"))
        for fname, field in (
            ("sum_verdict_wall_seconds", "wall_seconds"),
            ("total_startup_seconds", "startup_seconds"),
            ("total_llm_seconds", "llm_seconds"),
            ("total_container_seconds", "container_seconds"),
            ("total_discriminability_seconds", "discriminability_seconds"),
        ):
            comp_val = round(sum(float(v.get(field, 0.0)) for v in verdicts), 4)
            field_val = _json_finite_float(arm.get(fname))
            if field_val is None or abs(comp_val - field_val) > 0.05:
                findings.append(
                    Finding("v08_json_sync", rel, 0, f"Arm {an}: {fname} additivity mismatch")
                )
        calc_disc = sum(
            1
            for v in verdicts
            if v.get("is_buggy") is True
            and v.get("status") == "convict"
            and v.get("discriminates_clean_twin") is not False
        )
        calc_clean_fp = sum(
            1 for v in verdicts if v.get("is_buggy") is False and v.get("status") == "convict"
        )
        if isinstance(cal, dict):
            if (
                int(cal.get("killed", -1)) != calc_disc
                or int(cal.get("clean_false_positives", -1)) != calc_clean_fp
            ):
                findings.append(
                    Finding(
                        "v08_json_sync",
                        rel,
                        0,
                        f"Arm {an}: calibration killed/clean_fp mismatch "
                        f"(expected {calc_disc}/{calc_clean_fp}, "
                        f"got {cal.get('killed')}/{cal.get('clean_false_positives')})",
                    )
                )
        calc_nondisc = sum(
            1
            for v in verdicts
            if v.get("is_buggy") is True
            and v.get("status") == "convict"
            and v.get("discriminates_clean_twin") is False
        )
        if calc_nondisc != int(arm.get("non_discriminating_convictions", -1)):
            findings.append(Finding("v08_json_sync", rel, 0, f"Arm {an}: nondisc mismatch"))
        if isinstance(comp_mat, dict) and an in comp_mat:
            if sum(int(x) for x in comp_mat[an].values()) != calc_disc:
                findings.append(
                    Finding("v08_json_sync", rel, 0, f"Arm {an}: complementarity_matrix mismatch")
                )
    return data


def _check_v08_cross_vendor_and_summary(
    root: Path,
    codex: dict[str, Any],
    gem: dict[str, Any],
    blind_path: Path,
    summary_path: Path,
    *,
    expected_total: int,
    findings: list[Finding],
) -> dict[str, Any] | None:
    rel_b = (
        blind_path.relative_to(root).as_posix()
        if blind_path.is_relative_to(root)
        else blind_path.name
    )
    rel_s = (
        summary_path.relative_to(root).as_posix()
        if summary_path.is_relative_to(root)
        else summary_path.name
    )
    arms_a = {str(a["arm_name"]): a for a in codex.get("arms", [])}
    arms_b = {str(a["arm_name"]): a for a in gem.get("arms", [])}
    if not blind_path.is_file():
        findings.append(Finding("v08_summary_sync", rel_b, 0, f"Missing {rel_b}"))
    else:
        bdoc = json.loads(blind_path.read_text(encoding="utf-8"))
        _check_finite_recursive(bdoc, "$", rel_b, findings)
        for an, rec in (bdoc.get("arms") or {}).items():
            if an not in arms_a or an not in arms_b:
                findings.append(Finding("v08_summary_sync", rel_b, 0, f"Unknown arm {an!r}"))
                continue
            va = arms_a[an].get("verdicts", [])
            vb = arms_b[an].get("verdicts", [])
            faults = sorted(
                {str(v["pair_name"]) for v in va if v.get("is_buggy") is True}
                & {str(v["pair_name"]) for v in vb if v.get("is_buggy") is True}
            )
            n = len(faults)
            if n == 0:
                continue
            fset = set(faults)
            ka = {
                str(v["pair_name"])
                for v in va
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is not False
            } & fset
            kb = {
                str(v["pair_name"])
                for v in vb
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is not False
            } & fset
            err_a = {
                str(v["pair_name"])
                for v in va
                if v.get("is_buggy") is True and v.get("status") == "error"
            } & fset
            err_b = {
                str(v["pair_name"])
                for v in vb
                if v.get("is_buggy") is True and v.get("status") == "error"
            } & fset
            n11, n10, n01, n00 = len(ka & kb), len(ka - kb), len(kb - ka), len(fset - (ka | kb))
            p_o = (n11 + n00) / n
            p_a, p_b = (n11 + n10) / n, (n11 + n01) / n
            p_e = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
            kappa = 1.0 if abs(1.0 - p_e) < 1e-12 else (p_o - p_e) / (1.0 - p_e)
            vset = fset - err_a - err_b
            vn = len(vset)
            if vn > 0:
                vka, vkb = ka & vset, kb & vset
                vn11, vn10, vn01, vn00 = (
                    len(vka & vkb),
                    len(vka - vkb),
                    len(vkb - vka),
                    len(vset - (vka | vkb)),
                )
                vp_o = (vn11 + vn00) / vn
                vp_a, vp_b = (vn11 + vn10) / vn, (vn11 + vn01) / vn
                vp_e = vp_a * vp_b + (1.0 - vp_a) * (1.0 - vp_b)
                vkappa = 1.0 if abs(1.0 - vp_e) < 1e-12 else (vp_o - vp_e) / (1.0 - vp_e)
            else:
                vkappa = 0.0
            if (
                int(rec.get("union_kills", -1)) != len(ka | kb)
                or abs(float(rec.get("observed_agreement", -1.0)) - p_o) > 1e-3
                or abs(float(rec.get("cohens_kappa", -9.0)) - kappa) > 1e-3
                or abs(float(rec.get("cohens_kappa_valid_only", -9.0)) - vkappa) > 1e-3
            ):
                findings.append(
                    Finding(
                        "v08_summary_sync",
                        rel_b,
                        0,
                        f"Arm {an}: blindness mismatch (union={len(ka | kb)}, "
                        f"kappa={kappa:.4f}, valid_kappa={vkappa:.4f})",
                    )
                )

    if not summary_path.is_file():
        findings.append(Finding("v08_summary_sync", rel_s, 0, f"Missing {rel_s}"))
        return None
    sdoc = json.loads(summary_path.read_text(encoding="utf-8"))
    _check_finite_recursive(sdoc, "$", rel_s, findings)
    w_keys = set((sdoc.get("confirmed_wild_bugs") or {}).keys())
    q_keys = set((sdoc.get("spec_quirks") or {}).keys())
    c_n = int(sdoc.get("clean_count", -1))
    tot_n = int(sdoc.get("total_papers", -1))
    if tot_n != expected_total or len(w_keys) + len(q_keys) + c_n != expected_total:
        findings.append(
            Finding(
                "v08_summary_sync",
                rel_s,
                0,
                f"Partition {len(w_keys)}+{len(q_keys)}+{c_n} != expected {expected_total}",
            )
        )
    all_slugs = {str(v["pair_name"]) for v in next(iter(arms_a.values())).get("verdicts", [])}
    clean_slugs = all_slugs - w_keys - q_keys
    if len(clean_slugs) != c_n:
        findings.append(
            Finding(
                "v08_summary_sync", rel_s, 0, f"clean_count={c_n} != derived {len(clean_slugs)}"
            )
        )
    for v_key, run_d in (("codex", codex), ("gemini4", gem)):
        v_arms = ((sdoc.get("vendors") or {}).get(v_key) or {}).get("arms") or {}
        for arm in run_d.get("arms", []):
            an = str(arm.get("arm_name", ""))
            rec = v_arms.get(an)
            if rec is None:
                continue
            vs = arm.get("verdicts", [])
            p_raw = sum(1 for v in vs if v.get("is_buggy") is True and v.get("status") == "convict")
            p_disc = sum(
                1
                for v in vs
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is not False
            )
            c_fp = sum(
                1
                for v in vs
                if str(v.get("pair_name")) in clean_slugs
                and v.get("is_buggy") is False
                and v.get("status") == "convict"
            )
            if (
                int(rec.get("planted_raw", -1)) != p_raw
                or int(rec.get("planted_disc", -1)) != p_disc
                or int(rec.get("clean_fp", -1)) != c_fp
            ):
                findings.append(
                    Finding(
                        "v08_summary_sync",
                        rel_s,
                        0,
                        f"vendors.{v_key}.{an} mismatch: expected "
                        f"raw={p_raw} disc={p_disc} fp={c_fp}",
                    )
                )
    return sdoc


def _check_v08_dir(
    root: Path,
    v08_dir: Path | None,
    status_path: Path,
    playbook_path: Path,
    report_path: Path | None,
    expected_version: str,
    ledger_map: dict[str, dict[str, str]],
    findings: list[Finding],
) -> None:
    if v08_dir is None:
        return
    if not v08_dir.is_dir():
        findings.append(Finding("v08_json_sync", v08_dir.name, 0, f"Missing v08_dir: {v08_dir}"))
        return

    # 1. B06 building_6
    for fn in ("building6_v08_codex.json", "building6_v08_gemini4.json"):
        _check_v08_raw_run(
            root,
            v08_dir / "building_6" / fn,
            expected_bank="building_6",
            expected_tag="sighted",
            expected_pairs=3,
            expected_version=expected_version,
            require_zero_errors=True,
            ledger_map=ledger_map,
            findings=findings,
        )

    # 2. RP12B unseen blind 12-paper holdout (tag MUST be blind; <=1 look per provider+model)
    r12_dir = v08_dir / "real_papers_12_blind"
    r12_c = _check_v08_raw_run(
        root,
        r12_dir / "real_papers12_blind_codex.json",
        expected_bank="real_papers_12_blind",
        expected_tag="blind",
        expected_pairs=12,
        expected_version=expected_version,
        require_zero_errors=False,
        ledger_map=ledger_map,
        findings=findings,
    )
    r12_g = _check_v08_raw_run(
        root,
        r12_dir / "real_papers12_blind_gemini4.json",
        expected_bank="real_papers_12_blind",
        expected_tag="blind",
        expected_pairs=12,
        expected_version=expected_version,
        require_zero_errors=False,
        ledger_map=ledger_map,
        findings=findings,
    )
    r12_sum = None
    if r12_c is not None and r12_g is not None:
        if (r12_c.get("provider"), r12_c.get("model_name")) == (
            r12_g.get("provider"),
            r12_g.get("model_name"),
        ):
            findings.append(
                Finding(
                    "v08_custody",
                    r12_dir.name,
                    0,
                    "Duplicate blind look for same (provider, model)",
                )
            )
        r12_sum = _check_v08_cross_vendor_and_summary(
            root,
            r12_c,
            r12_g,
            r12_dir / "cross_vendor_blindness_real12_blind.json",
            r12_dir / "summary_real12_blind.json",
            expected_total=12,
            findings=findings,
        )

    # 3. RP40_v08 sighted re-run (tag MUST be sighted!)
    r40_dir = v08_dir / "real_papers_40"
    r40_c = _check_v08_raw_run(
        root,
        r40_dir / "real_papers40_v08_codex.json",
        expected_bank="real_papers_40",
        expected_tag="sighted",
        expected_pairs=40,
        expected_version=expected_version,
        require_zero_errors=False,
        ledger_map=ledger_map,
        findings=findings,
    )
    r40_g = _check_v08_raw_run(
        root,
        r40_dir / "real_papers40_v08_gemini4.json",
        expected_bank="real_papers_40",
        expected_tag="sighted",
        expected_pairs=40,
        expected_version=expected_version,
        require_zero_errors=False,
        ledger_map=ledger_map,
        findings=findings,
    )
    r40_sum = None
    if r40_c is not None and r40_g is not None:
        r40_sum = _check_v08_cross_vendor_and_summary(
            root,
            r40_c,
            r40_g,
            r40_dir / "cross_vendor_blindness_real40_v08.json",
            r40_dir / "summary_real40_v08.json",
            expected_total=40,
            findings=findings,
        )

    # 4. Digit-bounded ratio sync across STATUS.md, Playbook, AND Report HTML
    doc_targets: list[tuple[str, str]] = []
    if status_path.is_file():
        doc_targets.append(("STATUS.md", status_path.read_text(encoding="utf-8")))
    if playbook_path.is_file():
        doc_targets.append(
            (playbook_path.relative_to(root).as_posix(), playbook_path.read_text(encoding="utf-8"))
        )
    if report_path is not None and report_path.is_file():
        doc_targets.append(
            (report_path.relative_to(root).as_posix(), report_path.read_text(encoding="utf-8"))
        )

    if r12_sum is not None:
        cn = int(r12_sum.get("clean_count", 11))
        for v_key in ("codex", "gemini4"):
            arms = ((r12_sum.get("vendors") or {}).get(v_key) or {}).get("arms") or {}
            rec = arms.get("H08_confirm_H10")
            if rec:
                pat = _ratio_row_pattern(
                    "H08_confirm_H10", f"{rec['planted_disc']}/12", f"{rec['clean_fp']}/{cn}"
                )
                for dname, dtxt in doc_targets:
                    if not pat.search(dtxt):
                        findings.append(
                            Finding(
                                "v08_report_sync",
                                dname,
                                0,
                                f"{dname} missing RP12B {v_key} H08_confirm_H10 "
                                f"({rec['planted_disc']}/12, FP {rec['clean_fp']}/{cn})",
                            )
                        )
    if r40_sum is not None:
        cn40 = int(r40_sum.get("clean_count", 33))
        for v_key in ("codex", "gemini4"):
            arms = ((r40_sum.get("vendors") or {}).get(v_key) or {}).get("arms") or {}
            for an in ("H08_confirm_H10", "H10_whitebox_hunter"):
                rec = arms.get(an)
                if rec:
                    pat = _ratio_row_pattern(
                        an, f"{rec['planted_disc']}/40", f"{rec['clean_fp']}/{cn40}"
                    )
                    for dname, dtxt in doc_targets:
                        if not pat.search(dtxt):
                            findings.append(
                                Finding(
                                    "v08_report_sync",
                                    dname,
                                    0,
                                    f"{dname} missing RP40_v08 {v_key} {an} "
                                    f"({rec['planted_disc']}/40, FP {rec['clean_fp']}/{cn40})",
                                )
                            )


def _check_benchmarks_real12_r5(
    root: Path,
    br12_r5_dir: Path | None,
    br12_dir: Path | None,
    br40_dir: Path | None,
    findings: list[Finding],
) -> None:
    if br12_r5_dir is None:
        return
    if not br12_r5_dir.is_dir():
        findings.append(
            Finding(
                "real12_r5_provenance",
                br12_r5_dir.name,
                0,
                f"Missing benchmarks_real12_r5 dir: {br12_r5_dir}",
            )
        )
        return
    prov_path = br12_r5_dir / "PROVENANCE.json"
    man_path = br12_r5_dir / "REAL12_R5_MANIFEST.tsv"
    rel_prov = (
        prov_path.relative_to(root).as_posix() if prov_path.is_relative_to(root) else prov_path.name
    )
    rel_man = (
        man_path.relative_to(root).as_posix() if man_path.is_relative_to(root) else man_path.name
    )
    if not prov_path.is_file() or not man_path.is_file():
        findings.append(
            Finding(
                "real12_r5_provenance",
                br12_r5_dir.name,
                0,
                "Missing PROVENANCE.json or REAL12_R5_MANIFEST.tsv",
            )
        )
        return
    entries = json.loads(prov_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or len(entries) != 12:
        findings.append(
            Finding(
                "real12_r5_provenance",
                rel_prov,
                0,
                f"Expected 12 provenance entries, got "
                f"{len(entries) if isinstance(entries, list) else type(entries).__name__}",
            )
        )
        return

    auth_counts: dict[str, int] = {"human": 0, "ai": 0}
    dom_counts: dict[str, int] = {d: 0 for d in REAL12_R5_DOMAINS}
    prov_slugs: set[str] = set()
    prov_repos: set[str] = set()
    prov_urls: set[str] = set()
    for e in entries:
        slug = str(e.get("slug", "")).strip()
        auth = str(e.get("authorship", "")).strip().lower()
        dom = str(e.get("domain", "")).strip().lower()
        if not slug or slug in prov_slugs:
            findings.append(
                Finding("real12_r5_provenance", rel_prov, 0, f"Invalid/duplicate slug {slug!r}")
            )
            continue
        prov_slugs.add(slug)
        prov_repos.add(str(e.get("repo", "")).strip().lower())
        prov_urls.add(str(e.get("url", "")).strip().lower())
        if auth in auth_counts:
            auth_counts[auth] += 1
        if dom in dom_counts:
            dom_counts[dom] += 1
        else:
            findings.append(
                Finding("real12_r5_provenance", rel_prov, 0, f"{slug}: invalid domain {dom!r}")
            )
        sha = str(e.get("commit_sha", "")).strip()
        if not HEX40_RE.match(sha):
            findings.append(
                Finding(
                    "real12_r5_provenance",
                    rel_prov,
                    0,
                    f"{slug}: commit_sha {sha!r} is not 40-hex",
                )
            )
        files = e.get("files") or []
        if not files:
            findings.append(
                Finding("real12_r5_provenance", rel_prov, 0, f"{slug}: empty upstream files")
            )
        for fobj in files:
            fp = br12_r5_dir / slug / str(fobj.get("local_relpath", ""))
            if not fp.is_file():
                findings.append(
                    Finding(
                        "real12_r5_provenance",
                        rel_prov,
                        0,
                        f"{slug}: missing upstream file {fp.name}",
                    )
                )
                continue
            raw = fp.read_bytes()
            if len(raw) != int(fobj.get("bytes", -1)) or _git_blob_sha1(raw) != str(
                fobj.get("git_blob_sha", "")
            ):
                findings.append(
                    Finding(
                        "real12_r5_provenance",
                        rel_prov,
                        0,
                        f"{slug}: upstream bytes/git_blob_sha mismatch on "
                        f"{fobj.get('local_relpath')}",
                    )
                )
        lic_p = br12_r5_dir / slug / "LICENSE"
        if not lic_p.is_file() or not lic_p.read_bytes().strip():
            findings.append(
                Finding("real12_r5_provenance", rel_prov, 0, f"{slug}: missing/empty LICENSE")
            )
        # Giveaway comment / dead-code tell guard on planted_fault/*.py
        if slug not in FROZEN_REAL12_R5_WHITEBOX_CAVEAT_SLUGS:
            pf_dir = br12_r5_dir / slug / "planted_fault"
            if pf_dir.is_dir():
                for py_f in sorted(pf_dir.rglob("*.py")):
                    if "__pycache__" in py_f.parts:
                        continue
                    low = py_f.read_text(encoding="utf-8", errors="replace").lower()
                    for tok in GIVEAWAY_TOKENS_V09:
                        if tok in low:
                            findings.append(
                                Finding(
                                    "real12_r5_giveaway",
                                    py_f.relative_to(root).as_posix()
                                    if py_f.is_relative_to(root)
                                    else py_f.name,
                                    0,
                                    f"{slug}: giveaway token {tok!r} in planted_fault/{py_f.name}",
                                )
                            )

    if auth_counts != {"human": 6, "ai": 6}:
        findings.append(
            Finding(
                "real12_r5_provenance",
                rel_prov,
                0,
                f"Expected 6 human + 6 ai, got {auth_counts}",
            )
        )
    if dom_counts != {d: 4 for d in REAL12_R5_DOMAINS}:
        findings.append(
            Finding(
                "real12_r5_provenance",
                rel_prov,
                0,
                f"Expected exact 4x3 domain balance, got {dom_counts}",
            )
        )

    with man_path.open("r", encoding="utf-8", newline="") as fh:
        mrows = list(csv.DictReader(fh, delimiter="\t"))
    if len(mrows) != 12:
        findings.append(
            Finding(
                "real12_r5_provenance",
                rel_man,
                0,
                f"Expected 12 manifest rows, got {len(mrows)}",
            )
        )
    fam_counts: dict[str, int] = {}
    for mr in mrows:
        slug = mr["slug"]
        fam = mr["fault_family"]
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
        ff = mr["fault_file"]
        wp = br12_r5_dir / slug / "wild" / ff
        fp = br12_r5_dir / slug / "planted_fault" / ff
        if not (wp.is_file() and fp.is_file()):
            findings.append(
                Finding("real12_r5_provenance", rel_man, 0, f"{slug}: missing fault_file {ff}")
            )
            continue
        wsha, fsha = _sha256_file(wp), _sha256_file(fp)
        if wsha != mr["wild_sha256"] or fsha != mr["fault_sha256"] or wsha == fsha:
            findings.append(
                Finding(
                    "real12_r5_provenance",
                    rel_man,
                    0,
                    f"{slug}: wild/fault SHA-256 mismatch or equal",
                )
            )
    man_slugs = {str(mr.get("slug", "")).strip() for mr in mrows}
    if man_slugs != prov_slugs:
        findings.append(
            Finding(
                "real12_r5_provenance",
                rel_man,
                0,
                f"Manifest slugs != PROVENANCE slugs "
                f"(only_man={sorted(man_slugs - prov_slugs)}, "
                f"only_prov={sorted(prov_slugs - man_slugs)})",
            )
        )
    if fam_counts != {f: 3 for f in REAL40_FAMILIES}:
        findings.append(
            Finding(
                "real12_r5_provenance",
                rel_man,
                0,
                f"Expected 3x4 family balance, got {fam_counts}",
            )
        )

    p_repos = {x for x in prov_repos if x}
    p_urls = {x for x in prov_urls if x}
    for other_label, other_dir in (("real40", br40_dir), ("real12_blind", br12_dir)):
        if other_dir is not None and (other_dir / "PROVENANCE.json").is_file():
            oprov = json.loads((other_dir / "PROVENANCE.json").read_text(encoding="utf-8"))
            o_slugs = {str(e.get("slug", "")) for e in oprov if e.get("slug")}
            o_repos = {str(e.get("repo", "")).lower() for e in oprov if e.get("repo")}
            o_urls = {str(e.get("url", "")).lower() for e in oprov if e.get("url")}
            if prov_slugs & o_slugs or p_repos & o_repos or p_urls & o_urls:
                findings.append(
                    Finding(
                        "real12_r5_disjoint",
                        rel_prov,
                        0,
                        f"Overlap between real12_r5 and {other_label}: "
                        f"slugs={sorted(prov_slugs & o_slugs)} "
                        f"repos={sorted(p_repos & o_repos)} urls={sorted(p_urls & o_urls)}",
                    )
                )


def _check_v09_raw_run(
    root: Path,
    jf: Path,
    *,
    expected_bank: str,
    expected_tag: str,
    expected_pairs: int,
    expected_version: str,
    require_zero_errors: bool,
    ledger_map: dict[str, dict[str, str]],
    findings: list[Finding],
) -> dict[str, Any] | None:
    rel = jf.relative_to(root).as_posix() if jf.is_relative_to(root) else jf.name
    if not jf.is_file():
        findings.append(Finding("v09_json_sync", rel, 0, f"Missing v0.9.0 raw JSON: {rel}"))
        return None
    data = json.loads(jf.read_text(encoding="utf-8"))
    _check_finite_recursive(data, "$", rel, findings)
    if data.get("bank_name") != expected_bank:
        findings.append(
            Finding(
                "v09_custody",
                rel,
                0,
                f"Expected bank_name={expected_bank!r}, got {data.get('bank_name')!r}",
            )
        )
    if data.get("blind_vs_sighted_tag") != expected_tag:
        findings.append(
            Finding(
                "v09_custody",
                rel,
                0,
                f"Expected blind_vs_sighted_tag={expected_tag!r}, "
                f"got {data.get('blind_vs_sighted_tag')!r}",
            )
        )
    lrow = ledger_map.get(rel)
    if lrow is None:
        findings.append(Finding("v09_custody", rel, 0, f"Missing look_ledger.tsv row for {rel}"))
    else:
        if lrow.get("bank") != expected_bank or lrow.get("tag") != expected_tag:
            findings.append(
                Finding(
                    "v09_custody",
                    rel,
                    0,
                    f"Ledger bank/tag ({lrow.get('bank')}, {lrow.get('tag')}) != "
                    f"({expected_bank}, {expected_tag})",
                )
            )
        if lrow.get("git_commit") != str(data.get("git_commit", "")):
            findings.append(
                Finding(
                    "v09_custody",
                    rel,
                    0,
                    f"Ledger commit {lrow.get('git_commit')!r} != JSON {data.get('git_commit')!r}",
                )
            )
    if data.get("git_dirty") is not False:
        findings.append(
            Finding(
                "v09_json_sync", rel, 0, f"git_dirty must be False, got {data.get('git_dirty')!r}"
            )
        )
    if data.get("sandboxed_precheck") is not True:
        findings.append(
            Finding(
                "v09_json_sync",
                rel,
                0,
                f"sandboxed_precheck must be True in v0.9.0, "
                f"got {data.get('sandboxed_precheck')!r}",
            )
        )
    if expected_version and data.get("package_version") != expected_version:
        findings.append(
            Finding(
                "v09_json_sync",
                rel,
                0,
                f"package_version={data.get('package_version')!r} != {expected_version!r}",
            )
        )
    if data.get("prompt_version") != "v0.9":
        findings.append(
            Finding(
                "v09_json_sync", rel, 0, f"prompt_version={data.get('prompt_version')!r} != 'v0.9'"
            )
        )
    if (
        data.get("actual_backend") not in {"bwrap", "docker"}
        or data.get("opaque_target") is not True
    ):
        findings.append(
            Finding("v09_json_sync", rel, 0, "Expected strict bwrap/docker with opaque_target=True")
        )
    if (
        int(data.get("total_pairs", -1)) != expected_pairs
        or int(data.get("total_pipelines", -1)) != 2 * expected_pairs
    ):
        findings.append(
            Finding(
                "v09_json_sync",
                rel,
                0,
                f"Expected {expected_pairs}/{2 * expected_pairs} pairs/pipelines, "
                f"got {data.get('total_pairs')}/{data.get('total_pipelines')}",
            )
        )
    arms = data.get("arms") or []
    arm_names = {str(a.get("arm_name", "")) for a in arms}
    if "H08_confirm_H10" not in arm_names:
        findings.append(Finding("v09_json_sync", rel, 0, "Missing required H08_confirm_H10 arm"))
    calc_rec = sum(
        1
        for a in arms
        if a.get("arm_name") != "baseline_llm_judge"
        for v in a.get("verdicts", [])
        if v.get("status") == "convict" and (v.get("target_invocations") or 0) >= 1
    )
    if int(data.get("opaque_broker_receipts_verified", -1)) != calc_rec:
        findings.append(
            Finding(
                "v09_json_sync",
                rel,
                0,
                f"opaque_broker_receipts_verified="
                f"{data.get('opaque_broker_receipts_verified')} != {calc_rec}",
            )
        )
    comp_mat = data.get("complementarity_matrix")
    for arm in arms:
        an = str(arm.get("arm_name", ""))
        verdicts = arm.get("verdicts", [])
        raw_err = arm.get("error_count")
        calc_err = sum(1 for v in verdicts if v.get("status") == "error")
        if isinstance(raw_err, bool) or not isinstance(raw_err, int) or raw_err != calc_err:
            findings.append(
                Finding(
                    "v09_json_sync",
                    rel,
                    0,
                    f"Arm {an}: error_count={raw_err!r} != verdict error count {calc_err}",
                )
            )
        err_n = raw_err if (isinstance(raw_err, int) and not isinstance(raw_err, bool)) else -1
        cal = arm.get("calibration")
        if require_zero_errors and (err_n != 0 or calc_err != 0):
            findings.append(
                Finding(
                    "v09_json_sync",
                    rel,
                    0,
                    f"Arm {an}: expected 0 errors, got error_count={err_n}, calc_err={calc_err}",
                )
            )
        inconc_n = sum(1 for v in verdicts if v.get("status") == "inconclusive")
        if (cal is None) != (err_n > 0 or calc_err > 0 or inconc_n > 0):
            findings.append(
                Finding(
                    "v09_json_sync",
                    rel,
                    0,
                    f"Arm {an}: fail-loud violated (cal is None vs err={err_n}, "
                    f"calc_err={calc_err}, inconc={inconc_n})",
                )
            )
        sum_in = sum(int(v.get("input_tokens", 0)) for v in verdicts)
        sum_out = sum(int(v.get("output_tokens", 0)) for v in verdicts)
        sum_turns = sum(int(v.get("turns_used", 0)) for v in verdicts)
        if (
            sum_in != int(arm.get("total_input_tokens", -1))
            or sum_out != int(arm.get("total_output_tokens", -1))
            or sum_turns != int(arm.get("total_turns", -1))
        ):
            findings.append(Finding("v09_json_sync", rel, 0, f"Arm {an}: token/turn sum mismatch"))
        for fname, field in (
            ("sum_verdict_wall_seconds", "wall_seconds"),
            ("total_startup_seconds", "startup_seconds"),
            ("total_llm_seconds", "llm_seconds"),
            ("total_container_seconds", "container_seconds"),
            ("total_discriminability_seconds", "discriminability_seconds"),
        ):
            comp_val = round(sum(float(v.get(field, 0.0)) for v in verdicts), 4)
            field_val = _json_finite_float(arm.get(fname))
            if field_val is None or abs(comp_val - field_val) > 0.05:
                findings.append(
                    Finding("v09_json_sync", rel, 0, f"Arm {an}: {fname} additivity mismatch")
                )
        calc_disc = sum(
            1
            for v in verdicts
            if v.get("is_buggy") is True
            and v.get("status") == "convict"
            and v.get("discriminates_clean_twin") is not False
        )
        calc_clean_fp = sum(
            1 for v in verdicts if v.get("is_buggy") is False and v.get("status") == "convict"
        )
        if isinstance(cal, dict):
            if (
                int(cal.get("killed", -1)) != calc_disc
                or int(cal.get("clean_false_positives", -1)) != calc_clean_fp
            ):
                findings.append(
                    Finding(
                        "v09_json_sync",
                        rel,
                        0,
                        f"Arm {an}: calibration killed/clean_fp mismatch "
                        f"(expected {calc_disc}/{calc_clean_fp}, "
                        f"got {cal.get('killed')}/{cal.get('clean_false_positives')})",
                    )
                )
        calc_nondisc = sum(
            1
            for v in verdicts
            if v.get("is_buggy") is True
            and v.get("status") == "convict"
            and v.get("discriminates_clean_twin") is False
        )
        if calc_nondisc != int(arm.get("non_discriminating_convictions", -1)):
            findings.append(Finding("v09_json_sync", rel, 0, f"Arm {an}: nondisc mismatch"))
        if isinstance(comp_mat, dict) and an in comp_mat:
            if sum(int(x) for x in comp_mat[an].values()) != calc_disc:
                findings.append(
                    Finding("v09_json_sync", rel, 0, f"Arm {an}: complementarity_matrix mismatch")
                )
    return data


def _check_v09_code_invariants(root: Path, v09_dir: Path | None, findings: list[Finding]) -> None:
    if v09_dir is None:
        return
    sb_p = root / "src" / "blindtrial" / "sandbox.py"
    df_p = root / "src" / "blindtrial" / "auditors" / "differential.py"
    cl_p = root / "src" / "blindtrial" / "auditors" / "client.py"
    if sb_p.is_file():
        sb_txt = sb_p.read_text(encoding="utf-8")
        if 'len(rel_parts) == 3 and rel_parts[2] != "uv"' in sb_txt or (
            'if rel_parts[2] != "uv":' not in sb_txt
        ):
            findings.append(
                Finding(
                    "v09_code_invariants",
                    "src/blindtrial/sandbox.py",
                    0,
                    "Depth-4+ non-uv RO-bind guard missing or reverted in _is_safe_extra_ro_bind",
                )
            )
    else:
        findings.append(
            Finding(
                "v09_code_invariants",
                "src/blindtrial/sandbox.py",
                0,
                "Missing src/blindtrial/sandbox.py",
            )
        )
    if df_p.is_file():
        df_txt = df_p.read_text(encoding="utf-8")
        has_inline_v09 = bool(re.search(r"min_probes_before_stop\s*=.*v0\.9", df_txt))
        has_helper_v09 = (
            bool(re.search(r"min_probes_before_stop\s*=.*_is_active_prompt_version", df_txt))
            and '"v0.9"' in df_txt
        )
        if not (has_inline_v09 or has_helper_v09):
            findings.append(
                Finding(
                    "v09_code_invariants",
                    "src/blindtrial/auditors/differential.py",
                    0,
                    "v0.9 missing from min_probes_before_stop=1 set in run_differential_auditor",
                )
            )
    else:
        findings.append(
            Finding(
                "v09_code_invariants",
                "src/blindtrial/auditors/differential.py",
                0,
                "Missing src/blindtrial/auditors/differential.py",
            )
        )
    if cl_p.is_file():
        cl_txt = cl_p.read_text(encoding="utf-8")
        if '"--input-format"' not in cl_txt or '"stream-json"' not in cl_txt:
            findings.append(
                Finding(
                    "v09_code_invariants",
                    "src/blindtrial/auditors/client.py",
                    0,
                    "cli:agy missing --input-format stream-json stdin delivery",
                )
            )
    else:
        findings.append(
            Finding(
                "v09_code_invariants",
                "src/blindtrial/auditors/client.py",
                0,
                "Missing src/blindtrial/auditors/client.py",
            )
        )


def _check_v09_dir(
    root: Path,
    v09_dir: Path | None,
    v08_dir: Path | None,
    status_path: Path,
    playbook_path: Path,
    report_path: Path | None,
    expected_version: str,
    ledger_map: dict[str, dict[str, str]],
    findings: list[Finding],
) -> None:
    if v09_dir is None:
        return
    if not v09_dir.is_dir():
        findings.append(Finding("v09_json_sync", v09_dir.name, 0, f"Missing v09_dir: {v09_dir}"))
        return

    b07_c = _check_v09_raw_run(
        root,
        v09_dir / "building_6" / "building6_v09_codex.json",
        expected_bank="building_6",
        expected_tag="sighted",
        expected_pairs=3,
        expected_version=expected_version,
        require_zero_errors=True,
        ledger_map=ledger_map,
        findings=findings,
    )
    b07_g = _check_v09_raw_run(
        root,
        v09_dir / "building_6" / "building6_v09_gemini4.json",
        expected_bank="building_6",
        expected_tag="sighted",
        expected_pairs=3,
        expected_version=expected_version,
        require_zero_errors=True,
        ledger_map=ledger_map,
        findings=findings,
    )

    r5_dir = v09_dir / "real_papers_12_r5"
    r5_c = _check_v09_raw_run(
        root,
        r5_dir / "real_papers12_r5_codex.json",
        expected_bank="real_papers_12_r5",
        expected_tag="blind",
        expected_pairs=12,
        expected_version=expected_version,
        require_zero_errors=False,
        ledger_map=ledger_map,
        findings=findings,
    )
    r5_g = _check_v09_raw_run(
        root,
        r5_dir / "real_papers12_r5_gemini4.json",
        expected_bank="real_papers_12_r5",
        expected_tag="blind",
        expected_pairs=12,
        expected_version=expected_version,
        require_zero_errors=False,
        ledger_map=ledger_map,
        findings=findings,
    )
    r5_sum = None
    if r5_c is not None and r5_g is not None:
        if (r5_c.get("provider"), r5_c.get("model_name")) == (
            r5_g.get("provider"),
            r5_g.get("model_name"),
        ):
            findings.append(
                Finding("v09_custody", r5_dir.name, 0, "Duplicate blind look for same vendor/model")
            )
        r5_sum = _check_v08_cross_vendor_and_summary(
            root,
            r5_c,
            r5_g,
            r5_dir / "cross_vendor_blindness_real12_r5.json",
            r5_dir / "summary_real12_r5.json",
            expected_total=12,
            findings=findings,
        )

    r12_dir = v09_dir / "real_papers_12_blind"
    r12_c = _check_v09_raw_run(
        root,
        r12_dir / "real_papers12_blind_v09_codex.json",
        expected_bank="real_papers_12_blind",
        expected_tag="sighted",
        expected_pairs=12,
        expected_version=expected_version,
        require_zero_errors=False,
        ledger_map=ledger_map,
        findings=findings,
    )
    r12_g = _check_v09_raw_run(
        root,
        r12_dir / "real_papers12_blind_v09_gemini4.json",
        expected_bank="real_papers_12_blind",
        expected_tag="sighted",
        expected_pairs=12,
        expected_version=expected_version,
        require_zero_errors=False,
        ledger_map=ledger_map,
        findings=findings,
    )
    r12_sum = None
    if r12_c is not None and r12_g is not None:
        r12_sum = _check_v08_cross_vendor_and_summary(
            root,
            r12_c,
            r12_g,
            r12_dir / "cross_vendor_blindness_real12_blind_v09.json",
            r12_dir / "summary_real12_blind_v09.json",
            expected_total=12,
            findings=findings,
        )

    r40_dir = v09_dir / "real_papers_40"
    r40_c = _check_v09_raw_run(
        root,
        r40_dir / "real_papers40_v09_codex.json",
        expected_bank="real_papers_40",
        expected_tag="sighted",
        expected_pairs=40,
        expected_version=expected_version,
        require_zero_errors=False,
        ledger_map=ledger_map,
        findings=findings,
    )
    r40_g = _check_v09_raw_run(
        root,
        r40_dir / "real_papers40_v09_gemini4.json",
        expected_bank="real_papers_40",
        expected_tag="sighted",
        expected_pairs=40,
        expected_version=expected_version,
        require_zero_errors=False,
        ledger_map=ledger_map,
        findings=findings,
    )
    r40_sum = None
    if r40_c is not None and r40_g is not None:
        r40_sum = _check_v08_cross_vendor_and_summary(
            root,
            r40_c,
            r40_g,
            r40_dir / "cross_vendor_blindness_real40_v09.json",
            r40_dir / "summary_real40_v09.json",
            expected_total=40,
            findings=findings,
        )

    # Check pooled_summary_64_real_papers.json exact stratified recomputation
    pool_p = v09_dir / "pooled_summary_64_real_papers.json"
    rel_pool = pool_p.relative_to(root).as_posix() if pool_p.is_relative_to(root) else pool_p.name
    if not pool_p.is_file():
        findings.append(Finding("v09_pooled_sync", rel_pool, 0, f"Missing {rel_pool}"))
    elif all(x is not None for x in (b07_c, b07_g, r5_c, r5_g, r12_c, r12_g, r40_c, r40_g)):
        pdoc = json.loads(pool_p.read_text(encoding="utf-8"))
        _check_finite_recursive(pdoc, "$", rel_pool, findings)
        assert b07_c is not None and b07_g is not None
        assert r5_c is not None and r5_g is not None
        assert r12_c is not None and r12_g is not None
        assert r40_c is not None and r40_g is not None
        exp_rec = sum(
            int(d["opaque_broker_receipts_verified"])
            for d in (b07_c, b07_g, r5_c, r5_g, r12_c, r12_g, r40_c, r40_g)
        )
        if int(pdoc.get("total_v09_opaque_bwrap_receipts", -1)) != exp_rec:
            findings.append(
                Finding(
                    "v09_pooled_sync",
                    rel_pool,
                    0,
                    f"total_v09_opaque_bwrap_receipts="
                    f"{pdoc.get('total_v09_opaque_bwrap_receipts')} != {exp_rec}",
                )
            )
        s_v08_12b = None
        if v08_dir is not None:
            p_v08_12b = v08_dir / "real_papers_12_blind" / "summary_real12_blind.json"
            if p_v08_12b.is_file():
                s_v08_12b = json.loads(p_v08_12b.read_text(encoding="utf-8"))

        def _cerr(s_obj: dict[str, Any], lab: str, aname: str) -> int:
            rec = s_obj["vendors"][lab]["arms"][aname]
            if "clean_errors" in rec:
                return int(rec["clean_errors"])
            excl = set(s_obj.get("confirmed_wild_bugs", {})) | set(s_obj.get("spec_quirks", {}))
            return sum(
                1
                for e in rec.get("errors", [])
                if not bool(e.get("is_buggy", False)) and str(e.get("pair_name", "")) not in excl
            )

        stratum_sources: list[tuple[str, list[dict[str, Any]]]] = []
        if s_v08_12b is not None and r5_sum is not None:
            stratum_sources.append(("stratum_blind_24_unseen", [s_v08_12b, r5_sum]))
        if r12_sum is not None and r40_sum is not None:
            stratum_sources.append(("stratum_sighted_52_v09", [r12_sum, r40_sum]))
        if r5_sum is not None and r12_sum is not None and r40_sum is not None:
            stratum_sources.append(
                ("stratum_all_64_v09_mixed_disclosure", [r5_sum, r12_sum, r40_sum])
            )
        for s_key, parts in stratum_sources:
            st = pdoc.get(s_key)
            if not isinstance(st, dict):
                findings.append(Finding("v09_pooled_sync", rel_pool, 0, f"Missing {s_key}"))
                continue
            exp_tot = sum(int(p["total_papers"]) for p in parts)
            exp_cln = sum(int(p["clean_count"]) for p in parts)
            if (
                int(st.get("total_papers", -1)) != exp_tot
                or int(st.get("total_clean", -1)) != exp_cln
            ):
                findings.append(
                    Finding(
                        "v09_pooled_sync",
                        rel_pool,
                        0,
                        f"{s_key}: total/clean mismatch (expected {exp_tot}/{exp_cln})",
                    )
                )
            for lab in ("codex", "gemini4"):
                v_arms = (st.get("vendors") or {}).get(lab) or {}
                for aname, rec in v_arms.items():
                    exp_disc = sum(
                        int(p["vendors"][lab]["arms"][aname]["planted_disc"]) for p in parts
                    )
                    exp_fp = sum(int(p["vendors"][lab]["arms"][aname]["clean_fp"]) for p in parts)
                    exp_ce = sum(_cerr(p, lab, aname) for p in parts)
                    exp_run = exp_cln - exp_ce
                    if (
                        int(rec.get("planted_disc", -1)) != exp_disc
                        or int(rec.get("clean_fp", -1)) != exp_fp
                        or int(rec.get("clean_errors", -1)) != exp_ce
                        or int(rec.get("clean_runnable", -1)) != exp_run
                    ):
                        findings.append(
                            Finding(
                                "v09_pooled_sync",
                                rel_pool,
                                0,
                                f"{s_key}.{lab}.{aname}: expected disc={exp_disc} fp={exp_fp} "
                                f"cerr={exp_ce} runnable={exp_run}",
                            )
                        )
            if all("cross_vendor_unions" in p for p in parts):
                st_u = st.get("cross_vendor_unions")
                if not isinstance(st_u, dict) or not st_u:
                    findings.append(
                        Finding(
                            "v09_pooled_sync",
                            rel_pool,
                            0,
                            f"{s_key}: missing cross_vendor_unions",
                        )
                    )
                else:
                    for aname, urec in st_u.items():
                        exp_ud = sum(
                            int(p["cross_vendor_unions"][aname]["disc_union"]) for p in parts
                        )
                        exp_ur = sum(
                            int(p["cross_vendor_unions"][aname]["raw_union"]) for p in parts
                        )
                        if (
                            int(urec.get("disc_union", -1)) != exp_ud
                            or int(urec.get("raw_union", -1)) != exp_ur
                        ):
                            findings.append(
                                Finding(
                                    "v09_pooled_sync",
                                    rel_pool,
                                    0,
                                    f"{s_key}.cross_vendor_unions.{aname}: expected "
                                    f"disc={exp_ud} raw={exp_ur}",
                                )
                            )
        if v08_dir is not None and r40_sum is not None:
            p_40_v08 = v08_dir / "real_papers_40" / "summary_real40_v08.json"
            if p_40_v08.is_file():
                s_40_v08 = json.loads(p_40_v08.read_text(encoding="utf-8"))
                c_v08_arms = s_40_v08["vendors"]["codex"].get("arms") or {}
                c_v09_arms = r40_sum["vendors"]["codex"].get("arms") or {}
                common_4 = [
                    a
                    for a in (
                        "H03_probes",
                        "H02_differential",
                        "H08_confirm_H10",
                        "H10_whitebox_hunter",
                    )
                    if "wall_seconds" in (c_v08_arms.get(a) or {})
                    and "wall_seconds" in (c_v09_arms.get(a) or {})
                ]
                if len(common_4) >= 2:
                    mw = pdoc.get("matched_4arm_wall_real40_v08_vs_v09")
                    if not isinstance(mw, dict):
                        findings.append(
                            Finding(
                                "v09_pooled_sync",
                                rel_pool,
                                0,
                                "Missing matched_4arm_wall_real40_v08_vs_v09",
                            )
                        )
                    else:
                        for lab in ("codex", "gemini4"):
                            mrec = mw.get(lab) or {}
                            w08 = round(
                                sum(
                                    float(s_40_v08["vendors"][lab]["arms"][a]["wall_seconds"])
                                    for a in common_4
                                ),
                                2,
                            )
                            w09 = round(
                                sum(
                                    float(r40_sum["vendors"][lab]["arms"][a]["wall_seconds"])
                                    for a in common_4
                                ),
                                2,
                            )
                            dpct = round((w09 - w08) / w08 * 100.0, 1) if w08 > 0 else 0.0
                            t08 = float(s_40_v08["vendors"][lab].get("wall_seconds", 0.0))
                            t09 = float(r40_sum["vendors"][lab].get("wall_seconds", 0.0))
                            v08_w = float(mrec.get("v08_matched_4arm_wall_s", -1.0))
                            v09_w = float(mrec.get("v09_matched_4arm_wall_s", -1.0))
                            if (
                                abs(v08_w - w08) > 0.05
                                or abs(v09_w - w09) > 0.05
                                or abs(float(mrec.get("delta_pct", -999.0)) - dpct) > 0.15
                                or (
                                    t08 > 0
                                    and abs(float(mrec.get("v08_total_5arm_wall_s", -1.0)) - t08)
                                    > 0.05
                                )
                                or (
                                    t09 > 0
                                    and abs(float(mrec.get("v09_total_4arm_wall_s", -1.0)) - t09)
                                    > 0.05
                                )
                            ):
                                findings.append(
                                    Finding(
                                        "v09_pooled_sync",
                                        rel_pool,
                                        0,
                                        f"matched_4arm_wall_real40_v08_vs_v09.{lab}: expected "
                                        f"w08={w08} w09={w09} delta={dpct}%",
                                    )
                                )

    # Section-scoped digit-bounded ratio AND Cohen's Kappa sync across STATUS.md, Playbook, Report
    doc_targets: list[tuple[str, str]] = []
    if status_path.is_file():
        doc_targets.append(("STATUS.md", status_path.read_text(encoding="utf-8")))
    if playbook_path.is_file():
        doc_targets.append(
            (playbook_path.relative_to(root).as_posix(), playbook_path.read_text(encoding="utf-8"))
        )
    if report_path is not None and report_path.is_file():
        doc_targets.append(
            (report_path.relative_to(root).as_posix(), report_path.read_text(encoding="utf-8"))
        )

    r5_xb = (
        json.loads((r5_dir / "cross_vendor_blindness_real12_r5.json").read_text(encoding="utf-8"))
        if (r5_dir / "cross_vendor_blindness_real12_r5.json").is_file()
        else None
    )
    r12_xb = (
        json.loads(
            (r12_dir / "cross_vendor_blindness_real12_blind_v09.json").read_text(encoding="utf-8")
        )
        if (r12_dir / "cross_vendor_blindness_real12_blind_v09.json").is_file()
        else None
    )
    r40_xb = (
        json.loads((r40_dir / "cross_vendor_blindness_real40_v09.json").read_text(encoding="utf-8"))
        if (r40_dir / "cross_vendor_blindness_real40_v09.json").is_file()
        else None
    )

    for label, s_obj, xb_obj, total_n, arm_list in (
        (
            "RP12R5",
            r5_sum,
            r5_xb,
            12,
            (
                "H08_confirm_H10",
                "H08_blackbox_hunter",
                "H02_differential",
                "H10_whitebox_hunter",
                "H03_probes",
            ),
        ),
        (
            "RP12B_v09",
            r12_sum,
            r12_xb,
            12,
            (
                "H03_probes",
                "H02_differential",
                "H08_blackbox_hunter",
                "H08_confirm_H10",
                "H10_whitebox_hunter",
            ),
        ),
        (
            "RP40_v09",
            r40_sum,
            r40_xb,
            40,
            ("H03_probes", "H02_differential", "H08_confirm_H10", "H10_whitebox_hunter"),
        ),
    ):
        if s_obj is None:
            continue
        cn = int(s_obj.get("clean_count", total_n))
        xb_arms = (xb_obj or {}).get("arms") or {}
        for dname, dtxt in doc_targets:
            sec = _extract_v09_bank_section(dtxt, dname, label)
            if not sec:
                findings.append(
                    Finding(
                        "v09_report_sync",
                        dname,
                        0,
                        f"{dname} missing dedicated {label} section",
                    )
                )
                continue
            c_arms = ((s_obj.get("vendors") or {}).get("codex") or {}).get("arms") or {}
            g_arms = ((s_obj.get("vendors") or {}).get("gemini4") or {}).get("arms") or {}
            if not dname.endswith(".html"):
                for an in arm_list:
                    crec = c_arms.get(an)
                    grec = g_arms.get(an)
                    if not crec or not grec:
                        continue
                    c_run = int(crec.get("clean_runnable", cn))
                    g_run = int(grec.get("clean_runnable", cn))
                    c_fps = {f"{crec['clean_fp']}/{c_run}", f"{crec['clean_fp']}/{cn}"}
                    g_fps = {f"{grec['clean_fp']}/{g_run}", f"{grec['clean_fp']}/{cn}"}
                    matched = False
                    for c_fp_s in c_fps:
                        for g_fp_s in g_fps:
                            pat_both = re.compile(
                                rf"{re.escape(an)}[^\n]*(?<!\d)"
                                rf"{re.escape(f'{crec["planted_disc"]}/{total_n}')}(?!\d)"
                                rf"[^\n]*(?<!\d){re.escape(c_fp_s)}(?!\d)"
                                rf"[^\n]*(?<!\d)"
                                rf"{re.escape(f'{grec["planted_disc"]}/{total_n}')}(?!\d)"
                                rf"[^\n]*(?<!\d){re.escape(g_fp_s)}(?!\d)"
                            )
                            if pat_both.search(sec):
                                matched = True
                                break
                        if matched:
                            break
                    if not matched:
                        findings.append(
                            Finding(
                                "v09_report_sync",
                                dname,
                                0,
                                f"{dname} [{label}] missing/drifted {an} ordered Codex/Gemini4 "
                                f"ratios ({crec['planted_disc']}/{total_n} FP "
                                f"{crec['clean_fp']}/{c_run}; {grec['planted_disc']}/{total_n} FP "
                                f"{grec['clean_fp']}/{g_run})",
                            )
                        )
            else:
                for v_key, arms in (("codex", c_arms), ("gemini4", g_arms)):
                    for an in arm_list:
                        rec = arms.get(an)
                        if not rec:
                            continue
                        c_run = int(rec.get("clean_runnable", cn))
                        pat_run = _ratio_row_pattern(
                            an, f"{rec['planted_disc']}/{total_n}", f"{rec['clean_fp']}/{c_run}"
                        )
                        pat_tot = _ratio_row_pattern(
                            an, f"{rec['planted_disc']}/{total_n}", f"{rec['clean_fp']}/{cn}"
                        )
                        if not (pat_run.search(sec) or pat_tot.search(sec)):
                            findings.append(
                                Finding(
                                    "v09_report_sync",
                                    dname,
                                    0,
                                    f"{dname} [{label}] missing {v_key} {an} "
                                    f"({rec['planted_disc']}/{total_n}, "
                                    f"FP {rec['clean_fp']}/{c_run})",
                                )
                            )
            for an in arm_list:
                xrec = xb_arms.get(an)
                if not xrec:
                    continue
                k_val = float(xrec["cohens_kappa"])
                vk_val = float(xrec.get("cohens_kappa_valid_only", k_val))
                if dname.endswith(".html"):
                    k_pat = _kappa_row_pattern(an, f"{k_val:.3f}")
                    if not k_pat.search(sec):
                        findings.append(
                            Finding(
                                "v09_report_sync",
                                dname,
                                0,
                                f"{dname} [{label}] missing/drifted {an} kappa={k_val:.3f}",
                            )
                        )
                else:
                    k_pat = _kappa_row_pattern(
                        an,
                        f"{k_val:.4f}",
                        f"{vk_val:.4f}" if abs(vk_val - k_val) > 1e-4 else None,
                    )
                    if not k_pat.search(sec):
                        findings.append(
                            Finding(
                                "v09_report_sync",
                                dname,
                                0,
                                f"{dname} [{label}] missing/drifted {an} "
                                f"kappa={k_val:.4f} (valid={vk_val:.4f})",
                            )
                        )


def _check_benchmarks_real12_r6(
    root: Path,
    br12_r6_dir: Path | None,
    br12_r5_dir: Path | None,
    br12_dir: Path | None,
    br40_dir: Path | None,
    findings: list[Finding],
) -> None:
    if br12_r6_dir is None:
        return
    if not br12_r6_dir.is_dir():
        findings.append(
            Finding(
                "real12_r6_provenance",
                br12_r6_dir.name,
                0,
                f"Missing benchmarks_real12_r6 dir: {br12_r6_dir}",
            )
        )
        return
    prov_path = br12_r6_dir / "PROVENANCE.json"
    man_path = br12_r6_dir / "REAL12_R6_MANIFEST.tsv"
    rel_prov = (
        prov_path.relative_to(root).as_posix() if prov_path.is_relative_to(root) else prov_path.name
    )
    rel_man = (
        man_path.relative_to(root).as_posix() if man_path.is_relative_to(root) else man_path.name
    )
    if not prov_path.is_file() or not man_path.is_file():
        findings.append(
            Finding(
                "real12_r6_provenance",
                br12_r6_dir.name,
                0,
                "Missing PROVENANCE.json or REAL12_R6_MANIFEST.tsv",
            )
        )
        return
    entries = json.loads(prov_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or len(entries) != 12:
        findings.append(
            Finding(
                "real12_r6_provenance",
                rel_prov,
                0,
                f"Expected 12 provenance entries, got "
                f"{len(entries) if isinstance(entries, list) else type(entries).__name__}",
            )
        )
        return

    auth_counts: dict[str, int] = {"human": 0, "ai": 0}
    dom_counts: dict[str, int] = {d: 0 for d in REAL12_R5_DOMAINS}
    prov_slugs: set[str] = set()
    prov_repos: set[str] = set()
    prov_urls: set[str] = set()
    for e in entries:
        slug = str(e.get("slug", "")).strip()
        auth = str(e.get("authorship", "")).strip().lower()
        dom = str(e.get("domain", "")).strip().lower()
        lic_label = str(e.get("license", "")).strip()
        if not slug or slug in prov_slugs:
            findings.append(
                Finding("real12_r6_provenance", rel_prov, 0, f"Invalid/duplicate slug {slug!r}")
            )
            continue
        prov_slugs.add(slug)
        prov_repos.add(str(e.get("repo", "")).strip().lower())
        prov_urls.add(str(e.get("url", "")).strip().lower())
        if auth in auth_counts:
            auth_counts[auth] += 1
        if dom in dom_counts:
            dom_counts[dom] += 1
        else:
            findings.append(
                Finding("real12_r6_provenance", rel_prov, 0, f"{slug}: invalid domain {dom!r}")
            )
        if lic_label not in REAL12_R6_OSI_LICENSES:
            findings.append(
                Finding(
                    "real12_r6_provenance",
                    rel_prov,
                    0,
                    f"{slug}: non-OSI or disallowed license {lic_label!r}",
                )
            )
        sha = str(e.get("commit_sha", "")).strip()
        if not HEX40_RE.match(sha):
            findings.append(
                Finding(
                    "real12_r6_provenance",
                    rel_prov,
                    0,
                    f"{slug}: commit_sha {sha!r} is not 40-hex",
                )
            )
        files = e.get("files") or []
        if not files:
            findings.append(
                Finding("real12_r6_provenance", rel_prov, 0, f"{slug}: empty upstream files")
            )
        for fobj in files:
            fp = br12_r6_dir / slug / str(fobj.get("local_relpath", ""))
            if not fp.is_file():
                findings.append(
                    Finding(
                        "real12_r6_provenance",
                        rel_prov,
                        0,
                        f"{slug}: missing upstream file {fp.name}",
                    )
                )
                continue
            raw = fp.read_bytes()
            if len(raw) != int(fobj.get("bytes", -1)) or _git_blob_sha1(raw) != str(
                fobj.get("git_blob_sha", "")
            ):
                findings.append(
                    Finding(
                        "real12_r6_provenance",
                        rel_prov,
                        0,
                        f"{slug}: upstream bytes/git_blob_sha mismatch on "
                        f"{fobj.get('local_relpath')}",
                    )
                )
        lic_paths = [
            br12_r6_dir / slug / sub / "LICENSE"
            for sub in ("upstream", "wild", "planted_fault")
        ]
        lic_hashes: list[str] = []
        for lp in lic_paths:
            if not lp.is_file() or not lp.read_bytes().strip():
                findings.append(
                    Finding(
                        "real12_r6_provenance",
                        rel_prov,
                        0,
                        f"{slug}: missing/empty {lp.parent.name}/LICENSE",
                    )
                )
            else:
                lic_hashes.append(_sha256_file(lp))
        if len(lic_hashes) == 3 and len(set(lic_hashes)) != 1:
            findings.append(
                Finding(
                    "real12_r6_provenance",
                    rel_prov,
                    0,
                    f"{slug}: 3-way LICENSE SHA-256 drift across upstream/wild/planted_fault",
                )
            )
        # Strict 0-tell giveaway check with ZERO allowlist exceptions across all 12 slugs
        pf_dir = br12_r6_dir / slug / "planted_fault"
        if pf_dir.is_dir():
            for py_f in sorted(pf_dir.rglob("*.py")):
                if "__pycache__" in py_f.parts:
                    continue
                low = py_f.read_text(encoding="utf-8", errors="replace").lower()
                for tok in GIVEAWAY_TOKENS_V09:
                    if tok in low:
                        findings.append(
                            Finding(
                                "real12_r6_giveaway",
                                py_f.relative_to(root).as_posix()
                                if py_f.is_relative_to(root)
                                else py_f.name,
                                0,
                                f"{slug}: giveaway token {tok!r} in planted_fault/{py_f.name}",
                            )
                        )

    if auth_counts != {"human": 6, "ai": 6}:
        findings.append(
            Finding(
                "real12_r6_provenance",
                rel_prov,
                0,
                f"Expected 6 human + 6 ai, got {auth_counts}",
            )
        )
    if dom_counts != {d: 4 for d in REAL12_R5_DOMAINS}:
        findings.append(
            Finding(
                "real12_r6_provenance",
                rel_prov,
                0,
                f"Expected exact 4x3 domain balance, got {dom_counts}",
            )
        )

    with man_path.open("r", encoding="utf-8", newline="") as fh:
        mrows = list(csv.DictReader(fh, delimiter="\t"))
    if len(mrows) != 12:
        findings.append(
            Finding(
                "real12_r6_provenance",
                rel_man,
                0,
                f"Expected 12 manifest rows, got {len(mrows)}",
            )
        )
    fam_counts: dict[str, int] = {}
    for mr in mrows:
        slug = mr["slug"]
        fam = mr["fault_family"]
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
        ff = mr["fault_file"]
        wp = br12_r6_dir / slug / "wild" / ff
        fp = br12_r6_dir / slug / "planted_fault" / ff
        if not (wp.is_file() and fp.is_file()):
            findings.append(
                Finding("real12_r6_provenance", rel_man, 0, f"{slug}: missing fault_file {ff}")
            )
            continue
        wsha, fsha = _sha256_file(wp), _sha256_file(fp)
        if wsha != mr["wild_sha256"] or fsha != mr["fault_sha256"] or wsha == fsha:
            findings.append(
                Finding(
                    "real12_r6_provenance",
                    rel_man,
                    0,
                    f"{slug}: wild/fault SHA-256 mismatch or equal",
                )
            )
    man_slugs = {str(mr.get("slug", "")).strip() for mr in mrows}
    if man_slugs != prov_slugs:
        findings.append(
            Finding(
                "real12_r6_provenance",
                rel_man,
                0,
                f"Manifest slugs != PROVENANCE slugs "
                f"(only_man={sorted(man_slugs - prov_slugs)}, "
                f"only_prov={sorted(prov_slugs - man_slugs)})",
            )
        )
    if fam_counts != {f: 3 for f in REAL40_FAMILIES}:
        findings.append(
            Finding(
                "real12_r6_provenance",
                rel_man,
                0,
                f"Expected 3x4 family balance, got {fam_counts}",
            )
        )

    p_repos = {x for x in prov_repos if x}
    p_urls = {x for x in prov_urls if x}
    for other_label, other_dir in (
        ("real40", br40_dir),
        ("real12_blind", br12_dir),
        ("real12_r5", br12_r5_dir),
    ):
        if other_dir is not None and (other_dir / "PROVENANCE.json").is_file():
            oprov = json.loads((other_dir / "PROVENANCE.json").read_text(encoding="utf-8"))
            o_slugs = {str(e.get("slug", "")) for e in oprov if e.get("slug")}
            o_repos = {str(e.get("repo", "")).lower() for e in oprov if e.get("repo")}
            o_urls = {str(e.get("url", "")).lower() for e in oprov if e.get("url")}
            if prov_slugs & o_slugs or p_repos & o_repos or p_urls & o_urls:
                findings.append(
                    Finding(
                        "real12_r6_disjoint",
                        rel_prov,
                        0,
                        f"Overlap between real12_r6 and {other_label}: "
                        f"slugs={sorted(prov_slugs & o_slugs)} "
                        f"repos={sorted(p_repos & o_repos)} urls={sorted(p_urls & o_urls)}",
                    )
                )


def _check_v10_raw_run(
    root: Path,
    jf: Path,
    *,
    expected_bank: str,
    expected_tag: str,
    expected_pairs: int,
    expected_version: str,
    require_zero_errors: bool,
    ledger_map: dict[str, dict[str, str]],
    findings: list[Finding],
) -> dict[str, Any] | None:
    rel = jf.relative_to(root).as_posix() if jf.is_relative_to(root) else jf.name
    if not jf.is_file():
        findings.append(Finding("v10_json_sync", rel, 0, f"Missing v1.0.0 raw JSON: {rel}"))
        return None
    data = json.loads(jf.read_text(encoding="utf-8"))
    _check_finite_recursive(data, "$", rel, findings)
    if data.get("bank_name") != expected_bank:
        findings.append(
            Finding(
                "v10_json_sync",
                rel,
                0,
                f"Expected bank_name={expected_bank!r}, got {data.get('bank_name')!r}",
            )
        )
    if data.get("blind_vs_sighted_tag") != expected_tag:
        findings.append(
            Finding(
                "v10_json_sync",
                rel,
                0,
                f"Expected blind_vs_sighted_tag={expected_tag!r}, "
                f"got {data.get('blind_vs_sighted_tag')!r}",
            )
        )
    lrow = ledger_map.get(rel)
    if lrow is None:
        findings.append(Finding("v10_json_sync", rel, 0, f"Missing look_ledger.tsv row for {rel}"))
    else:
        if lrow.get("bank") != expected_bank or lrow.get("tag") != expected_tag:
            findings.append(
                Finding(
                    "v10_json_sync",
                    rel,
                    0,
                    f"Ledger bank/tag ({lrow.get('bank')}, {lrow.get('tag')}) != "
                    f"({expected_bank}, {expected_tag})",
                )
            )
        if lrow.get("git_commit") != str(data.get("git_commit", "")):
            findings.append(
                Finding(
                    "v10_json_sync",
                    rel,
                    0,
                    f"Ledger commit {lrow.get('git_commit')!r} != JSON {data.get('git_commit')!r}",
                )
            )
    if data.get("git_dirty") is not False:
        findings.append(Finding("v10_json_sync", rel, 0, "Expected git_dirty=false"))
    if data.get("sandboxed_precheck") is not True:
        findings.append(Finding("v10_json_sync", rel, 0, "Expected sandboxed_precheck=true"))
    if data.get("isolation_mode") != "strict_container" or data.get("actual_backend") not in {
        "bwrap",
        "docker",
    }:
        findings.append(
            Finding("v10_json_sync", rel, 0, "Expected strict_container + bwrap/docker")
        )
    if data.get("opaque_target") is not True:
        findings.append(Finding("v10_json_sync", rel, 0, "Expected opaque_target=true"))
    if expected_version and data.get("package_version") != expected_version:
        findings.append(
            Finding(
                "v10_json_sync",
                rel,
                0,
                f"package_version {data.get('package_version')!r} != {expected_version!r}",
            )
        )
    if int(data.get("total_pairs", -1)) != expected_pairs:
        findings.append(
            Finding(
                "v10_json_sync",
                rel,
                0,
                f"Expected total_pairs={expected_pairs}, got {data.get('total_pairs')!r}",
            )
        )
    arms = data.get("arms", [])
    calc_rec = sum(
        1
        for arm_i in arms
        if str(arm_i.get("arm_name", "")) != "baseline_llm_judge"
        for v_i in arm_i.get("verdicts", [])
        if v_i.get("status") == "convict" and int(v_i.get("target_invocations") or 0) >= 1
    )
    if calc_rec != int(data.get("opaque_broker_receipts_verified", -1)):
        findings.append(
            Finding(
                "v10_json_sync",
                rel,
                0,
                f"opaque_broker_receipts_verified={data.get('opaque_broker_receipts_verified')} "
                f"!= computed {calc_rec}",
            )
        )
    if require_zero_errors:
        tot_err = sum(int(a.get("error_count", 0)) for a in arms)
        if tot_err != 0:
            findings.append(
                Finding("v10_json_sync", rel, 0, f"Expected 0 errors, got {tot_err}")
            )
    for arm_i in arms:
        if not isinstance(arm_i, dict):
            findings.append(Finding("v10_json_sync", rel, 0, "Non-dict arm entry in v1.0.0 JSON"))
            continue
        an = str(arm_i.get("arm_name", "?"))
        verdicts = arm_i.get("verdicts", [])
        if not isinstance(verdicts, list):
            findings.append(
                Finding("v10_json_sync", rel, 0, f"Arm {an}: verdicts must be a list")
            )
            continue
        calc_err = sum(1 for v in verdicts if v.get("status") == "error")
        calc_inconc = sum(1 for v in verdicts if v.get("status") == "inconclusive")
        rep_err = arm_i.get("error_count")
        if isinstance(rep_err, bool) or not isinstance(rep_err, int) or rep_err != calc_err:
            findings.append(
                Finding(
                    "v10_json_sync",
                    rel,
                    0,
                    f"Arm {an}: error_count={rep_err!r} != verdict error count {calc_err}",
                )
            )
        calc_killed = sum(
            1
            for v in verdicts
            if v.get("is_buggy") is True
            and v.get("status") == "convict"
            and v.get("discriminates_clean_twin") is not False
        )
        calc_fp = sum(
            1 for v in verdicts if v.get("is_buggy") is False and v.get("status") == "convict"
        )
        calc_nondisc = sum(
            1
            for v in verdicts
            if v.get("is_buggy") is True
            and v.get("status") == "convict"
            and v.get("discriminates_clean_twin") is False
        )
        cal = arm_i.get("calibration")
        has_err = (isinstance(rep_err, int) and rep_err > 0) or calc_err > 0 or calc_inconc > 0
        if has_err:
            if cal is not None:
                findings.append(
                    Finding(
                        "v10_json_sync",
                        rel,
                        0,
                        f"Arm {an}: non-None calibration forbidden when errors/inconclusive > 0 "
                        f"(error_count={rep_err!r}, calc_err={calc_err}, inconc={calc_inconc})",
                    )
                )
        else:
            if not isinstance(cal, dict):
                findings.append(
                    Finding(
                        "v10_json_sync",
                        rel,
                        0,
                        f"Arm {an}: missing calibration dict on zero-error v1.0.0 run",
                    )
                )
            elif (
                int(cal.get("killed", -1)) != calc_killed
                or int(cal.get("clean_false_positives", -1)) != calc_fp
            ):
                findings.append(
                    Finding(
                        "v10_json_sync",
                        rel,
                        0,
                        f"Arm {an}: calibration ({cal.get('killed')}, "
                        f"{cal.get('clean_false_positives')}) != verdicts "
                        f"({calc_killed}, {calc_fp})",
                    )
                )
        rep_nondisc = arm_i.get("non_discriminating_convictions")
        if (
            isinstance(rep_nondisc, bool)
            or not isinstance(rep_nondisc, int)
            or rep_nondisc != calc_nondisc
        ):
            findings.append(
                Finding(
                    "v10_json_sync",
                    rel,
                    0,
                    f"Arm {an}: non_discriminating_convictions={rep_nondisc!r} != {calc_nondisc}",
                )
            )
        sum_in = sum(int(v.get("input_tokens", 0)) for v in verdicts)
        sum_out = sum(int(v.get("output_tokens", 0)) for v in verdicts)
        sum_turns = sum(int(v.get("turns_used", 0)) for v in verdicts)
        sum_wall = round(sum(float(v.get("wall_seconds", 0.0)) for v in verdicts), 4)
        for tkey, tsum in (
            ("total_input_tokens", sum_in),
            ("total_output_tokens", sum_out),
            ("total_turns", sum_turns),
        ):
            tval = arm_i.get(tkey)
            if isinstance(tval, bool) or not isinstance(tval, int) or tval != tsum:
                findings.append(
                    Finding(
                        "v10_json_sync",
                        rel,
                        0,
                        f"Arm {an}: {tkey}={tval!r} != sum(verdicts)={tsum}",
                    )
                )
        wall_v = _json_finite_float(arm_i.get("sum_verdict_wall_seconds"))
        if wall_v is None or abs(sum_wall - wall_v) > 0.05:
            findings.append(
                Finding(
                    "v10_json_sync",
                    rel,
                    0,
                    f"Arm {an}: sum_verdict_wall_seconds={arm_i.get('sum_verdict_wall_seconds')!r} "
                    f"!= computed {sum_wall}",
                )
            )
    return data


def _check_v10_dir(
    root: Path,
    v10_dir: Path | None,
    status_path: Path,
    playbook_path: Path,
    report_path: Path | None,
    expected_version: str,
    ledger_map: dict[str, dict[str, str]],
    findings: list[Finding],
) -> None:
    if v10_dir is None:
        return
    if not v10_dir.is_dir():
        findings.append(Finding("v10_json_sync", v10_dir.name, 0, f"Missing v10_dir: {v10_dir}"))
        return

    specs: list[tuple[Path, str, str, int, bool]] = [
        (v10_dir / "building_6/building6_v10_codex.json", "building_6", "sighted", 3, True),
        (v10_dir / "building_6/building6_v10_gemini4.json", "building_6", "sighted", 3, True),
        (v10_dir / "building_6/building6_v10_claude55.json", "building_6", "sighted", 3, True),
        (
            v10_dir / "real_papers_12_r6/real_papers12_r6_codex.json",
            "real_papers_12_r6",
            "blind",
            12,
            False,
        ),
        (
            v10_dir / "real_papers_12_r6/real_papers12_r6_gemini4.json",
            "real_papers_12_r6",
            "blind",
            12,
            True,
        ),
        (
            v10_dir / "real_papers_12_r6/real_papers12_r6_claude55.json",
            "real_papers_12_r6",
            "blind",
            12,
            False,
        ),
        (
            v10_dir / "real_papers_12_r5/real_papers12_r5_v10_codex.json",
            "real_papers_12_r5",
            "sighted",
            12,
            False,
        ),
        (
            v10_dir / "real_papers_12_r5/real_papers12_r5_v10_gemini4.json",
            "real_papers_12_r5",
            "sighted",
            12,
            False,
        ),
        (
            v10_dir / "real_papers_40/real_papers40_v10_codex.json",
            "real_papers_40",
            "sighted",
            40,
            False,
        ),
    ]
    loaded: dict[str, dict[str, Any]] = {}
    for jf, bname, btag, npairs, zerr in specs:
        doc = _check_v10_raw_run(
            root,
            jf,
            expected_bank=bname,
            expected_tag=btag,
            expected_pairs=npairs,
            expected_version=expected_version,
            require_zero_errors=zerr,
            ledger_map=ledger_map,
            findings=findings,
        )
        if doc is not None:
            loaded[jf.name] = doc

    pool_path = v10_dir / "pooled_summary_76_real_papers.json"
    rel_pool = (
        pool_path.relative_to(root).as_posix() if pool_path.is_relative_to(root) else pool_path.name
    )
    if not pool_path.is_file():
        findings.append(
            Finding("v10_pooled_sync", rel_pool, 0, f"Missing {rel_pool}")
        )
        return
    pdoc = json.loads(pool_path.read_text(encoding="utf-8"))
    _check_finite_recursive(pdoc, "$", rel_pool, findings)

    if len(loaded) == 9:
        calc_tot_rec = sum(
            int(d.get("opaque_broker_receipts_verified", 0)) for d in loaded.values()
        )
        got_cnt = pdoc.get("v10_campaign_count")
        got_rec = pdoc.get("v10_verified_opaque_receipts")
        if int(got_cnt if got_cnt is not None else -1) != 9 or int(
            got_rec if got_rec is not None else -1
        ) != calc_tot_rec:
            findings.append(
                Finding(
                    "v10_pooled_sync",
                    rel_pool,
                    0,
                    f"Expected v10_campaign_count=9 and receipts={calc_tot_rec}, got "
                    f"{got_cnt} / {got_rec}",
                )
            )
        # Recompute RP12R6 3-lab arm counts verbatim from raw JSONs (forbid empty/omitted arms)
        r6_arms_doc = (pdoc.get("rp12_r6_blind_3lab") or {}).get("arms")
        if not isinstance(r6_arms_doc, dict) or not r6_arms_doc:
            findings.append(
                Finding(
                    "v10_pooled_sync",
                    rel_pool,
                    0,
                    "rp12_r6_blind_3lab.arms must be a non-empty dict covering all raw arms",
                )
            )
            r6_arms_doc = {}
        for lab, fname in (
            ("codex", "real_papers12_r6_codex.json"),
            ("gemini4", "real_papers12_r6_gemini4.json"),
            ("claude55", "real_papers12_r6_claude55.json"),
        ):
            raw_arms = {str(a["arm_name"]): a for a in loaded[fname].get("arms", [])}
            for an, arm_obj in raw_arms.items():
                rec = (r6_arms_doc.get(an) or {}).get(lab)
                if not isinstance(rec, dict):
                    findings.append(
                        Finding(
                            "v10_pooled_sync",
                            rel_pool,
                            0,
                            f"Missing RP12R6 pooled arm record for {lab}/{an}",
                        )
                    )
                    continue
                vs = arm_obj.get("verdicts", [])
                calc_disc = sum(
                    1
                    for v in vs
                    if v.get("is_buggy") is True
                    and v.get("status") == "convict"
                    and v.get("discriminates_clean_twin") is not False
                )
                calc_fp = sum(
                    1
                    for v in vs
                    if v.get("is_buggy") is False and v.get("status") == "convict"
                )
                if int(rec.get("disc_kills", -1)) != calc_disc or int(
                    rec.get("clean_fp", -1)
                ) != calc_fp:
                    findings.append(
                        Finding(
                            "v10_pooled_sync",
                            rel_pool,
                            0,
                            f"RP12R6 {lab}/{an} mismatch: expected disc={calc_disc} fp={calc_fp}",
                        )
                    )
        # Recompute RP40_v10_codex raw/disc counts from raw JSON (forbid omitted arms)
        r40_doc = (pdoc.get("rp40_v10_codex_sighted") or {}).get("arms_codex_v10")
        if not isinstance(r40_doc, dict) or not r40_doc:
            findings.append(
                Finding(
                    "v10_pooled_sync",
                    rel_pool,
                    0,
                    "rp40_v10_codex_sighted.arms_codex_v10 must be a non-empty dict",
                )
            )
            r40_doc = {}
        raw40_arms = {
            str(a["arm_name"]): a
            for a in loaded["real_papers40_v10_codex.json"].get("arms", [])
        }
        for an, arm_obj in raw40_arms.items():
            rec = r40_doc.get(an)
            if not isinstance(rec, dict):
                findings.append(
                    Finding(
                        "v10_pooled_sync",
                        rel_pool,
                        0,
                        f"Missing RP40_v10_codex pooled arm record for {an}",
                    )
                )
                continue
            vs = arm_obj.get("verdicts", [])
            calc_disc = sum(
                1
                for v in vs
                if v.get("is_buggy") is True
                and v.get("status") == "convict"
                and v.get("discriminates_clean_twin") is not False
            )
            calc_raw = sum(
                1 for v in vs if v.get("is_buggy") is True and v.get("status") == "convict"
            )
            if int(rec.get("disc_kills", -1)) != calc_disc or int(
                rec.get("raw_kills", -1)
            ) != calc_raw:
                findings.append(
                    Finding(
                        "v10_pooled_sync",
                        rel_pool,
                        0,
                        f"RP40_v10_codex/{an} mismatch: expected disc={calc_disc} raw={calc_raw}",
                    )
                )

        def _raw_arm_disc_count(doc_obj: dict[str, Any] | None, arm_key: str) -> int | None:
            if not isinstance(doc_obj, dict):
                return None
            for a_i in doc_obj.get("arms", []):
                if isinstance(a_i, dict) and str(a_i.get("arm_name", "")) == arm_key:
                    return sum(
                        1
                        for v in a_i.get("verdicts", [])
                        if v.get("is_buggy") is True
                        and v.get("status") == "convict"
                        and v.get("discriminates_clean_twin") is not False
                    )
            return None

        def _raw_arm_clean_fp_count(
            doc_obj: dict[str, Any] | None,
            arm_key: str,
            *,
            exclude_slugs: frozenset[str] = frozenset(),
        ) -> int | None:
            if not isinstance(doc_obj, dict):
                return None
            for a_i in doc_obj.get("arms", []):
                if isinstance(a_i, dict) and str(a_i.get("arm_name", "")) == arm_key:
                    return sum(
                        1
                        for v in a_i.get("verdicts", [])
                        if v.get("is_buggy") is False
                        and v.get("status") == "convict"
                        and str(v.get("pair_name", "")) not in exclude_slugs
                    )
            return None

        def _load_optional_json(rel_p: str) -> dict[str, Any] | None:
            cand = root / rel_p
            if not cand.is_file():
                return None
            obj = json.loads(cand.read_text(encoding="utf-8"))
            return obj if isinstance(obj, dict) else None

        # Reconcile Stratum 1 blind-36 disc_kills AND clean_fp against available raw blind runs
        # (exact sum when all 3 blind 12-paper banks are on disk; tight bounds otherwise)
        s1_root = pdoc.get("stratum_1_blind_36_unseen")
        if not isinstance(s1_root, dict) or "H08_confirm_H10" not in s1_root:
            findings.append(
                Finding(
                    "v10_pooled_sync",
                    rel_pool,
                    0,
                    "stratum_1_blind_36_unseen missing required H08_confirm_H10 block",
                )
            )
        else:
            r12b_quirks = frozenset({"bh02_agarwal_rliable"})
            prior_blind_banks: dict[
                str, list[tuple[int, dict[str, Any] | None, frozenset[str]]]
            ] = {
                "codex": [
                    (
                        12,
                        _load_optional_json(
                            "results/v08/real_papers_12_blind/real_papers12_blind_codex.json"
                        ),
                        r12b_quirks,
                    ),
                    (
                        12,
                        _load_optional_json(
                            "results/v09/real_papers_12_r5/real_papers12_r5_codex.json"
                        ),
                        frozenset(),
                    ),
                    (12, loaded.get("real_papers12_r6_codex.json"), frozenset()),
                ],
                "gemini4": [
                    (
                        12,
                        _load_optional_json(
                            "results/v08/real_papers_12_blind/real_papers12_blind_gemini4.json"
                        ),
                        r12b_quirks,
                    ),
                    (
                        12,
                        _load_optional_json(
                            "results/v09/real_papers_12_r5/real_papers12_r5_gemini4.json"
                        ),
                        frozenset(),
                    ),
                    (12, loaded.get("real_papers12_r6_gemini4.json"), frozenset()),
                ],
            }
            for an, arm_block in s1_root.items():
                if not isinstance(arm_block, dict):
                    continue
                for lab in ("codex", "gemini4"):
                    lrec = arm_block.get(lab)
                    if not isinstance(lrec, dict):
                        findings.append(
                            Finding(
                                "v10_pooled_sync",
                                rel_pool,
                                0,
                                f"stratum_1_blind_36_unseen.{an} missing {lab} block",
                            )
                        )
                        continue
                    dk = lrec.get("disc_kills")
                    if isinstance(dk, bool) or not isinstance(dk, int) or dk < 0 or dk > 36:
                        findings.append(
                            Finding(
                                "v10_pooled_sync",
                                rel_pool,
                                0,
                                f"stratum_1_blind_36_unseen.{an}.{lab}.disc_kills invalid: {dk!r}",
                            )
                        )
                    else:
                        known_disc = 0
                        known_n = 0
                        for bank_n, bdoc, _ex_q in prior_blind_banks[lab]:
                            b_dk = _raw_arm_disc_count(bdoc, an)
                            if b_dk is not None:
                                known_disc += b_dk
                                known_n += bank_n
                        max_possible = known_disc + (36 - known_n)
                        if dk < known_disc or dk > max_possible:
                            findings.append(
                                Finding(
                                    "v10_pooled_sync",
                                    rel_pool,
                                    0,
                                    f"stratum_1_blind_36_unseen.{an}.{lab}.disc_kills={dk} "
                                    f"contradicts raw blind runs (allowed [{known_disc}, "
                                    f"{max_possible}] from {known_n}/36 papers on disk)",
                                )
                            )
                    cfp = lrec.get("clean_fp")
                    if isinstance(cfp, bool) or not isinstance(cfp, int) or cfp < 0 or cfp > 36:
                        findings.append(
                            Finding(
                                "v10_pooled_sync",
                                rel_pool,
                                0,
                                f"stratum_1_blind_36_unseen.{an}.{lab}.clean_fp invalid: {cfp!r}",
                            )
                        )
                    else:
                        known_fp = 0
                        known_fp_n = 0
                        for bank_n, bdoc, ex_q in prior_blind_banks[lab]:
                            b_fp = _raw_arm_clean_fp_count(bdoc, an, exclude_slugs=ex_q)
                            if b_fp is not None:
                                known_fp += b_fp
                                known_fp_n += bank_n
                        max_fp = known_fp + (36 - known_fp_n)
                        if cfp < known_fp or cfp > max_fp:
                            findings.append(
                                Finding(
                                    "v10_pooled_sync",
                                    rel_pool,
                                    0,
                                    f"stratum_1_blind_36_unseen.{an}.{lab}.clean_fp={cfp} "
                                    f"contradicts raw blind runs (allowed [{known_fp}, "
                                    f"{max_fp}] from {known_fp_n}/36 papers on disk)",
                                )
                            )

        # Reconcile H03 all-76 disc_kills against available raw H03 runs
        h03_76_check = pdoc.get("h03_zero_token_all_76_real_papers") or {}
        h03_dk = h03_76_check.get("disc_kills")
        if isinstance(h03_dk, bool) or not isinstance(h03_dk, int) or h03_dk < 0 or h03_dk > 76:
            findings.append(
                Finding(
                    "v10_pooled_sync",
                    rel_pool,
                    0,
                    f"h03_zero_token_all_76_real_papers.disc_kills invalid: {h03_dk!r}",
                )
            )
        else:
            h03_sources: list[tuple[int, dict[str, Any] | None]] = [
                (40, loaded.get("real_papers40_v10_codex.json")),
                (12, loaded.get("real_papers12_r6_codex.json")),
                (12, loaded.get("real_papers12_r5_v10_codex.json")),
                (
                    12,
                    _load_optional_json(
                        "results/v09/real_papers_12_blind/real_papers12_blind_v09_codex.json"
                    ),
                ),
            ]
            h03_known_disc = 0
            h03_known_n = 0
            for bank_n, bdoc in h03_sources:
                b_dk = _raw_arm_disc_count(bdoc, "H03_probes")
                if b_dk is not None:
                    h03_known_disc += b_dk
                    h03_known_n += bank_n
            h03_max = h03_known_disc + (76 - h03_known_n)
            if h03_dk < h03_known_disc or h03_dk > h03_max:
                findings.append(
                    Finding(
                        "v10_pooled_sync",
                        rel_pool,
                        0,
                        f"h03_zero_token_all_76_real_papers.disc_kills={h03_dk} contradicts raw "
                        f"H03 runs (allowed [{h03_known_disc}, {h03_max}] from {h03_known_n}/76 "
                        f"papers on disk)",
                    )
                )

    h03_76 = pdoc.get("h03_zero_token_all_76_real_papers") or {}
    if int(h03_76.get("n_papers", -1)) != 76 or int(h03_76.get("clean_fp", -1)) != 0 or int(
        h03_76.get("errors", -1)
    ) != 0:
        findings.append(
            Finding(
                "v10_pooled_sync",
                rel_pool,
                0,
                f"Expected H03 all-76 n_papers=76, clean_fp=0, errors=0; got {h03_76}",
            )
        )

    # Sync key v1.0.0 numbers across STATUS.md, Playbook, and Report HTML
    doc_targets: list[tuple[str, str]] = []
    if status_path.is_file():
        doc_targets.append(("STATUS.md", status_path.read_text(encoding="utf-8")))
    if playbook_path.is_file():
        doc_targets.append(
            (playbook_path.relative_to(root).as_posix(), playbook_path.read_text(encoding="utf-8"))
        )
    if report_path is not None and report_path.is_file():
        doc_targets.append(
            (report_path.relative_to(root).as_posix(), report_path.read_text(encoding="utf-8"))
        )
    s1 = (pdoc.get("stratum_1_blind_36_unseen") or {}).get("H08_confirm_H10") or {}
    s1_c = s1.get("codex") or {}
    s1_g = s1.get("gemini4") or {}
    h76_fp = f"{h03_76.get('clean_fp')}/{h03_76.get('clean_count')}"
    r40_h10 = ((pdoc.get("rp40_v10_codex_sighted") or {}).get("arms_codex_v10") or {}).get(
        "H10_whitebox_hunter"
    ) or {}
    r40_h10_fp = f"{r40_h10.get('clean_fp')}/{r40_h10.get('clean_count')}"
    s1_g_fp = f"{s1_g.get('clean_fp')}/{s1_g.get('clean_runnable')}"
    s1_c_fp = f"{s1_c.get('clean_fp')}/{s1_c.get('clean_runnable')}"
    for dname, dtxt in doc_targets:
        for label, tok in (
            ("H03 all-76 clean FP", h76_fp),
            ("blind_36_unseen H08_confirm_H10 Gemini4 FP", s1_g_fp),
            ("blind_36_unseen H08_confirm_H10 Codex FP", s1_c_fp),
            ("RP40_v10_codex H10 clean FP", r40_h10_fp),
        ):
            if not re.search(rf"(?<!\d){re.escape(tok)}(?!\d)", dtxt):
                findings.append(
                    Finding(
                        "v10_report_sync",
                        dname,
                        0,
                        f"{dname} missing {label} ratio {tok!r}",
                    )
                )


def _check_release_gate(
    root: Path,
    release_gate: bool,
    expected_version: str,
    findings: list[Finding],
) -> None:
    if not release_gate:
        return
    # m72: Mandatory open-source release files
    required_oss = (
        ("LICENSE", "MIT License"),
        ("THIRD_PARTY_NOTICES.md", "Upstream"),
        ("CITATION.cff", f'version: "{expected_version}"' if expected_version else "cff-version:"),
        ("CONTRIBUTING.md", "Contributing"),
        ("SECURITY.md", "Security"),
        ("CHANGELOG.md", expected_version or "1.0.0"),
        ("pyproject.toml", "MIT"),
    )
    for rel_name, must_contain in required_oss:
        fp = root / rel_name
        if not fp.is_file() or not fp.read_text(encoding="utf-8", errors="replace").strip():
            findings.append(
                Finding("release_files", rel_name, 0, f"Missing or empty release file: {rel_name}")
            )
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        if must_contain and must_contain not in txt:
            findings.append(
                Finding(
                    "release_files",
                    rel_name,
                    0,
                    f"{rel_name} missing required release marker {must_contain!r}",
                )
            )

    # m73: THIRD_PARTY_NOTICES.md covers every distinct upstream repo + Sakana Sections 3.1-3.3
    tpn = root / "THIRD_PARTY_NOTICES.md"
    if tpn.is_file():
        tpn_txt = tpn.read_text(encoding="utf-8", errors="replace")
        all_repos: set[str] = set()
        has_sakana = False
        for pjson in sorted(root.glob("benchmarks_real*/PROVENANCE.json")):
            entries = json.loads(pjson.read_text(encoding="utf-8"))
            if isinstance(entries, list):
                for e in entries:
                    repo_s = str(e.get("repo", "")).strip()
                    if repo_s:
                        all_repos.add(repo_s)
                    if "The AI Scientist Source Code License" in str(e.get("license", "")):
                        has_sakana = True
        missing_repos = sorted(r for r in all_repos if r not in tpn_txt)
        if missing_repos:
            findings.append(
                Finding(
                    "third_party_notices",
                    "THIRD_PARTY_NOTICES.md",
                    0,
                    f"Missing upstream repositories from THIRD_PARTY_NOTICES.md: "
                    f"{missing_repos[:5]} (total missing={len(missing_repos)})",
                )
            )
        if has_sakana and (
            "The AI Scientist Source Code License" not in tpn_txt
            or "3.1" not in tpn_txt
            or "3.3" not in tpn_txt
        ):
            findings.append(
                Finding(
                    "third_party_notices",
                    "THIRD_PARTY_NOTICES.md",
                    0,
                    "Missing Sakana AI Scientist Source Code License Sections 3.1-3.3 notice",
                )
            )

    # m74: Zero secret credential tokens across public files + zero workstation paths
    scan_paths: list[Path] = []
    for name in (
        "README.md",
        "STATUS.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "CITATION.cff",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "CHANGELOG.md",
        "pyproject.toml",
        "protocol/rounds-config.yaml",
    ):
        p = root / name
        if p.is_file():
            scan_paths.append(p)
    for sub, globs in (
        ("src", ("*.py",)),
        ("docs", ("*.md", "*.html")),
        ("tools", ("*.py",)),
        ("tests", ("*.py",)),
    ):
        d = root / sub
        if d.is_dir():
            for g in globs:
                for p in sorted(d.rglob(g)):
                    if any(part in SKIP_DIRS for part in p.parts):
                        continue
                    scan_paths.append(p)
    for p in scan_paths:
        rel = p.relative_to(root).as_posix()
        txt = p.read_text(encoding="utf-8", errors="replace")
        for sname, spat in SECRET_TOKEN_PATTERNS:
            m = spat.search(txt)
            if m is not None:
                ln = txt[: m.start()].count("\n") + 1
                findings.append(
                    Finding("release_hygiene", rel, ln, f"Possible secret token ({sname}) detected")
                )
        m_path = PERSONAL_PATH_RE.search(txt)
        if m_path is not None:
            ln = txt[: m_path.start()].count("\n") + 1
            findings.append(
                Finding(
                    "release_hygiene",
                    rel,
                    ln,
                    f"Personal workstation path detected: {m_path.group(0)!r}",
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
    real_papers_40_dir: Path | None = None,
    v08_dir: Path | None = None,
    v09_dir: Path | None = None,
    v10_dir: Path | None = None,
) -> None:
    scores_path = root / "protocol" / "round_scores.json"
    if rep_path is None or not sc_path.is_file() or not rep_path.is_file():
        return
    if not scores_path.is_file():
        if v08_dir is not None:
            findings.append(
                Finding(
                    "generator_parity", "protocol/round_scores.json", 0, "Missing round_scores.json"
                )
            )
        return
    gen_script = REPO_ROOT / "tools" / "generate_round_scorecard.py"
    if not gen_script.is_file():
        findings.append(
            Finding(
                "generator_parity",
                "tools/generate_round_scorecard.py",
                0,
                "Missing generator script",
            )
        )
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

    rp40_sum = None
    rp40_sum_sha = ""
    rp40_blind = None
    if real_papers_40_dir is not None and real_papers_40_dir.is_dir():
        rp40_p = real_papers_40_dir / "real_papers40_summary.json"
        rp40_b = real_papers_40_dir / "cross_vendor_blindness_real40.json"
        if rp40_p.is_file():
            rp40_sum = json.loads(rp40_p.read_text(encoding="utf-8"))
            rp40_sum_sha = mod._sha256_prefix(rp40_p)
        if rp40_b.is_file():
            rp40_blind = json.loads(rp40_b.read_text(encoding="utf-8"))

    v08_b06_c = v08_b06_g = None
    v08_r12_sum = v08_r12_blind = None
    v08_r12_sha = ""
    v08_r40_sum = v08_r40_blind = None
    v08_r40_sha = ""
    if v08_dir is not None and v08_dir.is_dir():
        b06c_p = v08_dir / "building_6" / "building6_v08_codex.json"
        b06g_p = v08_dir / "building_6" / "building6_v08_gemini4.json"
        if b06c_p.is_file() and b06g_p.is_file():
            v08_b06_c = json.loads(b06c_p.read_text(encoding="utf-8"))
            v08_b06_g = json.loads(b06g_p.read_text(encoding="utf-8"))
        r12s_p = v08_dir / "real_papers_12_blind" / "summary_real12_blind.json"
        r12b_p = v08_dir / "real_papers_12_blind" / "cross_vendor_blindness_real12_blind.json"
        if r12s_p.is_file():
            v08_r12_sum = json.loads(r12s_p.read_text(encoding="utf-8"))
            v08_r12_sha = mod._sha256_prefix(r12s_p)
        if r12b_p.is_file():
            v08_r12_blind = json.loads(r12b_p.read_text(encoding="utf-8"))
        r40s_p = v08_dir / "real_papers_40" / "summary_real40_v08.json"
        r40b_p = v08_dir / "real_papers_40" / "cross_vendor_blindness_real40_v08.json"
        if r40s_p.is_file():
            v08_r40_sum = json.loads(r40s_p.read_text(encoding="utf-8"))
            v08_r40_sha = mod._sha256_prefix(r40s_p)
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
    if v09_dir is not None and v09_dir.is_dir():
        b07c_p = v09_dir / "building_6" / "building6_v09_codex.json"
        b07g_p = v09_dir / "building_6" / "building6_v09_gemini4.json"
        if b07c_p.is_file() and b07g_p.is_file():
            v09_b07_c = json.loads(b07c_p.read_text(encoding="utf-8"))
            v09_b07_g = json.loads(b07g_p.read_text(encoding="utf-8"))
        r5s_p = v09_dir / "real_papers_12_r5" / "summary_real12_r5.json"
        r5b_p = v09_dir / "real_papers_12_r5" / "cross_vendor_blindness_real12_r5.json"
        if r5s_p.is_file():
            v09_r5_sum = json.loads(r5s_p.read_text(encoding="utf-8"))
            v09_r5_sha = mod._sha256_prefix(r5s_p)
        if r5b_p.is_file():
            v09_r5_blind = json.loads(r5b_p.read_text(encoding="utf-8"))
        r12s9_p = v09_dir / "real_papers_12_blind" / "summary_real12_blind_v09.json"
        r12b9_p = v09_dir / "real_papers_12_blind" / "cross_vendor_blindness_real12_blind_v09.json"
        if r12s9_p.is_file():
            v09_r12_sum = json.loads(r12s9_p.read_text(encoding="utf-8"))
            v09_r12_sha = mod._sha256_prefix(r12s9_p)
        if r12b9_p.is_file():
            v09_r12_blind = json.loads(r12b9_p.read_text(encoding="utf-8"))
        r40s9_p = v09_dir / "real_papers_40" / "summary_real40_v09.json"
        r40b9_p = v09_dir / "real_papers_40" / "cross_vendor_blindness_real40_v09.json"
        if r40s9_p.is_file():
            v09_r40_sum = json.loads(r40s9_p.read_text(encoding="utf-8"))
            v09_r40_sha = mod._sha256_prefix(r40s9_p)
        if r40b9_p.is_file():
            v09_r40_blind = json.loads(r40b9_p.read_text(encoding="utf-8"))
        pool_p = v09_dir / "pooled_summary_64_real_papers.json"
        if pool_p.is_file():
            v09_pool_sum = json.loads(pool_p.read_text(encoding="utf-8"))
            v09_pool_sha = mod._sha256_prefix(pool_p)

    v10_pool_sum = None
    v10_pool_sha = ""
    if v10_dir is not None and v10_dir.is_dir():
        p10 = v10_dir / "pooled_summary_76_real_papers.json"
        if p10.is_file():
            v10_pool_sum = json.loads(p10.read_text(encoding="utf-8"))
            v10_pool_sha = mod._sha256_prefix(p10)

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
    real_papers_40_dir: Path | None = None,
    benchmarks_real40_dir: Path | None = None,
    v08_dir: Path | None = None,
    benchmarks_real12_blind_dir: Path | None = None,
    v09_dir: Path | None = None,
    benchmarks_real12_r5_dir: Path | None = None,
    v10_dir: Path | None = None,
    benchmarks_real12_r6_dir: Path | None = None,
    release_gate: bool = False,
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
    rp40_dir = (
        _resolve_under_root(real_papers_40_dir, root) if real_papers_40_dir is not None else None
    )
    br40_dir = (
        _resolve_under_root(benchmarks_real40_dir, root)
        if benchmarks_real40_dir is not None
        else None
    )
    v8_dir = _resolve_under_root(v08_dir, root) if v08_dir is not None else None
    br12_dir = (
        _resolve_under_root(benchmarks_real12_blind_dir, root)
        if benchmarks_real12_blind_dir is not None
        else None
    )
    v9_dir = _resolve_under_root(v09_dir, root) if v09_dir is not None else None
    br12_r5_dir = (
        _resolve_under_root(benchmarks_real12_r5_dir, root)
        if benchmarks_real12_r5_dir is not None
        else None
    )
    v10_res_dir = _resolve_under_root(v10_dir, root) if v10_dir is not None else None
    br12_r6_dir = (
        _resolve_under_root(benchmarks_real12_r6_dir, root)
        if benchmarks_real12_r6_dir is not None
        else None
    )
    sc_path = _resolve_under_root(
        scorecard_path,
        root / "docs" / "scorecard" / "blindtrial-adversarial-scorecard.html",
    )
    cat_path = _resolve_under_root(
        catalogue_path,
        root / "docs" / "scorecard" / "blindtrial-expansion-catalogue.html",
    )
    pb_path = _resolve_under_root(playbook_path, root / "docs" / "blindtrial-rounds-playbook.md")
    rep_path = _resolve_under_root(report_path, root) if report_path is not None else None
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
    expected_version = _check_version_sync(root, sc_path, cat_path, pb_path, rep_path, findings)
    _check_scorecard_html(root, sc_path, findings)
    _check_catalogue_html(root, cat_path, findings)
    ledger_map = _check_custody(
        root,
        res_dir,
        findings,
        freeze_dir=frz_dir,
        scorecard_path=sc_path,
        report_path=rep_path,
    )
    archive_expected_ver = (
        ""
        if (
            frz_dir is not None
            or rp40_dir is not None
            or v8_dir is not None
            or v9_dir is not None
            or v10_res_dir is not None
        )
        else expected_version
    )
    freeze_expected_ver = (
        ""
        if (
            rp40_dir is not None
            or v8_dir is not None
            or v9_dir is not None
            or v10_res_dir is not None
        )
        else expected_version
    )
    real40_expected_ver = (
        ""
        if (v8_dir is not None or v9_dir is not None or v10_res_dir is not None)
        else expected_version
    )
    v08_expected_ver = "" if (v9_dir is not None or v10_res_dir is not None) else expected_version
    v09_expected_ver = "" if v10_res_dir is not None else expected_version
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
        freeze_expected_ver,
        ledger_map,
        findings,
    )
    _check_benchmarks_real40(root, br40_dir, findings)
    _check_real_papers_40(
        root,
        rp40_dir,
        status_path,
        rep_path,
        real40_expected_ver,
        ledger_map,
        findings,
    )
    _check_benchmarks_real12_blind(root, br12_dir, br40_dir, findings)
    _check_v08_dir(
        root,
        v8_dir,
        status_path,
        pb_path,
        rep_path,
        v08_expected_ver,
        ledger_map,
        findings,
    )
    _check_benchmarks_real12_r5(root, br12_r5_dir, br12_dir, br40_dir, findings)
    _check_v09_dir(
        root,
        v9_dir,
        v8_dir,
        status_path,
        pb_path,
        rep_path,
        v09_expected_ver,
        ledger_map,
        findings,
    )
    _check_v09_code_invariants(root, v9_dir, findings)
    _check_benchmarks_real12_r6(root, br12_r6_dir, br12_r5_dir, br12_dir, br40_dir, findings)
    _check_v10_dir(
        root,
        v10_res_dir,
        status_path,
        pb_path,
        rep_path,
        expected_version,
        ledger_map,
        findings,
    )
    _check_release_gate(root, release_gate, expected_version, findings)
    _check_generator_parity(
        root,
        res_dir,
        xv_dir,
        sc_path,
        rep_path,
        findings,
        freeze_dir=frz_dir,
        real_papers_dir=rp_dir,
        real_papers_40_dir=rp40_dir,
        v08_dir=v8_dir,
        v09_dir=v9_dir,
        v10_dir=v10_res_dir,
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
        "# Playbook v0.5.0\n| H02_differential | 2/12 | 0/6 |\n| H03_probes | 3/3 | 0/3 |\n",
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
        "<span>Sealed Holdout: 24/24 SEALED</span>"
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
        "<span>Sealed Holdout: 24/24 SEALED</span>"
        "<table><tr><td>H02_differential</td><td>2/12</td><td>0/6</td></tr>"
        "<tr><td>H03_probes</td><td>3/3</td><td>0/3</td></tr></table>"
        "</body></html>\n"
    )
    (root / "docs" / "reports" / "round3-report.html").write_text(report_html, encoding="utf-8")
    cat_html = (
        "<!DOCTYPE html><html><head><title>Catalogue v0.5.0</title></head><body>"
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
        "complementarity_matrix": {"H02_differential": {"conservation_law": 1, "formula_bug": 1}},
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
                {"id": rid, "label": rid, "scores": [8.0] * 7} for rid in sorted(EXPECTED_RIVALS)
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
        for p_sc in (
            root / "docs" / "scorecard" / "blindtrial-adversarial-scorecard.html",
            root / "docs" / "reports" / "round3-report.html",
        ):
            p_sc.write_text(
                p_sc.read_text(encoding="utf-8").replace("24/24 SEALED", "24/24 SCORED_ONCE"),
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

    # m45..m50: v0.7.0 real_papers_40 provenance, license custody, JSON/kappa/forensic/report sync
    def _build_real40_fixture(root: Path) -> None:
        _build_post_freeze_fixture(root)
        bdir = root / "benchmarks_real40"
        bdir.mkdir(parents=True, exist_ok=True)
        r40dir = root / "results" / "real_papers_40"
        r40dir.mkdir(parents=True, exist_ok=True)

        fams = sorted(REAL40_FAMILIES)
        prov_entries: list[dict[str, Any]] = []
        man_lines = [
            "slug\tauthorship\tdomain\tfault_family\tfault_file\tprimary_metric\t"
            "clean_val\tfault_val\tabs_shift\twild_sha256\tfault_sha256\tfault_summary"
        ]
        slugs: list[tuple[str, str, str]] = []
        for idx in range(20):
            fam = fams[idx % 4]
            slugs.append((f"h{idx + 1:02d}_paper", "human", fam))
        for idx in range(20):
            fam = fams[idx % 4]
            slugs.append((f"a{idx + 1:02d}_paper", "ai", fam))

        for slug, auth, fam in slugs:
            sdir = bdir / slug
            for sub in ("upstream", "wild", "planted_fault"):
                (sdir / sub).mkdir(parents=True, exist_ok=True)
            lic_label = (
                "The AI Scientist Source Code License v1.0" if slug == "a01_paper" else "MIT"
            )
            lic_bytes = (
                b"The AI Scientist Source Code License v1.0\n"
                if slug == "a01_paper"
                else b"MIT License\n"
            )
            src_wild = f"x = '{slug}_clean'\n".encode()
            src_fault = f"x = '{slug}_fault'\n".encode()
            for sub in ("upstream", "wild", "planted_fault"):
                (sdir / sub / "LICENSE").write_bytes(lic_bytes)
            (sdir / "upstream" / "src.py").write_bytes(src_wild)
            (sdir / "wild" / "src.py").write_bytes(src_wild)
            (sdir / "planted_fault" / "src.py").write_bytes(src_fault)
            prov_entries.append(
                {
                    "slug": slug,
                    "authorship": auth,
                    "repo": f"real40org/{slug}",
                    "url": f"https://github.com/real40org/{slug}",
                    "commit_sha": "a" * 40,
                    "license": lic_label,
                    "files": [
                        {
                            "local_relpath": "upstream/LICENSE",
                            "bytes": len(lic_bytes),
                            "git_blob_sha": _git_blob_sha1(lic_bytes),
                        },
                        {
                            "local_relpath": "upstream/src.py",
                            "bytes": len(src_wild),
                            "git_blob_sha": _git_blob_sha1(src_wild),
                        },
                    ],
                }
            )
            man_lines.append(
                f"{slug}\t{auth}\tmachine_learning\t{fam}\tsrc.py\tm\t1.0\t2.0\t1.0\t"
                f"{_sha256_file(sdir / 'wild' / 'src.py')}\t"
                f"{_sha256_file(sdir / 'planted_fault' / 'src.py')}\tsummary"
            )
        (bdir / "PROVENANCE.json").write_text(json.dumps(prov_entries, indent=2), encoding="utf-8")
        (bdir / "REAL40_MANIFEST.tsv").write_text("\n".join(man_lines) + "\n", encoding="utf-8")

        def _mk_r40_run(provider: str, model: str, miss_h08: set[str]) -> dict[str, Any]:
            arms_out: list[dict[str, Any]] = []
            comp_mat: dict[str, dict[str, int]] = {}
            rec_total = 0
            for an in ("H08_blackbox_hunter", "H10_whitebox_hunter"):
                verdicts: list[dict[str, Any]] = []
                fam_kills: dict[str, int] = {}
                killed_disc = 0
                for slug, _, fam in slugs:
                    is_miss = an == "H08_blackbox_hunter" and slug in miss_h08
                    st_f = "pass" if is_miss else "convict"
                    if st_f == "convict":
                        rec_total += 1
                        killed_disc += 1
                        fam_kills[fam] = fam_kills.get(fam, 0) + 1
                    verdicts.append(
                        {
                            "repo_name": "planted_fault",
                            "pair_name": slug,
                            "is_buggy": True,
                            "status": st_f,
                            "discriminates_clean_twin": True if st_f == "convict" else None,
                            "target_invocations": 2,
                            "input_tokens": 10,
                            "output_tokens": 2,
                            "turns_used": 1,
                            "wall_seconds": 0.5,
                            "startup_seconds": 0.1,
                            "llm_seconds": 0.2,
                            "container_seconds": 0.1,
                            "discriminability_seconds": 0.1,
                        }
                    )
                    verdicts.append(
                        {
                            "repo_name": "wild",
                            "pair_name": slug,
                            "is_buggy": False,
                            "status": "pass",
                            "discriminates_clean_twin": None,
                            "target_invocations": 1,
                            "input_tokens": 10,
                            "output_tokens": 2,
                            "turns_used": 1,
                            "wall_seconds": 0.5,
                            "startup_seconds": 0.1,
                            "llm_seconds": 0.2,
                            "container_seconds": 0.1,
                            "discriminability_seconds": 0.0,
                        }
                    )
                comp_mat[an] = fam_kills
                arms_out.append(
                    {
                        "arm_name": an,
                        "error_count": 0,
                        "non_discriminating_convictions": 0,
                        "total_input_tokens": 800,
                        "total_output_tokens": 160,
                        "total_turns": 80,
                        "sum_verdict_wall_seconds": 40.0,
                        "total_startup_seconds": 8.0,
                        "total_llm_seconds": 16.0,
                        "total_container_seconds": 8.0,
                        "total_discriminability_seconds": 4.0,
                        "calibration": {
                            "killed": killed_disc,
                            "total_faults": 40,
                            "clean_false_positives": 0,
                            "total_clean": 40,
                        },
                        "verdicts": verdicts,
                    }
                )
            return {
                "bank_name": "real_papers_40",
                "package_version": "0.5.0",
                "git_commit": "r401234",
                "git_dirty": False,
                "isolation_mode": "strict_container",
                "actual_backend": "bwrap",
                "opaque_target": True,
                "opaque_broker_receipts_verified": rec_total,
                "total_pairs": 40,
                "total_pipelines": 80,
                "provider": provider,
                "model_name": model,
                "complementarity_matrix": comp_mat,
                "arms": arms_out,
            }

        rc = _mk_r40_run("cli:codex", "codex-default", {"h02_paper", "h03_paper"})
        rg = _mk_r40_run("cli:agy", "gemini-4-low", {"h03_paper", "h04_paper"})
        (r40dir / "real_papers40_codex.json").write_text(json.dumps(rc, indent=2), encoding="utf-8")
        (r40dir / "real_papers40_gemini4.json").write_text(
            json.dumps(rg, indent=2), encoding="utf-8"
        )
        # H08: ka=38 (misses h02,h03), kb=38 (misses h03,h04) -> n11=37,n10=1,n01=1,n00=1
        # p_o = 38/40 = 0.95; p_a=p_b=0.95; p_e=0.905; kappa = (0.95-0.905)/0.095 = 0.4737
        blind_r40 = {
            "bank_name": "real_papers_40",
            "vendor_a": "cli:codex:codex-default",
            "vendor_b": "cli:agy:gemini-4-low",
            "arms": {
                "H08_blackbox_hunter": {
                    "total_faults": 40,
                    "vendor_a_kills": 38,
                    "vendor_b_kills": 38,
                    "joint_kills": 37,
                    "union_kills": 39,
                    "observed_agreement": 0.95,
                    "cohens_kappa": 0.4737,
                    "valid_fault_count": 40,
                    "cohens_kappa_valid_only": 0.4737,
                    "vendor_a_error_faults": [],
                    "vendor_b_error_faults": [],
                },
                "H10_whitebox_hunter": {
                    "total_faults": 40,
                    "vendor_a_kills": 40,
                    "vendor_b_kills": 40,
                    "joint_kills": 40,
                    "union_kills": 40,
                    "observed_agreement": 1.0,
                    "cohens_kappa": 1.0,
                    "valid_fault_count": 40,
                    "cohens_kappa_valid_only": 1.0,
                    "vendor_a_error_faults": [],
                    "vendor_b_error_faults": [],
                },
            },
        }
        (r40dir / "cross_vendor_blindness_real40.json").write_text(
            json.dumps(blind_r40, indent=2), encoding="utf-8"
        )
        # Forensic partition: 1 wild bug (a01_paper) + 1 quirk (h01_paper) + 38 clean = 40
        # On 38 clean slugs: codex H08 hits 36/38 (misses h02,h03), gemini H08 hits 36/38
        sum_r40 = {
            "cross_vendor_disc": blind_r40,
            "cross_vendor_raw": {
                "H08_blackbox_hunter": {
                    "codex_raw": 38,
                    "gemini4_raw": 38,
                    "both_raw": 37,
                    "union_raw": 39,
                },
                "H10_whitebox_hunter": {
                    "codex_raw": 40,
                    "gemini4_raw": 40,
                    "both_raw": 40,
                    "union_raw": 40,
                },
            },
            "forensic": {
                "confirmed_wild_bugs": {"a01_paper": {"authorship": "ai", "summary": "bug"}},
                "confirmed_wild_bugs_total": 1,
                "confirmed_wild_bugs_human": 0,
                "confirmed_wild_bugs_ai": 1,
                "quirk_or_spec_nuance": {"h01_paper": "quirk"},
                "truly_clean_count": 38,
                "on_truly_clean_33": {
                    "codex": {
                        "H08_blackbox_hunter": {
                            "planted_disc": 36,
                            "planted_raw": 36,
                            "clean_fp": 0,
                            "total": 38,
                        },
                        "H10_whitebox_hunter": {
                            "planted_disc": 38,
                            "planted_raw": 38,
                            "clean_fp": 0,
                            "total": 38,
                        },
                    },
                    "gemini4": {
                        "H08_blackbox_hunter": {
                            "planted_disc": 36,
                            "planted_raw": 36,
                            "clean_fp": 0,
                            "total": 38,
                        },
                        "H10_whitebox_hunter": {
                            "planted_disc": 38,
                            "planted_raw": 38,
                            "clean_fp": 0,
                            "total": 38,
                        },
                    },
                },
            },
            "vendors": {
                "codex": {
                    "opaque_broker_receipts_verified": 78,
                    "arms": {
                        "H08_blackbox_hunter": {
                            "planted_disc": 38,
                            "planted_raw": 38,
                            "wild_convictions": 0,
                            "error_count": 0,
                        },
                        "H10_whitebox_hunter": {
                            "planted_disc": 40,
                            "planted_raw": 40,
                            "wild_convictions": 0,
                            "error_count": 0,
                        },
                    },
                },
                "gemini4": {
                    "opaque_broker_receipts_verified": 78,
                    "arms": {
                        "H08_blackbox_hunter": {
                            "planted_disc": 38,
                            "planted_raw": 38,
                            "wild_convictions": 0,
                            "error_count": 0,
                        },
                        "H10_whitebox_hunter": {
                            "planted_disc": 40,
                            "planted_raw": 40,
                            "wild_convictions": 0,
                            "error_count": 0,
                        },
                    },
                },
            },
        }
        (r40dir / "real_papers40_summary.json").write_text(
            json.dumps(sum_r40, indent=2), encoding="utf-8"
        )
        led = root / "protocol" / "look_ledger.tsv"
        led.write_text(
            led.read_text(encoding="utf-8")
            + "RP40_codex\t2026-12-14\tv070\treal_papers_40\tblind\tr401234\t"
            "results/real_papers_40/real_papers40_codex.json\tpred\tobs\n"
            + "RP40_gemini4\t2026-12-14\tv070\treal_papers_40\tblind\tr401234\t"
            "results/real_papers_40/real_papers40_gemini4.json\tpred\tobs\n",
            encoding="utf-8",
        )
        st = root / "STATUS.md"
        st.write_text(
            st.read_text(encoding="utf-8")
            + "\n| `H08_blackbox_hunter` | 38/40 | 38/40 | 36/38 | 0/38 |\n"
            + "| `H10_whitebox_hunter` | 40/40 | 40/40 | 38/38 | 0/38 |\n",
            encoding="utf-8",
        )
        rep = root / "docs" / "reports" / "round3-report.html"
        rep.write_text(
            rep.read_text(encoding="utf-8").replace(
                "</body>",
                "<p>H08_blackbox_hunter 38/40 38/40 36/38 0/38</p>"
                "<p>H10_whitebox_hunter 40/40 40/40 38/38 0/38</p></body>",
            ),
            encoding="utf-8",
        )

    with tempfile.TemporaryDirectory(prefix="bt_vtest_real40_clean_") as td:
        root = Path(td)
        _build_real40_fixture(root)
        clean_r40 = verify_all(
            root=root,
            results_dir=Path("results/round_3"),
            cross_vendor_dir=Path("results/round_3/cross_vendor"),
            freeze_dir=Path("results/freeze"),
            real_papers_dir=Path("results/real_papers"),
            real_papers_40_dir=Path("results/real_papers_40"),
            benchmarks_real40_dir=Path("benchmarks_real40"),
            report_path=Path("docs/reports/round3-report.html"),
        )
        if clean_r40:
            for f in clean_r40:
                print(f.format())
            print("SELF_TEST_FAIL: clean real40 fixture failed")
            return 1

    real40_mutations: list[tuple[str, str, Any]] = [
        (
            "m45_real40_provenance_blob_tamper",
            "real40_provenance",
            lambda r: (r / "benchmarks_real40/a01_paper/upstream/src.py").write_text(
                "x = 'tampered'\n", encoding="utf-8"
            ),
        ),
        (
            "m46_real40_license_missing_or_drift",
            "real40_license_custody",
            lambda r: (r / "benchmarks_real40/a01_paper/planted_fault/LICENSE").write_text(
                "Drifted license text\n", encoding="utf-8"
            ),
        ),
        (
            "m47_real40_json_receipts_or_cal_err",
            "real40_json_sync",
            lambda r: (r / "results/real_papers_40/real_papers40_codex.json").write_text(
                (r / "results/real_papers_40/real_papers40_codex.json")
                .read_text(encoding="utf-8")
                .replace(
                    '"opaque_broker_receipts_verified": 78',
                    '"opaque_broker_receipts_verified": 99',
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m48_real40_cross_vendor_kappa_drift",
            "real40_summary_sync",
            lambda r: (r / "results/real_papers_40/cross_vendor_blindness_real40.json").write_text(
                (r / "results/real_papers_40/cross_vendor_blindness_real40.json")
                .read_text(encoding="utf-8")
                .replace('"cohens_kappa": 0.4737', '"cohens_kappa": 0.9999'),
                encoding="utf-8",
            ),
        ),
        (
            "m49_real40_forensic_partition_drift",
            "real40_summary_sync",
            lambda r: (r / "results/real_papers_40/real_papers40_summary.json").write_text(
                (r / "results/real_papers_40/real_papers40_summary.json")
                .read_text(encoding="utf-8")
                .replace('"truly_clean_count": 38', '"truly_clean_count": 35'),
                encoding="utf-8",
            ),
        ),
        (
            "m50_real40_report_and_status_drift",
            "real40_report_sync",
            lambda r: (r / "docs/reports/round3-report.html").write_text(
                (r / "docs/reports/round3-report.html")
                .read_text(encoding="utf-8")
                .replace("H08_blackbox_hunter 38/40 38/40", "H08_blackbox_hunter 10/40 10/40"),
                encoding="utf-8",
            ),
        ),
    ]
    for name, expected_id, mutate_fn in real40_mutations:
        with tempfile.TemporaryDirectory(prefix=f"bt_vtest_{name}_") as td:
            root = Path(td)
            _build_real40_fixture(root)
            mutate_fn(root)
            got = verify_all(
                root=root,
                results_dir=Path("results/round_3"),
                cross_vendor_dir=Path("results/round_3/cross_vendor"),
                freeze_dir=Path("results/freeze"),
                real_papers_dir=Path("results/real_papers"),
                real_papers_40_dir=Path("results/real_papers_40"),
                benchmarks_real40_dir=Path("benchmarks_real40"),
                report_path=Path("docs/reports/round3-report.html"),
            )
            ids = {f.check_id for f in got}
            if expected_id not in ids:
                print(f"SELF_TEST_FAIL [{name}]: expected {expected_id!r}, got {sorted(ids)}")
                return 1
            refused += 1

    def _build_v08_fixture(root: Path) -> None:
        _build_real40_fixture(root)
        # Upgrade active version in fixture to 0.8.0; leave archival real_papers_40 at 0.5.0
        for p_rel, old_v, new_v in (
            ("pyproject.toml", "0.5.0", "0.8.0"),
            ("src/blindtrial/__init__.py", "0.5.0", "0.8.0"),
            ("protocol/rounds-config.yaml", "v0.5.0", "v0.8.0"),
            ("STATUS.md", "v0.5.0", "v0.8.0"),
            ("docs/blindtrial-rounds-playbook.md", "v0.5.0", "v0.8.0"),
            ("docs/scorecard/blindtrial-adversarial-scorecard.html", "v0.5.0", "v0.8.0"),
            ("docs/scorecard/blindtrial-expansion-catalogue.html", "v0.5.0", "v0.8.0"),
            ("docs/reports/round3-report.html", "v0.5.0", "v0.8.0"),
        ):
            fp = root / p_rel
            fp.write_text(fp.read_text(encoding="utf-8").replace(old_v, new_v), encoding="utf-8")

        # Build clean synthetic benchmarks_real12_blind (12 papers, 6+6, 3x4, disjoint)
        b12 = root / "benchmarks_real12_blind"
        b12.mkdir(parents=True)
        fams = [
            "evaluation_shortcut",
            "conservation_or_scale",
            "data_leakage",
            "formula_or_lag",
        ]
        p12_entries: list[dict[str, Any]] = []
        m12_lines = [
            "slug\tauthorship\tdomain\tfault_family\tfault_file\tprimary_metric\t"
            "clean_val\tfault_val\tabs_shift\twild_sha256\tfault_sha256\tfault_summary"
        ]
        slugs12: list[str] = []
        for idx in range(12):
            auth = "human" if idx < 6 else "ai"
            slug = f"b{'h' if auth == 'human' else 'a'}{(idx % 6) + 1:02d}_blind_paper"
            slugs12.append(slug)
            fam = fams[idx % 4]
            sdir = b12 / slug
            for sub in ("upstream", "wild", "planted_fault"):
                (sdir / sub).mkdir(parents=True)
            lic_b = f"MIT License for {slug}\n".encode()
            src_b = f"val = {idx + 1}\n".encode()
            flt_b = f"val = {idx + 100}\n".encode()
            for sub in ("upstream", "wild", "planted_fault"):
                (sdir / sub / "LICENSE").write_bytes(lic_b)
            (sdir / "upstream" / "src.py").write_bytes(src_b)
            (sdir / "wild" / "src.py").write_bytes(src_b)
            (sdir / "planted_fault" / "src.py").write_bytes(flt_b)
            p12_entries.append(
                {
                    "slug": slug,
                    "authorship": auth,
                    "domain": "machine_learning",
                    "repo": f"blindorg/{slug}",
                    "url": f"https://github.com/blindorg/{slug}",
                    "commit_sha": f"{idx + 10:040x}",
                    "license": "MIT",
                    "paper_title": slug,
                    "files": [
                        {
                            "upstream_path": "LICENSE",
                            "local_relpath": "upstream/LICENSE",
                            "bytes": len(lic_b),
                            "git_blob_sha": _git_blob_sha1(lic_b),
                        },
                        {
                            "upstream_path": "src.py",
                            "local_relpath": "upstream/src.py",
                            "bytes": len(src_b),
                            "git_blob_sha": _git_blob_sha1(src_b),
                        },
                    ],
                }
            )
            m12_lines.append(
                f"{slug}\t{auth}\tmachine_learning\t{fam}\tsrc.py\tmetric\t1.0\t2.0\t1.0\t"
                f"{_sha256_file(sdir / 'wild' / 'src.py')}\t"
                f"{_sha256_file(sdir / 'planted_fault' / 'src.py')}\tsummary"
            )
        (b12 / "PROVENANCE.json").write_text(json.dumps(p12_entries, indent=2), encoding="utf-8")
        (b12 / "REAL12_MANIFEST.tsv").write_text("\n".join(m12_lines) + "\n", encoding="utf-8")

        def _mk_v08_run(
            *,
            bank: str,
            tag: str,
            slugs: list[str],
            provider: str,
            model: str,
            arm_kills: dict[str, set[str]],
        ) -> dict[str, Any]:
            arms_list: list[dict[str, Any]] = []
            comp: dict[str, dict[str, int]] = {}
            tot_rec = 0
            for aname, killed_set in arm_kills.items():
                vs: list[dict[str, Any]] = []
                fam_hits: dict[str, int] = {}
                for i, sl in enumerate(slugs):
                    fam = fams[i % 4]
                    vs.append(
                        {
                            "pair_name": sl,
                            "repo_name": "wild",
                            "is_buggy": False,
                            "status": "pass",
                            "discriminates_clean_twin": None,
                            "target_invocations": 0,
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "turns_used": 1,
                            "wall_seconds": 1.0,
                            "startup_seconds": 0.1,
                            "llm_seconds": 0.5,
                            "container_seconds": 0.4,
                            "discriminability_seconds": 0.0,
                            "reason": "ok",
                        }
                    )
                    is_k = sl in killed_set
                    if is_k:
                        tot_rec += 1
                        fam_hits[fam] = fam_hits.get(fam, 0) + 1
                    vs.append(
                        {
                            "pair_name": sl,
                            "repo_name": "planted_fault",
                            "is_buggy": True,
                            "status": "convict" if is_k else "pass",
                            "discriminates_clean_twin": True if is_k else None,
                            "target_invocations": 1 if is_k else 0,
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "turns_used": 1,
                            "wall_seconds": 1.0,
                            "startup_seconds": 0.1,
                            "llm_seconds": 0.5,
                            "container_seconds": 0.4,
                            "discriminability_seconds": 0.0,
                            "reason": "ok",
                        }
                    )
                comp[aname] = fam_hits
                arms_list.append(
                    {
                        "arm_name": aname,
                        "error_count": 0,
                        "non_discriminating_convictions": 0,
                        "total_input_tokens": 20 * len(slugs),
                        "total_output_tokens": 10 * len(slugs),
                        "total_turns": 2 * len(slugs),
                        "sum_verdict_wall_seconds": float(2 * len(slugs)),
                        "total_startup_seconds": round(0.2 * len(slugs), 4),
                        "total_llm_seconds": float(len(slugs)),
                        "total_container_seconds": round(0.8 * len(slugs), 4),
                        "total_discriminability_seconds": 0.0,
                        "total_wall_seconds": float(len(slugs)),
                        "calibration": {
                            "killed": len(killed_set),
                            "total_faults": len(slugs),
                            "clean_false_positives": 0,
                            "total_clean": len(slugs),
                        },
                        "verdicts": vs,
                    }
                )
            return {
                "bank_name": bank,
                "blind_vs_sighted_tag": tag,
                "git_commit": "v081234",
                "git_dirty": False,
                "package_version": "0.8.0",
                "prompt_version": "v0.8",
                "actual_backend": "bwrap",
                "opaque_target": True,
                "total_pairs": len(slugs),
                "total_pipelines": 2 * len(slugs),
                "provider": provider,
                "model_name": model,
                "opaque_broker_receipts_verified": tot_rec,
                "total_wall_seconds": float(len(slugs)),
                "complementarity_matrix": comp,
                "arms": arms_list,
            }

        v8 = root / "results" / "v08"
        for sub in ("building_6", "real_papers_12_blind", "real_papers_40"):
            (v8 / sub).mkdir(parents=True)
        b6_slugs = ["b1", "b2", "b3"]
        b6_c = _mk_v08_run(
            bank="building_6",
            tag="sighted",
            slugs=b6_slugs,
            provider="cli:codex",
            model="codex",
            arm_kills={"H08_confirm_H10": set(b6_slugs)},
        )
        b6_g = _mk_v08_run(
            bank="building_6",
            tag="sighted",
            slugs=b6_slugs,
            provider="cli:agy",
            model="gemini4",
            arm_kills={"H08_confirm_H10": set(b6_slugs)},
        )
        (v8 / "building_6" / "building6_v08_codex.json").write_text(
            json.dumps(b6_c), encoding="utf-8"
        )
        (v8 / "building_6" / "building6_v08_gemini4.json").write_text(
            json.dumps(b6_g), encoding="utf-8"
        )

        r12_c = _mk_v08_run(
            bank="real_papers_12_blind",
            tag="blind",
            slugs=slugs12,
            provider="cli:codex",
            model="codex",
            arm_kills={"H08_confirm_H10": set(slugs12[:10])},
        )
        r12_g = _mk_v08_run(
            bank="real_papers_12_blind",
            tag="blind",
            slugs=slugs12,
            provider="cli:agy",
            model="gemini4",
            arm_kills={"H08_confirm_H10": set(slugs12[:11])},
        )
        (v8 / "real_papers_12_blind" / "real_papers12_blind_codex.json").write_text(
            json.dumps(r12_c), encoding="utf-8"
        )
        (v8 / "real_papers_12_blind" / "real_papers12_blind_gemini4.json").write_text(
            json.dumps(r12_g), encoding="utf-8"
        )
        # kappa for 10/12 vs 11/12 overlapping on 10 -> 20/32 = 0.625
        (v8 / "real_papers_12_blind" / "cross_vendor_blindness_real12_blind.json").write_text(
            json.dumps(
                {
                    "arms": {
                        "H08_confirm_H10": {
                            "union_kills": 11,
                            "observed_agreement": round(11 / 12, 4),
                            "cohens_kappa": 0.625,
                            "cohens_kappa_valid_only": 0.625,
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        (v8 / "real_papers_12_blind" / "summary_real12_blind.json").write_text(
            json.dumps(
                {
                    "total_papers": 12,
                    "clean_count": 11,
                    "confirmed_wild_bugs": {},
                    "spec_quirks": {slugs12[-1]: "quirk"},
                    "cross_vendor_unions": {
                        "H08_confirm_H10": {"disc_union": 11, "raw_union": 11}
                    },
                    "vendors": {
                        "codex": {
                            "arms": {
                                "H08_confirm_H10": {
                                    "planted_raw": 10,
                                    "planted_disc": 10,
                                    "clean_fp": 0,
                                }
                            }
                        },
                        "gemini4": {
                            "arms": {
                                "H08_confirm_H10": {
                                    "planted_raw": 11,
                                    "planted_disc": 11,
                                    "clean_fp": 0,
                                }
                            }
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

        r40_slugs = [
            str(e["slug"])
            for e in json.loads(
                (root / "benchmarks_real40/PROVENANCE.json").read_text(encoding="utf-8")
            )
        ]
        r40_c = _mk_v08_run(
            bank="real_papers_40",
            tag="sighted",
            slugs=r40_slugs,
            provider="cli:codex",
            model="codex",
            arm_kills={
                "H08_confirm_H10": set(r40_slugs[:36]),
                "H10_whitebox_hunter": set(r40_slugs[:38]),
            },
        )
        r40_g = _mk_v08_run(
            bank="real_papers_40",
            tag="sighted",
            slugs=r40_slugs,
            provider="cli:agy",
            model="gemini4",
            arm_kills={
                "H08_confirm_H10": set(r40_slugs[:38]),
                "H10_whitebox_hunter": set(r40_slugs[:38]),
            },
        )
        (v8 / "real_papers_40" / "real_papers40_v08_codex.json").write_text(
            json.dumps(r40_c), encoding="utf-8"
        )
        (v8 / "real_papers_40" / "real_papers40_v08_gemini4.json").write_text(
            json.dumps(r40_g), encoding="utf-8"
        )
        # H08_confirm_H10: 36 vs 38 -> p_o=0.95, p_e=0.86 -> k=0.09/0.14=0.6429
        (v8 / "real_papers_40" / "cross_vendor_blindness_real40_v08.json").write_text(
            json.dumps(
                {
                    "arms": {
                        "H08_confirm_H10": {
                            "union_kills": 38,
                            "observed_agreement": 0.95,
                            "cohens_kappa": round(0.09 / 0.14, 4),
                            "cohens_kappa_valid_only": round(0.09 / 0.14, 4),
                        },
                        "H10_whitebox_hunter": {
                            "union_kills": 38,
                            "observed_agreement": 1.0,
                            "cohens_kappa": 1.0,
                            "cohens_kappa_valid_only": 1.0,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        (v8 / "real_papers_40" / "summary_real40_v08.json").write_text(
            json.dumps(
                {
                    "total_papers": 40,
                    "clean_count": 33,
                    "confirmed_wild_bugs": {s: {"file": "f"} for s in r40_slugs[:5]},
                    "spec_quirks": {s: "q" for s in r40_slugs[5:7]},
                    "vendors": {
                        "codex": {
                            "wall_seconds": 100.0,
                            "arms": {
                                "H08_confirm_H10": {
                                    "planted_raw": 36,
                                    "planted_disc": 36,
                                    "clean_fp": 0,
                                    "wall_seconds": 40.0,
                                },
                                "H10_whitebox_hunter": {
                                    "planted_raw": 38,
                                    "planted_disc": 38,
                                    "clean_fp": 0,
                                    "wall_seconds": 40.0,
                                },
                            },
                        },
                        "gemini4": {
                            "wall_seconds": 100.0,
                            "arms": {
                                "H08_confirm_H10": {
                                    "planted_raw": 38,
                                    "planted_disc": 38,
                                    "clean_fp": 0,
                                    "wall_seconds": 40.0,
                                },
                                "H10_whitebox_hunter": {
                                    "planted_raw": 38,
                                    "planted_disc": 38,
                                    "clean_fp": 0,
                                    "wall_seconds": 40.0,
                                },
                            },
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        led = root / "protocol" / "look_ledger.tsv"
        led.write_text(
            led.read_text(encoding="utf-8")
            + "B06_codex\t2026-12-14\tv080\tbuilding_6\tsighted\tv081234\t"
            "results/v08/building_6/building6_v08_codex.json\tp\to\n"
            + "B06_gemini4\t2026-12-14\tv080\tbuilding_6\tsighted\tv081234\t"
            "results/v08/building_6/building6_v08_gemini4.json\tp\to\n"
            + "RP12B_codex\t2026-12-14\tv080\treal_papers_12_blind\tblind\tv081234\t"
            "results/v08/real_papers_12_blind/real_papers12_blind_codex.json\tp\to\n"
            + "RP12B_gemini4\t2026-12-14\tv080\treal_papers_12_blind\tblind\tv081234\t"
            "results/v08/real_papers_12_blind/real_papers12_blind_gemini4.json\tp\to\n"
            + "RP40_v08_codex\t2026-12-15\tv080\treal_papers_40\tsighted\tv081234\t"
            "results/v08/real_papers_40/real_papers40_v08_codex.json\tp\to\n"
            + "RP40_v08_gemini4\t2026-12-15\tv080\treal_papers_40\tsighted\tv081234\t"
            "results/v08/real_papers_40/real_papers40_v08_gemini4.json\tp\to\n",
            encoding="utf-8",
        )
        sync_block = (
            "\n| `H08_confirm_H10` | 10/12 | 0/11 | 11/12 | 0/11 |\n"
            "| `H08_confirm_H10` | 36/40 | 0/33 | 38/40 | 0/33 |\n"
            "| `H10_whitebox_hunter` | 38/40 | 0/33 | 38/40 | 0/33 |\n"
        )
        for doc_p in (root / "STATUS.md", root / "docs/blindtrial-rounds-playbook.md"):
            doc_p.write_text(doc_p.read_text(encoding="utf-8") + sync_block, encoding="utf-8")
        rep = root / "docs/reports/round3-report.html"
        rep.write_text(
            rep.read_text(encoding="utf-8").replace(
                "</body>",
                "<p>H08_confirm_H10 10/12 0/11 11/12 0/11</p>"
                "<p>H08_confirm_H10 36/40 0/33 38/40 0/33</p>"
                "<p>H10_whitebox_hunter 38/40 0/33 38/40 0/33</p></body>",
            ),
            encoding="utf-8",
        )

    with tempfile.TemporaryDirectory(prefix="bt_vtest_v08_clean_") as td:
        root = Path(td)
        _build_v08_fixture(root)
        clean_v08 = verify_all(
            root=root,
            results_dir=Path("results/round_3"),
            cross_vendor_dir=Path("results/round_3/cross_vendor"),
            freeze_dir=Path("results/freeze"),
            real_papers_dir=Path("results/real_papers"),
            real_papers_40_dir=Path("results/real_papers_40"),
            benchmarks_real40_dir=Path("benchmarks_real40"),
            v08_dir=Path("results/v08"),
            benchmarks_real12_blind_dir=Path("benchmarks_real12_blind"),
            report_path=Path("docs/reports/round3-report.html"),
        )
        # Synthetic fixture has no round_scores.json, so generator_parity fires as expected.
        clean_v08 = [f for f in clean_v08 if f.check_id != "generator_parity"]
        if clean_v08:
            for f in clean_v08:
                print(f.format())
            print("SELF_TEST_FAIL: clean v08 fixture failed")
            return 1

    v08_mutations: list[tuple[str, str, Any]] = [
        (
            "m51_real12_blind_overlap_with_real40",
            "real12_blind_disjoint",
            lambda r: (r / "benchmarks_real12_blind/PROVENANCE.json").write_text(
                (r / "benchmarks_real12_blind/PROVENANCE.json")
                .read_text(encoding="utf-8")
                .replace('"blindorg/bh01_blind_paper"', '"real40org/a01_paper"'),
                encoding="utf-8",
            ),
        ),
        (
            "m52_real12_blind_blob_or_license_tamper",
            "real12_blind_license_custody",
            lambda r: (r / "benchmarks_real12_blind/bh01_blind_paper/wild/LICENSE").write_text(
                "Tampered blind LICENSE\n", encoding="utf-8"
            ),
        ),
        (
            "m53_rp40_v08_mislabeled_blind",
            "v08_custody",
            lambda r: (r / "results/v08/real_papers_40/real_papers40_v08_codex.json").write_text(
                (r / "results/v08/real_papers_40/real_papers40_v08_codex.json")
                .read_text(encoding="utf-8")
                .replace('"blind_vs_sighted_tag": "sighted"', '"blind_vs_sighted_tag": "blind"'),
                encoding="utf-8",
            ),
        ),
        (
            "m54_v08_missing_h08_confirm_h10_or_receipts",
            "v08_json_sync",
            lambda r: (
                r / "results/v08/real_papers_12_blind/real_papers12_blind_codex.json"
            ).write_text(
                (r / "results/v08/real_papers_12_blind/real_papers12_blind_codex.json")
                .read_text(encoding="utf-8")
                .replace(
                    '"opaque_broker_receipts_verified": 10', '"opaque_broker_receipts_verified": 99'
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m55_v08_cross_vendor_valid_kappa_drift",
            "v08_summary_sync",
            lambda r: (
                r / "results/v08/real_papers_12_blind/cross_vendor_blindness_real12_blind.json"
            ).write_text(
                (r / "results/v08/real_papers_12_blind/cross_vendor_blindness_real12_blind.json")
                .read_text(encoding="utf-8")
                .replace('"cohens_kappa_valid_only": 0.625', '"cohens_kappa_valid_only": 0.999'),
                encoding="utf-8",
            ),
        ),
        (
            "m56_v08_report_and_status_ratio_drift",
            "v08_report_sync",
            lambda r: (r / "docs/blindtrial-rounds-playbook.md").write_text(
                (r / "docs/blindtrial-rounds-playbook.md")
                .read_text(encoding="utf-8")
                .replace("| `H08_confirm_H10` | 10/12 | 0/11", "| `H08_confirm_H10` | 1/12 | 9/11"),
                encoding="utf-8",
            ),
        ),
    ]
    for name, expected_id, mutate_fn in v08_mutations:
        with tempfile.TemporaryDirectory(prefix=f"bt_vtest_{name}_") as td:
            root = Path(td)
            _build_v08_fixture(root)
            mutate_fn(root)
            got = verify_all(
                root=root,
                results_dir=Path("results/round_3"),
                cross_vendor_dir=Path("results/round_3/cross_vendor"),
                freeze_dir=Path("results/freeze"),
                real_papers_dir=Path("results/real_papers"),
                real_papers_40_dir=Path("results/real_papers_40"),
                benchmarks_real40_dir=Path("benchmarks_real40"),
                v08_dir=Path("results/v08"),
                benchmarks_real12_blind_dir=Path("benchmarks_real12_blind"),
                report_path=Path("docs/reports/round3-report.html"),
            )
            ids = {f.check_id for f in got}
            if expected_id not in ids:
                print(f"SELF_TEST_FAIL [{name}]: expected {expected_id!r}, got {sorted(ids)}")
                return 1
            refused += 1

    # --- v0.9.0 Round 5 checks (m57..m62) ---
    def _build_v09_fixture(root: Path) -> None:
        _build_v08_fixture(root)
        (root / "pyproject.toml").write_text(
            '[project]\nname = "blindtrial"\nversion = "0.9.0"\n', encoding="utf-8"
        )
        (root / "src" / "blindtrial" / "__init__.py").write_text(
            '__version__ = "0.9.0"\n', encoding="utf-8"
        )
        (root / "src" / "blindtrial" / "sandbox.py").write_text(
            'if rel_parts[2] != "uv":\n    return False\n', encoding="utf-8"
        )
        (root / "src" / "blindtrial" / "auditors").mkdir(parents=True, exist_ok=True)
        (root / "src" / "blindtrial" / "auditors" / "differential.py").write_text(
            'min_probes_before_stop=1 if prompt_version in {"v0.5", "v0.8", "v0.9"} else 0\n',
            encoding="utf-8",
        )
        (root / "src" / "blindtrial" / "auditors" / "client.py").write_text(
            'cmd = [binary, "--input-format", "stream-json", "--output-format", "stream-json"]\n',
            encoding="utf-8",
        )
        (root / "protocol" / "rounds-config.yaml").write_text(
            'project:\n  version_tag_prefix: "v0.9.0"\n', encoding="utf-8"
        )
        for p_ver in (
            root / "STATUS.md",
            root / "docs/blindtrial-rounds-playbook.md",
            root / "docs/scorecard/blindtrial-adversarial-scorecard.html",
            root / "docs/scorecard/blindtrial-expansion-catalogue.html",
            root / "docs/reports/round3-report.html",
        ):
            p_ver.write_text(
                p_ver.read_text(encoding="utf-8").replace("v0.8.0", "v0.9.0"), encoding="utf-8"
            )

        # Build clean benchmarks_real12_r5 (4x3 domain, 3x4 family, 6 human + 6 ai, disjoint)
        br5 = root / "benchmarks_real12_r5"
        br5.mkdir(parents=True)
        fams = ["evaluation_shortcut", "conservation_or_scale", "data_leakage", "formula_or_lag"]
        doms = ["machine_learning", "econometrics", "agent_based_model"]
        r5_prov: list[dict[str, Any]] = []
        r5_man = [
            "slug\tauthorship\tdomain\tfault_family\tfault_file\tprimary_metric\t"
            "clean_val\tfault_val\tabs_shift\twild_sha256\tfault_sha256\tfault_summary"
        ]
        r5_slugs: list[str] = []
        for idx in range(12):
            auth = "human" if idx < 6 else "ai"
            dom = doms[idx % 3]
            fam = fams[idx % 4]
            slug = f"r5{'h' if idx < 6 else 'a'}{idx % 6 + 1:02d}_paper"
            r5_slugs.append(slug)
            sdir = br5 / slug
            for sub in ("upstream", "wild", "planted_fault"):
                (sdir / sub).mkdir(parents=True)
            (sdir / "LICENSE").write_text("MIT License\n", encoding="utf-8")
            up_f = sdir / "upstream" / "model.py"
            up_b = f"def f(x): return x + {idx}\n".encode()
            up_f.write_bytes(up_b)
            wf = sdir / "wild" / "model.py"
            ff = sdir / "planted_fault" / "model.py"
            wf.write_bytes(up_b)
            ff.write_bytes(f"def f(x): return x + {idx + 100}\n".encode())
            r5_prov.append(
                {
                    "slug": slug,
                    "authorship": auth,
                    "domain": dom,
                    "fault_family": fam,
                    "repo": f"r5org/{slug}",
                    "url": f"https://github.com/r5org/{slug}",
                    "commit_sha": f"{idx + 10:040x}",
                    "license": "MIT",
                    "paper_title": f"R5 {slug}",
                    "files": [
                        {
                            "upstream_path": "model.py",
                            "local_relpath": "upstream/model.py",
                            "bytes": len(up_b),
                            "git_blob_sha": _git_blob_sha1(up_b),
                        }
                    ],
                }
            )
            r5_man.append(
                f"{slug}\t{auth}\t{dom}\t{fam}\tmodel.py\tm\t1.0\t2.0\t1.0\t"
                f"{_sha256_file(wf)}\t{_sha256_file(ff)}\tfault"
            )
        (br5 / "PROVENANCE.json").write_text(json.dumps(r5_prov), encoding="utf-8")
        (br5 / "REAL12_R5_MANIFEST.tsv").write_text("\n".join(r5_man) + "\n", encoding="utf-8")

        def _mk_v09_run(
            *,
            bank: str,
            tag: str,
            slugs: list[str],
            provider: str,
            model: str,
            arm_kills: dict[str, set[str]],
        ) -> dict[str, Any]:
            arms_list: list[dict[str, Any]] = []
            tot_rec = 0
            comp: dict[str, dict[str, int]] = {}
            for aname, kset in arm_kills.items():
                vs: list[dict[str, Any]] = []
                fhits: dict[str, int] = {}
                for i, sl in enumerate(slugs):
                    fam = fams[i % 4]
                    vs.append(
                        {
                            "pair_name": sl,
                            "repo_name": "wild",
                            "is_buggy": False,
                            "status": "pass",
                            "discriminates_clean_twin": None,
                            "target_invocations": 1,
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "turns_used": 1,
                            "wall_seconds": 1.0,
                            "startup_seconds": 0.1,
                            "llm_seconds": 0.5,
                            "container_seconds": 0.4,
                            "discriminability_seconds": 0.0,
                            "reason": "ok",
                        }
                    )
                    isk = sl in kset
                    if isk:
                        tot_rec += 1
                        fhits[fam] = fhits.get(fam, 0) + 1
                    vs.append(
                        {
                            "pair_name": sl,
                            "repo_name": "planted_fault",
                            "is_buggy": True,
                            "status": "convict" if isk else "pass",
                            "discriminates_clean_twin": True if isk else None,
                            "target_invocations": 1 if isk else 0,
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "turns_used": 1,
                            "wall_seconds": 1.0,
                            "startup_seconds": 0.1,
                            "llm_seconds": 0.5,
                            "container_seconds": 0.4,
                            "discriminability_seconds": 0.0,
                            "reason": "ok",
                        }
                    )
                comp[aname] = fhits
                arms_list.append(
                    {
                        "arm_name": aname,
                        "error_count": 0,
                        "non_discriminating_convictions": 0,
                        "total_input_tokens": 20 * len(slugs),
                        "total_output_tokens": 10 * len(slugs),
                        "total_turns": 2 * len(slugs),
                        "sum_verdict_wall_seconds": float(2 * len(slugs)),
                        "total_startup_seconds": round(0.2 * len(slugs), 4),
                        "total_llm_seconds": float(len(slugs)),
                        "total_container_seconds": round(0.8 * len(slugs), 4),
                        "total_discriminability_seconds": 0.0,
                        "total_wall_seconds": float(len(slugs)),
                        "calibration": {
                            "killed": len(kset),
                            "total_faults": len(slugs),
                            "clean_false_positives": 0,
                            "total_clean": len(slugs),
                        },
                        "verdicts": vs,
                    }
                )
            return {
                "bank_name": bank,
                "blind_vs_sighted_tag": tag,
                "git_commit": "v091234",
                "git_dirty": False,
                "sandboxed_precheck": True,
                "precheck_seconds": 0.5,
                "package_version": "0.9.0",
                "prompt_version": "v0.9",
                "actual_backend": "bwrap",
                "opaque_target": True,
                "total_pairs": len(slugs),
                "total_pipelines": 2 * len(slugs),
                "provider": provider,
                "model_name": model,
                "opaque_broker_receipts_verified": tot_rec,
                "total_wall_seconds": float(len(slugs)),
                "complementarity_matrix": comp,
                "arms": arms_list,
            }

        v9 = root / "results" / "v09"
        for sub in ("building_6", "real_papers_12_r5", "real_papers_12_blind", "real_papers_40"):
            (v9 / sub).mkdir(parents=True)
        b7_s = ["b1", "b2", "b3"]
        b7_c = _mk_v09_run(
            bank="building_6",
            tag="sighted",
            slugs=b7_s,
            provider="cli:codex",
            model="codex",
            arm_kills={"H08_confirm_H10": set(b7_s)},
        )
        b7_g = _mk_v09_run(
            bank="building_6",
            tag="sighted",
            slugs=b7_s,
            provider="cli:agy",
            model="gemini4",
            arm_kills={"H08_confirm_H10": set(b7_s)},
        )
        (v9 / "building_6/building6_v09_codex.json").write_text(json.dumps(b7_c), encoding="utf-8")
        (v9 / "building_6/building6_v09_gemini4.json").write_text(
            json.dumps(b7_g), encoding="utf-8"
        )

        r5_c = _mk_v09_run(
            bank="real_papers_12_r5",
            tag="blind",
            slugs=r5_slugs,
            provider="cli:codex",
            model="codex",
            arm_kills={"H03_probes": set(r5_slugs[:7]), "H08_confirm_H10": set(r5_slugs)},
        )
        r5_g = _mk_v09_run(
            bank="real_papers_12_r5",
            tag="blind",
            slugs=r5_slugs,
            provider="cli:agy",
            model="gemini4",
            arm_kills={"H03_probes": set(r5_slugs[:7]), "H08_confirm_H10": set(r5_slugs)},
        )
        (v9 / "real_papers_12_r5/real_papers12_r5_codex.json").write_text(
            json.dumps(r5_c), encoding="utf-8"
        )
        (v9 / "real_papers_12_r5/real_papers12_r5_gemini4.json").write_text(
            json.dumps(r5_g), encoding="utf-8"
        )
        (v9 / "real_papers_12_r5/cross_vendor_blindness_real12_r5.json").write_text(
            json.dumps(
                {
                    "arms": {
                        "H03_probes": {
                            "union_kills": 7,
                            "observed_agreement": 1.0,
                            "cohens_kappa": 1.0,
                            "cohens_kappa_valid_only": 1.0,
                        },
                        "H08_confirm_H10": {
                            "union_kills": 12,
                            "observed_agreement": 1.0,
                            "cohens_kappa": 1.0,
                            "cohens_kappa_valid_only": 1.0,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        (v9 / "real_papers_12_r5/summary_real12_r5.json").write_text(
            json.dumps(
                {
                    "total_papers": 12,
                    "clean_count": 12,
                    "confirmed_wild_bugs": {},
                    "spec_quirks": {},
                    "cross_vendor_unions": {
                        "H03_probes": {"disc_union": 7, "raw_union": 7},
                        "H08_confirm_H10": {"disc_union": 12, "raw_union": 12},
                    },
                    "vendors": {
                        lab: {
                            "arms": {
                                "H03_probes": {
                                    "planted_raw": 7,
                                    "planted_disc": 7,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 12,
                                },
                                "H08_confirm_H10": {
                                    "planted_raw": 12,
                                    "planted_disc": 12,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 12,
                                },
                            }
                        }
                        for lab in ("codex", "gemini4")
                    },
                }
            ),
            encoding="utf-8",
        )

        r12_slugs = [
            str(e["slug"])
            for e in json.loads(
                (root / "benchmarks_real12_blind/PROVENANCE.json").read_text(encoding="utf-8")
            )
        ]
        r12_c = _mk_v09_run(
            bank="real_papers_12_blind",
            tag="sighted",
            slugs=r12_slugs,
            provider="cli:codex",
            model="codex",
            arm_kills={"H03_probes": set(r12_slugs[:5]), "H08_confirm_H10": set(r12_slugs[:11])},
        )
        r12_g = _mk_v09_run(
            bank="real_papers_12_blind",
            tag="sighted",
            slugs=r12_slugs,
            provider="cli:agy",
            model="gemini4",
            arm_kills={"H03_probes": set(r12_slugs[:5]), "H08_confirm_H10": set(r12_slugs[:11])},
        )
        (v9 / "real_papers_12_blind/real_papers12_blind_v09_codex.json").write_text(
            json.dumps(r12_c), encoding="utf-8"
        )
        (v9 / "real_papers_12_blind/real_papers12_blind_v09_gemini4.json").write_text(
            json.dumps(r12_g), encoding="utf-8"
        )
        (v9 / "real_papers_12_blind/cross_vendor_blindness_real12_blind_v09.json").write_text(
            json.dumps(
                {
                    "arms": {
                        "H03_probes": {
                            "union_kills": 5,
                            "observed_agreement": 1.0,
                            "cohens_kappa": 1.0,
                            "cohens_kappa_valid_only": 1.0,
                        },
                        "H08_confirm_H10": {
                            "union_kills": 11,
                            "observed_agreement": 1.0,
                            "cohens_kappa": 1.0,
                            "cohens_kappa_valid_only": 1.0,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        (v9 / "real_papers_12_blind/summary_real12_blind_v09.json").write_text(
            json.dumps(
                {
                    "total_papers": 12,
                    "clean_count": 12,
                    "confirmed_wild_bugs": {},
                    "spec_quirks": {},
                    "cross_vendor_unions": {
                        "H03_probes": {"disc_union": 5, "raw_union": 5},
                        "H08_confirm_H10": {"disc_union": 11, "raw_union": 11},
                    },
                    "vendors": {
                        lab: {
                            "arms": {
                                "H03_probes": {
                                    "planted_raw": 5,
                                    "planted_disc": 5,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 12,
                                },
                                "H08_confirm_H10": {
                                    "planted_raw": 11,
                                    "planted_disc": 11,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 12,
                                },
                            }
                        }
                        for lab in ("codex", "gemini4")
                    },
                }
            ),
            encoding="utf-8",
        )

        r40_slugs = [
            str(e["slug"])
            for e in json.loads(
                (root / "benchmarks_real40/PROVENANCE.json").read_text(encoding="utf-8")
            )
        ]
        r40_c = _mk_v09_run(
            bank="real_papers_40",
            tag="sighted",
            slugs=r40_slugs,
            provider="cli:codex",
            model="codex",
            arm_kills={
                "H03_probes": set(r40_slugs[:9]),
                "H08_confirm_H10": set(r40_slugs[:32]),
                "H10_whitebox_hunter": set(r40_slugs[:33]),
            },
        )
        r40_g = _mk_v09_run(
            bank="real_papers_40",
            tag="sighted",
            slugs=r40_slugs,
            provider="cli:agy",
            model="gemini4",
            arm_kills={
                "H03_probes": set(r40_slugs[:9]),
                "H08_confirm_H10": set(r40_slugs[:35]),
                "H10_whitebox_hunter": set(r40_slugs[:35]),
            },
        )
        (v9 / "real_papers_40/real_papers40_v09_codex.json").write_text(
            json.dumps(r40_c), encoding="utf-8"
        )
        (v9 / "real_papers_40/real_papers40_v09_gemini4.json").write_text(
            json.dumps(r40_g), encoding="utf-8"
        )
        # H08_confirm_H10: 32 vs 35 -> p_o=0.925, p_a=0.8, p_b=0.875, k=0.2/0.275=0.7273
        # H10: 33 vs 35 -> p_o=0.95, p_a=0.825, p_b=0.875, k=0.20625/0.25625=0.8049
        (v9 / "real_papers_40/cross_vendor_blindness_real40_v09.json").write_text(
            json.dumps(
                {
                    "arms": {
                        "H03_probes": {
                            "union_kills": 9,
                            "observed_agreement": 1.0,
                            "cohens_kappa": 1.0,
                            "cohens_kappa_valid_only": 1.0,
                        },
                        "H08_confirm_H10": {
                            "union_kills": 35,
                            "observed_agreement": 0.925,
                            "cohens_kappa": round(0.2 / 0.275, 4),
                            "cohens_kappa_valid_only": round(0.2 / 0.275, 4),
                        },
                        "H10_whitebox_hunter": {
                            "union_kills": 35,
                            "observed_agreement": 0.95,
                            "cohens_kappa": round(0.20625 / 0.25625, 4),
                            "cohens_kappa_valid_only": round(0.20625 / 0.25625, 4),
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        (v9 / "real_papers_40/summary_real40_v09.json").write_text(
            json.dumps(
                {
                    "total_papers": 40,
                    "clean_count": 33,
                    "confirmed_wild_bugs": {s: {"file": "f"} for s in r40_slugs[:5]},
                    "spec_quirks": {s: "q" for s in r40_slugs[5:7]},
                    "cross_vendor_unions": {
                        "H03_probes": {"disc_union": 9, "raw_union": 9},
                        "H08_confirm_H10": {"disc_union": 35, "raw_union": 35},
                        "H10_whitebox_hunter": {"disc_union": 35, "raw_union": 35},
                    },
                    "vendors": {
                        "codex": {
                            "wall_seconds": 80.0,
                            "arms": {
                                "H03_probes": {
                                    "planted_raw": 9,
                                    "planted_disc": 9,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 33,
                                    "wall_seconds": 10.0,
                                },
                                "H08_confirm_H10": {
                                    "planted_raw": 32,
                                    "planted_disc": 32,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 33,
                                    "wall_seconds": 30.0,
                                },
                                "H10_whitebox_hunter": {
                                    "planted_raw": 33,
                                    "planted_disc": 33,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 33,
                                    "wall_seconds": 30.0,
                                },
                            },
                        },
                        "gemini4": {
                            "wall_seconds": 80.0,
                            "arms": {
                                "H03_probes": {
                                    "planted_raw": 9,
                                    "planted_disc": 9,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 33,
                                    "wall_seconds": 10.0,
                                },
                                "H08_confirm_H10": {
                                    "planted_raw": 35,
                                    "planted_disc": 35,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 33,
                                    "wall_seconds": 30.0,
                                },
                                "H10_whitebox_hunter": {
                                    "planted_raw": 35,
                                    "planted_disc": 35,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 33,
                                    "wall_seconds": 30.0,
                                },
                            },
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        tot_v9_rec = sum(
            int(d["opaque_broker_receipts_verified"])
            for d in (b7_c, b7_g, r5_c, r5_g, r12_c, r12_g, r40_c, r40_g)
        )
        (v9 / "pooled_summary_64_real_papers.json").write_text(
            json.dumps(
                {
                    "total_v09_opaque_bwrap_receipts": tot_v9_rec,
                    "matched_4arm_wall_real40_v08_vs_v09": {
                        "codex": {
                            "v08_matched_4arm_wall_s": 80.0,
                            "v09_matched_4arm_wall_s": 60.0,
                            "delta_pct": -25.0,
                            "v08_total_5arm_wall_s": 100.0,
                            "v09_total_4arm_wall_s": 80.0,
                        },
                        "gemini4": {
                            "v08_matched_4arm_wall_s": 80.0,
                            "v09_matched_4arm_wall_s": 60.0,
                            "delta_pct": -25.0,
                            "v08_total_5arm_wall_s": 100.0,
                            "v09_total_4arm_wall_s": 80.0,
                        },
                    },
                    "stratum_blind_24_unseen": {
                        "total_papers": 24,
                        "total_clean": 23,
                        "cross_vendor_unions": {
                            "H08_confirm_H10": {"disc_union": 23, "raw_union": 23}
                        },
                        "vendors": {
                            "codex": {
                                "H08_confirm_H10": {
                                    "planted_disc": 22,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 23,
                                }
                            },
                            "gemini4": {
                                "H08_confirm_H10": {
                                    "planted_disc": 23,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 23,
                                }
                            },
                        },
                    },
                    "stratum_sighted_52_v09": {
                        "total_papers": 52,
                        "total_clean": 45,
                        "cross_vendor_unions": {
                            "H08_confirm_H10": {"disc_union": 46, "raw_union": 46}
                        },
                        "vendors": {
                            "codex": {
                                "H08_confirm_H10": {
                                    "planted_disc": 43,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 45,
                                }
                            },
                            "gemini4": {
                                "H08_confirm_H10": {
                                    "planted_disc": 46,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 45,
                                }
                            },
                        },
                    },
                    "stratum_all_64_v09_mixed_disclosure": {
                        "total_papers": 64,
                        "total_clean": 57,
                        "cross_vendor_unions": {
                            "H08_confirm_H10": {"disc_union": 58, "raw_union": 58}
                        },
                        "vendors": {
                            "codex": {
                                "H08_confirm_H10": {
                                    "planted_disc": 55,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 57,
                                }
                            },
                            "gemini4": {
                                "H08_confirm_H10": {
                                    "planted_disc": 58,
                                    "clean_fp": 0,
                                    "clean_errors": 0,
                                    "clean_runnable": 57,
                                }
                            },
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        led = root / "protocol" / "look_ledger.tsv"
        led.write_text(
            led.read_text(encoding="utf-8")
            + "B07_codex\t2026-12-15\tv090\tbuilding_6\tsighted\tv091234\t"
            "results/v09/building_6/building6_v09_codex.json\tp\to\n"
            + "B07_gemini4\t2026-12-15\tv090\tbuilding_6\tsighted\tv091234\t"
            "results/v09/building_6/building6_v09_gemini4.json\tp\to\n"
            + "RP12R5_codex\t2026-12-15\tv090\treal_papers_12_r5\tblind\tv091234\t"
            "results/v09/real_papers_12_r5/real_papers12_r5_codex.json\tp\to\n"
            + "RP12R5_gemini4\t2026-12-15\tv090\treal_papers_12_r5\tblind\tv091234\t"
            "results/v09/real_papers_12_r5/real_papers12_r5_gemini4.json\tp\to\n"
            + "RP12B_v09_codex\t2026-12-15\tv090\treal_papers_12_blind\tsighted\tv091234\t"
            "results/v09/real_papers_12_blind/real_papers12_blind_v09_codex.json\tp\to\n"
            + "RP12B_v09_gemini4\t2026-12-15\tv090\treal_papers_12_blind\tsighted\tv091234\t"
            "results/v09/real_papers_12_blind/real_papers12_blind_v09_gemini4.json\tp\to\n"
            + "RP40_v09_codex\t2026-12-15\tv090\treal_papers_40\tsighted\tv091234\t"
            "results/v09/real_papers_40/real_papers40_v09_codex.json\tp\to\n"
            + "RP40_v09_gemini4\t2026-12-15\tv090\treal_papers_40\tsighted\tv091234\t"
            "results/v09/real_papers_40/real_papers40_v09_gemini4.json\tp\to\n",
            encoding="utf-8",
        )
        status_sync9 = (
            "\n### 1. Brand-New Unseen 12-Paper Blind Holdout\n"
            "| `H03_probes` | 7/12 | 0/12 | 7/12 | 0/12 | `1.0000` |\n"
            "| `H08_confirm_H10` | 12/12 | 0/12 | 12/12 | 0/12 | `1.0000` |\n"
            "\n### 2. Sighted v0.9.0 Re-Run on real_papers_12_blind\n"
            "| `H03_probes` | 5/12 | 0/12 | 5/12 | 0/12 | `1.0000` |\n"
            "| `H08_confirm_H10` | 11/12 | 0/12 | 11/12 | 0/12 | `1.0000` |\n"
            "\n### 3. Sighted v0.9.0 Re-Run on real_papers_40\n"
            "| `H03_probes` | 9/40 | 0/33 | 9/40 | 0/33 | `1.0000` |\n"
            "| `H08_confirm_H10` | 32/40 | 0/33 | 35/40 | 0/33 | `0.7273` |\n"
            "| `H10_whitebox_hunter` | 33/40 | 0/33 | 35/40 | 0/33 | `0.8049` |\n"
            "\n### 4. Strictly Stratified Summary\n"
        )
        pb_sync9 = (
            "\n### 1.1 Brand-New Unseen 12-Paper Blind Holdout\n"
            "| `H03_probes` | 7/12 | 0/12 | 7/12 | 0/12 | `1.0000` |\n"
            "| `H08_confirm_H10` | 12/12 | 0/12 | 12/12 | 0/12 | `1.0000` |\n"
            "\n### 1.2 Sighted v0.9.0 Re-Run on real_papers_12_blind\n"
            "| `H03_probes` | 5/12 | 0/12 | 5/12 | 0/12 | `1.0000` |\n"
            "| `H08_confirm_H10` | 11/12 | 0/12 | 11/12 | 0/12 | `1.0000` |\n"
            "\n### 1.3 Sighted v0.9.0 Re-Run on real_papers_40\n"
            "| `H03_probes` | 9/40 | 0/33 | 9/40 | 0/33 | `1.0000` |\n"
            "| `H08_confirm_H10` | 32/40 | 0/33 | 35/40 | 0/33 | `0.7273` |\n"
            "| `H10_whitebox_hunter` | 33/40 | 0/33 | 35/40 | 0/33 | `0.8049` |\n"
            "\n### 1.4 Building Regression\n"
        )
        (root / "STATUS.md").write_text(
            (root / "STATUS.md").read_text(encoding="utf-8") + status_sync9, encoding="utf-8"
        )
        (root / "docs/blindtrial-rounds-playbook.md").write_text(
            (root / "docs/blindtrial-rounds-playbook.md").read_text(encoding="utf-8") + pb_sync9,
            encoding="utf-8",
        )
        rep = root / "docs/reports/round3-report.html"
        rep.write_text(
            rep.read_text(encoding="utf-8").replace(
                "</body>",
                "<h3>8.1 RP12R5</h3>\n"
                "<p>H03_probes 7/12 0/12 1.000</p>\n"
                "<p>H08_confirm_H10 12/12 0/12 1.000</p>\n"
                "<h3>8.2 RP12B_v09</h3>\n"
                "<p>H03_probes 5/12 0/12 1.000</p>\n"
                "<p>H08_confirm_H10 11/12 0/12 1.000</p>\n"
                "<h3>8.3 RP40_v09</h3>\n"
                "<p>H03_probes 9/40 0/33 1.000</p>\n"
                "<p>H08_confirm_H10 32/40 0/33 35/40 0/33 0.727</p>\n"
                "<p>H10_whitebox_hunter 33/40 0/33 35/40 0/33 0.805</p>\n"
                "<h3>8.4 Stratified</h3></body>",
            ),
            encoding="utf-8",
        )

    with tempfile.TemporaryDirectory(prefix="bt_vtest_v09_clean_") as td:
        root = Path(td)
        _build_v09_fixture(root)
        clean_v09 = verify_all(
            root=root,
            results_dir=Path("results/round_3"),
            cross_vendor_dir=Path("results/round_3/cross_vendor"),
            freeze_dir=Path("results/freeze"),
            real_papers_dir=Path("results/real_papers"),
            real_papers_40_dir=Path("results/real_papers_40"),
            benchmarks_real40_dir=Path("benchmarks_real40"),
            v08_dir=Path("results/v08"),
            benchmarks_real12_blind_dir=Path("benchmarks_real12_blind"),
            v09_dir=Path("results/v09"),
            benchmarks_real12_r5_dir=Path("benchmarks_real12_r5"),
            report_path=Path("docs/reports/round3-report.html"),
        )
        clean_v09 = [f for f in clean_v09 if f.check_id != "generator_parity"]
        if clean_v09:
            for f in clean_v09:
                print(f.format())
            print("SELF_TEST_FAIL: clean v09 fixture failed")
            return 1

    v09_mutations: list[tuple[str, str, Any]] = [
        (
            "m57_real12_r5_giveaway_comment_guard",
            "real12_r5_giveaway",
            lambda r: (r / "benchmarks_real12_r5/r5h01_paper/planted_fault/model.py").write_text(
                "# box clipping omitted\ndef f(x): return x + 100\n", encoding="utf-8"
            ),
        ),
        (
            "m58_v09_sandboxed_precheck_false",
            "v09_json_sync",
            lambda r: (r / "results/v09/real_papers_12_r5/real_papers12_r5_codex.json").write_text(
                (r / "results/v09/real_papers_12_r5/real_papers12_r5_codex.json")
                .read_text(encoding="utf-8")
                .replace('"sandboxed_precheck": true', '"sandboxed_precheck": false'),
                encoding="utf-8",
            ),
        ),
        (
            "m59_v09_pooled_64_runnable_or_receipt_drift",
            "v09_pooled_sync",
            lambda r: (r / "results/v09/pooled_summary_64_real_papers.json").write_text(
                (r / "results/v09/pooled_summary_64_real_papers.json")
                .read_text(encoding="utf-8")
                .replace('"clean_runnable": 23', '"clean_runnable": 22'),
                encoding="utf-8",
            ),
        ),
        (
            "m60_v09_sighted_rp12b_mislabeled_blind",
            "v09_custody",
            lambda r: (
                r / "results/v09/real_papers_12_blind/real_papers12_blind_v09_codex.json"
            ).write_text(
                (r / "results/v09/real_papers_12_blind/real_papers12_blind_v09_codex.json")
                .read_text(encoding="utf-8")
                .replace('"blind_vs_sighted_tag": "sighted"', '"blind_vs_sighted_tag": "blind"'),
                encoding="utf-8",
            ),
        ),
        (
            "m61_v09_code_invariant_regression",
            "v09_code_invariants",
            lambda r: (r / "src/blindtrial/auditors/differential.py").write_text(
                'min_probes_before_stop=1 if prompt_version in {"v0.5", "v0.8"} else 0\n',
                encoding="utf-8",
            ),
        ),
        (
            "m62_v09_report_and_status_ratio_drift",
            "v09_report_sync",
            lambda r: (r / "STATUS.md").write_text(
                (r / "STATUS.md")
                .read_text(encoding="utf-8")
                .replace("| `H03_probes` | 7/12 | 0/12", "| `H03_probes` | 1/12 | 9/12"),
                encoding="utf-8",
            ),
        ),
        (
            "m63_v09_wall_additivity_drift",
            "v09_json_sync",
            lambda r: (r / "results/v09/real_papers_12_r5/real_papers12_r5_codex.json").write_text(
                (r / "results/v09/real_papers_12_r5/real_papers12_r5_codex.json")
                .read_text(encoding="utf-8")
                .replace('"sum_verdict_wall_seconds": 24.0', '"sum_verdict_wall_seconds": 99.0', 1),
                encoding="utf-8",
            ),
        ),
        (
            "m64_v09_kappa_drift_in_status",
            "v09_report_sync",
            lambda r: (r / "STATUS.md").write_text(
                (r / "STATUS.md").read_text(encoding="utf-8").replace("`0.7273`", "`0.5000`"),
                encoding="utf-8",
            ),
        ),
        (
            "m65_v09_pooled_union_or_matched_wall_drift",
            "v09_pooled_sync",
            lambda r: (r / "results/v09/pooled_summary_64_real_papers.json").write_text(
                (r / "results/v09/pooled_summary_64_real_papers.json")
                .read_text(encoding="utf-8")
                .replace('"disc_union": 23', '"disc_union": 20', 1),
                encoding="utf-8",
            ),
        ),
        (
            "m66_scorecard_sealed_pill_contradiction",
            "scorecard_custody",
            lambda r: (
                r / "docs/scorecard/blindtrial-adversarial-scorecard.html"
            ).write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace("24/24 SCORED_ONCE", "24/24 SEALED"),
                encoding="utf-8",
            ),
        ),
    ]
    for name, expected_id, mutate_fn in v09_mutations:
        with tempfile.TemporaryDirectory(prefix=f"bt_vtest_{name}_") as td:
            root = Path(td)
            _build_v09_fixture(root)
            mutate_fn(root)
            got = verify_all(
                root=root,
                results_dir=Path("results/round_3"),
                cross_vendor_dir=Path("results/round_3/cross_vendor"),
                freeze_dir=Path("results/freeze"),
                real_papers_dir=Path("results/real_papers"),
                real_papers_40_dir=Path("results/real_papers_40"),
                benchmarks_real40_dir=Path("benchmarks_real40"),
                v08_dir=Path("results/v08"),
                benchmarks_real12_blind_dir=Path("benchmarks_real12_blind"),
                v09_dir=Path("results/v09"),
                benchmarks_real12_r5_dir=Path("benchmarks_real12_r5"),
                report_path=Path("docs/reports/round3-report.html"),
            )
            ids = {f.check_id for f in got}
            if expected_id not in ids:
                print(f"SELF_TEST_FAIL [{name}]: expected {expected_id!r}, got {sorted(ids)}")
                return 1
            refused += 1

    def _build_v10_fixture(root: Path) -> None:
        _build_v09_fixture(root)
        # Upgrade synthetic workspace to v1.0.0 release fixture (0-tell real12_r6 + 9 v10 runs)
        (root / "pyproject.toml").write_text(
            '[project]\nname = "blindtrial"\nversion = "1.0.0"\nlicense = { text = "MIT" }\n',
            encoding="utf-8",
        )
        (root / "src/blindtrial/__init__.py").write_text(
            '__version__ = "1.0.0"\n', encoding="utf-8"
        )
        for p_doc in (
            root / "protocol/rounds-config.yaml",
            root / "STATUS.md",
            root / "docs/scorecard/blindtrial-adversarial-scorecard.html",
            root / "docs/scorecard/blindtrial-expansion-catalogue.html",
            root / "docs/blindtrial-rounds-playbook.md",
            root / "docs/reports/round3-report.html",
        ):
            if p_doc.is_file():
                p_doc.write_text(
                    p_doc.read_text(encoding="utf-8").replace("0.9.0", "1.0.0"),
                    encoding="utf-8",
                )
        (root / "LICENSE").write_text("MIT License\nCopyright 2026\n", encoding="utf-8")
        (root / "CITATION.cff").write_text(
            'cff-version: 1.2.0\ntitle: "BlindTrial"\nversion: "1.0.0"\n', encoding="utf-8"
        )
        (root / "CONTRIBUTING.md").write_text(
            "# Contributing\nPull requests welcome.\n", encoding="utf-8"
        )
        (root / "SECURITY.md").write_text("# Security Policy\n", encoding="utf-8")
        (root / "CHANGELOG.md").write_text("# Changelog\n## 1.0.0\n", encoding="utf-8")

        br6 = root / "benchmarks_real12_r6"
        br6.mkdir(parents=True, exist_ok=True)
        r6_fams = ["evaluation_shortcut", "conservation_or_scale", "data_leakage", "formula_or_lag"]
        r6_doms = ["machine_learning", "econometrics", "agent_based_model"]
        r6_prov: list[dict[str, Any]] = []
        r6_mrows: list[str] = [
            "slug\tauthorship\tfault_family\tfault_file\twild_sha256\tfault_sha256"
        ]
        r6_slugs: list[str] = []
        for i in range(12):
            auth = "human" if i < 6 else "ai"
            slug = f"r6{'h' if i < 6 else 'a'}{i % 6 + 1:02d}_paper"
            r6_slugs.append(slug)
            sdir = br6 / slug
            (sdir / "upstream").mkdir(parents=True, exist_ok=True)
            (sdir / "wild").mkdir(parents=True, exist_ok=True)
            (sdir / "planted_fault").mkdir(parents=True, exist_ok=True)
            raw_b = f"def f(x): return x + {i + 1}\n".encode()
            (sdir / "upstream/model.py").write_bytes(raw_b)
            (sdir / "wild/model.py").write_bytes(raw_b)
            (sdir / "planted_fault/model.py").write_text(
                f"def f(x): return x + {i + 200}\n", encoding="utf-8"
            )
            for sub_lic in ("upstream", "wild", "planted_fault"):
                (sdir / sub_lic / "LICENSE").write_text("MIT License\n", encoding="utf-8")
            r6_prov.append(
                {
                    "slug": slug,
                    "authorship": auth,
                    "domain": r6_doms[i % 3],
                    "repo": f"org_r6/repo_{i}",
                    "url": f"https://github.com/org_r6/repo_{i}",
                    "license": "MIT",
                    "commit_sha": f"{i:040x}",
                    "files": [
                        {
                            "local_relpath": "upstream/model.py",
                            "bytes": len(raw_b),
                            "git_blob_sha": _git_blob_sha1(raw_b),
                        }
                    ],
                }
            )
            wsha = _sha256_file(sdir / "wild/model.py")
            fsha = _sha256_file(sdir / "planted_fault/model.py")
            r6_mrows.append(f"{slug}\t{auth}\t{r6_fams[i % 4]}\tmodel.py\t{wsha}\t{fsha}")
        (br6 / "PROVENANCE.json").write_text(json.dumps(r6_prov), encoding="utf-8")
        (br6 / "REAL12_R6_MANIFEST.tsv").write_text("\n".join(r6_mrows) + "\n", encoding="utf-8")

        # Build THIRD_PARTY_NOTICES.md covering all benchmarks_real*/PROVENANCE.json repos + Sakana
        all_tpn_repos: list[str] = []
        for pjson in sorted(root.glob("benchmarks_real*/PROVENANCE.json")):
            for e in json.loads(pjson.read_text(encoding="utf-8")):
                if e.get("repo"):
                    all_tpn_repos.append(str(e["repo"]))
        tpn_lines = [
            "# Third-Party Notices and Upstream Provenance",
            "The AI Scientist Source Code License (Sections 3.1, 3.2, 3.3).",
            "",
        ] + [f"- `{r}`" for r in sorted(set(all_tpn_repos))]
        (root / "THIRD_PARTY_NOTICES.md").write_text("\n".join(tpn_lines) + "\n", encoding="utf-8")

        def _mk_v10_run(
            *,
            bank: str,
            tag: str,
            slugs: list[str],
            provider: str,
            model: str,
            arm_kills: dict[str, set[str]],
            arm_fps: dict[str, set[str]] | None = None,
        ) -> dict[str, Any]:
            fps_map = arm_fps or {}
            arms: list[dict[str, Any]] = []
            tot_rec = 0
            for an, kset in arm_kills.items():
                fset = fps_map.get(an, set())
                vs: list[dict[str, Any]] = []
                for s in slugs:
                    is_k = s in kset
                    is_fp = s in fset
                    vs.append(
                        {
                            "pair_name": s,
                            "is_buggy": True,
                            "status": "convict" if is_k else "acquit",
                            "discriminates_clean_twin": True if is_k else None,
                            "target_invocations": 2 if is_k else 1,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "turns_used": 1,
                            "wall_seconds": 1.0,
                        }
                    )
                    vs.append(
                        {
                            "pair_name": s,
                            "is_buggy": False,
                            "status": "convict" if is_fp else "acquit",
                            "discriminates_clean_twin": None,
                            "target_invocations": 2 if is_fp else 1,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "turns_used": 1,
                            "wall_seconds": 1.0,
                        }
                    )
                    if an != "baseline_llm_judge":
                        if is_k:
                            tot_rec += 1
                        if is_fp:
                            tot_rec += 1
                arms.append(
                    {
                        "arm_name": an,
                        "verdicts": vs,
                        "error_count": 0,
                        "non_discriminating_convictions": 0,
                        "total_input_tokens": 0,
                        "total_output_tokens": 0,
                        "total_turns": len(vs),
                        "total_wall_seconds": float(len(vs)),
                        "sum_verdict_wall_seconds": float(len(vs)),
                        "calibration": {
                            "killed": len(kset),
                            "total_faults": len(slugs),
                            "clean_false_positives": len(fset),
                            "total_clean": len(slugs),
                        },
                    }
                )
            return {
                "bank_name": bank,
                "blind_vs_sighted_tag": tag,
                "git_commit": "v101234",
                "git_dirty": False,
                "package_version": "1.0.0",
                "isolation_mode": "strict_container",
                "actual_backend": "bwrap",
                "opaque_target": True,
                "sandboxed_precheck": True,
                "total_pairs": len(slugs),
                "total_pipelines": 2 * len(slugs),
                "opaque_broker_receipts_verified": tot_rec,
                "provider": provider,
                "model_name": model,
                "arms": arms,
            }

        v10 = root / "results/v10"
        for sub in ("building_6", "real_papers_12_r6", "real_papers_12_r5", "real_papers_40"):
            (v10 / sub).mkdir(parents=True, exist_ok=True)
        b_slugs = ["b1", "b2", "b3"]
        r5_slugs = [
            str(e["slug"])
            for e in json.loads(
                (root / "benchmarks_real12_r5/PROVENANCE.json").read_text(encoding="utf-8")
            )
        ]
        r40_slugs = [
            str(e["slug"])
            for e in json.loads(
                (root / "benchmarks_real40/PROVENANCE.json").read_text(encoding="utf-8")
            )
        ]
        v10_runs: list[tuple[str, str, str, dict[str, Any]]] = [
            (
                "B08_codex",
                "building_6",
                "sighted",
                _mk_v10_run(
                    bank="building_6",
                    tag="sighted",
                    slugs=b_slugs,
                    provider="cli:codex",
                    model="codex",
                    arm_kills={"H08_confirm_H10": set(b_slugs)},
                ),
            ),
            (
                "B08_gemini4",
                "building_6",
                "sighted",
                _mk_v10_run(
                    bank="building_6",
                    tag="sighted",
                    slugs=b_slugs,
                    provider="cli:agy",
                    model="gemini4",
                    arm_kills={"H08_confirm_H10": set(b_slugs)},
                ),
            ),
            (
                "B08_claude55",
                "building_6",
                "sighted",
                _mk_v10_run(
                    bank="building_6",
                    tag="sighted",
                    slugs=b_slugs,
                    provider="cli:agy",
                    model="claude55",
                    arm_kills={"H08_confirm_H10": set(b_slugs)},
                ),
            ),
            (
                "RP12R6_codex",
                "real_papers_12_r6",
                "blind",
                _mk_v10_run(
                    bank="real_papers_12_r6",
                    tag="blind",
                    slugs=r6_slugs,
                    provider="cli:codex",
                    model="codex",
                    arm_kills={
                        "H03_probes": set(r6_slugs[:6]),
                        "H08_confirm_H10": set(r6_slugs[:11]),
                    },
                    arm_fps={"H08_confirm_H10": {r6_slugs[0]}},
                ),
            ),
            (
                "RP12R6_gemini4",
                "real_papers_12_r6",
                "blind",
                _mk_v10_run(
                    bank="real_papers_12_r6",
                    tag="blind",
                    slugs=r6_slugs,
                    provider="cli:agy",
                    model="gemini4",
                    arm_kills={
                        "H03_probes": set(r6_slugs[:6]),
                        "H08_confirm_H10": set(r6_slugs),
                    },
                ),
            ),
            (
                "RP12R6_claude55",
                "real_papers_12_r6",
                "blind",
                _mk_v10_run(
                    bank="real_papers_12_r6",
                    tag="blind",
                    slugs=r6_slugs,
                    provider="cli:agy",
                    model="claude55",
                    arm_kills={
                        "H03_probes": set(r6_slugs[:6]),
                        "H08_confirm_H10": set(r6_slugs[:4]),
                    },
                ),
            ),
            (
                "RP12R5_v10_codex",
                "real_papers_12_r5",
                "sighted",
                _mk_v10_run(
                    bank="real_papers_12_r5",
                    tag="sighted",
                    slugs=r5_slugs,
                    provider="cli:codex",
                    model="codex",
                    arm_kills={"H08_confirm_H10": set(r5_slugs[:11])},
                ),
            ),
            (
                "RP12R5_v10_gemini4",
                "real_papers_12_r5",
                "sighted",
                _mk_v10_run(
                    bank="real_papers_12_r5",
                    tag="sighted",
                    slugs=r5_slugs,
                    provider="cli:agy",
                    model="gemini4",
                    arm_kills={"H08_confirm_H10": set(r5_slugs)},
                ),
            ),
            (
                "RP40_v10_codex",
                "real_papers_40",
                "sighted",
                _mk_v10_run(
                    bank="real_papers_40",
                    tag="sighted",
                    slugs=r40_slugs,
                    provider="cli:codex",
                    model="codex",
                    arm_kills={
                        "H03_probes": set(r40_slugs[:9]),
                        "H10_whitebox_hunter": set(r40_slugs[:32]),
                    },
                    arm_fps={"H10_whitebox_hunter": {r40_slugs[0]}},
                ),
            ),
        ]
        v10_paths = [
            "results/v10/building_6/building6_v10_codex.json",
            "results/v10/building_6/building6_v10_gemini4.json",
            "results/v10/building_6/building6_v10_claude55.json",
            "results/v10/real_papers_12_r6/real_papers12_r6_codex.json",
            "results/v10/real_papers_12_r6/real_papers12_r6_gemini4.json",
            "results/v10/real_papers_12_r6/real_papers12_r6_claude55.json",
            "results/v10/real_papers_12_r5/real_papers12_r5_v10_codex.json",
            "results/v10/real_papers_12_r5/real_papers12_r5_v10_gemini4.json",
            "results/v10/real_papers_40/real_papers40_v10_codex.json",
        ]
        led = root / "protocol/look_ledger.tsv"
        led_extra = ""
        tot_v10_rec = 0
        for (lid, bname, btag, doc), rel_p in zip(v10_runs, v10_paths, strict=True):
            (root / rel_p).write_text(json.dumps(doc), encoding="utf-8")
            tot_v10_rec += int(doc["opaque_broker_receipts_verified"])
            led_extra += f"{lid}\t2026-12-15\tv100\t{bname}\t{btag}\tv101234\t{rel_p}\tp\to\n"
        led.write_text(led.read_text(encoding="utf-8") + led_extra, encoding="utf-8")

        (v10 / "pooled_summary_76_real_papers.json").write_text(
            json.dumps(
                {
                    "v10_campaign_count": 9,
                    "v10_verified_opaque_receipts": tot_v10_rec,
                    "rp12_r6_blind_3lab": {
                        "arms": {
                            "H03_probes": {
                                "codex": {"disc_kills": 6, "clean_fp": 0},
                                "gemini4": {"disc_kills": 6, "clean_fp": 0},
                                "claude55": {"disc_kills": 6, "clean_fp": 0},
                            },
                            "H08_confirm_H10": {
                                "codex": {"disc_kills": 11, "clean_fp": 1},
                                "gemini4": {"disc_kills": 12, "clean_fp": 0},
                                "claude55": {"disc_kills": 4, "clean_fp": 0},
                            },
                        }
                    },
                    "rp40_v10_codex_sighted": {
                        "arms_codex_v10": {
                            "H03_probes": {
                                "disc_kills": 9,
                                "raw_kills": 9,
                                "clean_fp": 0,
                                "clean_count": 33,
                            },
                            "H10_whitebox_hunter": {
                                "disc_kills": 32,
                                "raw_kills": 32,
                                "clean_fp": 1,
                                "clean_count": 33,
                            },
                        }
                    },
                    "stratum_1_blind_36_unseen": {
                        "H08_confirm_H10": {
                            "codex": {"disc_kills": 33, "clean_fp": 1, "clean_runnable": 35},
                            "gemini4": {"disc_kills": 35, "clean_fp": 0, "clean_runnable": 34},
                        }
                    },
                    "h03_zero_token_all_76_real_papers": {
                        "n_papers": 76,
                        "disc_kills": 27,
                        "clean_count": 69,
                        "clean_fp": 0,
                        "errors": 0,
                    },
                }
            ),
            encoding="utf-8",
        )
        v10_sync = "\n<!-- v1.0.0 sync -->\n0/69 0/34 1/35 1/33\n"
        (root / "STATUS.md").write_text(
            (root / "STATUS.md").read_text(encoding="utf-8") + v10_sync, encoding="utf-8"
        )
        (root / "docs/blindtrial-rounds-playbook.md").write_text(
            (root / "docs/blindtrial-rounds-playbook.md").read_text(encoding="utf-8") + v10_sync,
            encoding="utf-8",
        )
        rep = root / "docs/reports/round3-report.html"
        rep.write_text(
            rep.read_text(encoding="utf-8").replace(
                "</body>", "<p>0/69 0/34 1/35 1/33</p></body>"
            ),
            encoding="utf-8",
        )

    with tempfile.TemporaryDirectory(prefix="bt_vtest_v10_clean_") as td:
        root = Path(td)
        _build_v10_fixture(root)
        clean_v10 = verify_all(
            root=root,
            results_dir=Path("results/round_3"),
            cross_vendor_dir=Path("results/round_3/cross_vendor"),
            freeze_dir=Path("results/freeze"),
            real_papers_dir=Path("results/real_papers"),
            real_papers_40_dir=Path("results/real_papers_40"),
            benchmarks_real40_dir=Path("benchmarks_real40"),
            v08_dir=Path("results/v08"),
            benchmarks_real12_blind_dir=Path("benchmarks_real12_blind"),
            v09_dir=Path("results/v09"),
            benchmarks_real12_r5_dir=Path("benchmarks_real12_r5"),
            v10_dir=Path("results/v10"),
            benchmarks_real12_r6_dir=Path("benchmarks_real12_r6"),
            release_gate=True,
            report_path=Path("docs/reports/round3-report.html"),
        )
        clean_v10 = [f for f in clean_v10 if f.check_id != "generator_parity"]
        if clean_v10:
            for f in clean_v10:
                print(f.format())
            print("SELF_TEST_FAIL: clean v10 fixture failed")
            return 1

    def _mut_v08_cal(r: Path) -> None:
        p = r / "results/v08/real_papers_12_blind/real_papers12_blind_codex.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        for a in d["arms"]:
            if isinstance(a.get("calibration"), dict):
                a["calibration"]["killed"] = int(a["calibration"]["killed"]) + 1
                break
        p.write_text(json.dumps(d), encoding="utf-8")

    def _mut_v09_err(r: Path) -> None:
        p = r / "results/v09/real_papers_12_r5/real_papers12_r5_codex.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        for a in d["arms"]:
            if a.get("verdicts"):
                a["verdicts"][0]["status"] = "error"
                a["error_count"] = 0
                break
        p.write_text(json.dumps(d), encoding="utf-8")

    def _mut_v10_s1_fp(r: Path) -> None:
        p = r / "results/v10/pooled_summary_76_real_papers.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        rec = d["stratum_1_blind_36_unseen"]["H08_confirm_H10"]["codex"]
        rec["clean_fp"] = 0 if int(rec["clean_fp"]) > 0 else 1
        p.write_text(json.dumps(d), encoding="utf-8")

    v10_mutations: list[tuple[str, str, Any]] = [
        (
            "m67_real12_r6_disjoint_overlap",
            "real12_r6_disjoint",
            lambda r: (r / "benchmarks_real12_r6/PROVENANCE.json").write_text(
                (r / "benchmarks_real12_r6/PROVENANCE.json")
                .read_text(encoding="utf-8")
                .replace("org_r6/repo_0", "r5org/r5h01_paper", 1),
                encoding="utf-8",
            ),
        ),
        (
            "m68_real12_r6_zero_tell_giveaway",
            "real12_r6_giveaway",
            lambda r: (r / "benchmarks_real12_r6/r6h01_paper/planted_fault/model.py").write_text(
                "# silent bug\ndef f(x): return x + 200\n", encoding="utf-8"
            ),
        ),
        (
            "m69_v10_raw_json_sandboxed_precheck_false",
            "v10_json_sync",
            lambda r: (
                r / "results/v10/real_papers_12_r6/real_papers12_r6_gemini4.json"
            ).write_text(
                (r / "results/v10/real_papers_12_r6/real_papers12_r6_gemini4.json")
                .read_text(encoding="utf-8")
                .replace('"sandboxed_precheck": true', '"sandboxed_precheck": false'),
                encoding="utf-8",
            ),
        ),
        (
            "m70_v10_pooled_76_receipt_drift",
            "v10_pooled_sync",
            lambda r: (r / "results/v10/pooled_summary_76_real_papers.json").write_text(
                (r / "results/v10/pooled_summary_76_real_papers.json")
                .read_text(encoding="utf-8")
                .replace('"clean_fp": 0', '"clean_fp": 1', 1),
                encoding="utf-8",
            ),
        ),
        (
            "m71_v10_report_status_ratio_drift",
            "v10_report_sync",
            lambda r: (r / "STATUS.md").write_text(
                (r / "STATUS.md").read_text(encoding="utf-8").replace("0/69", "9/69"),
                encoding="utf-8",
            ),
        ),
        (
            "m72_release_missing_license",
            "release_files",
            lambda r: (r / "LICENSE").unlink(),
        ),
        (
            "m73_third_party_notices_missing_repo",
            "third_party_notices",
            lambda r: (r / "THIRD_PARTY_NOTICES.md").write_text(
                (r / "THIRD_PARTY_NOTICES.md")
                .read_text(encoding="utf-8")
                .replace("org_r6/repo_0", "removed_repo"),
                encoding="utf-8",
            ),
        ),
        (
            "m74_release_hygiene_secret_or_personal_path",
            "release_hygiene",
            lambda r: (r / "README.md").write_text(
                (r / "README.md").read_text(encoding="utf-8")
                + "\nPath: /home/"
                + "matzua/Work/secret.txt\n",
                encoding="utf-8",
            ),
        ),
        (
            "m75_scorecard_composite_nan_bypass",
            "composite_math",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace('data-kpi-composite="8.08"', 'data-kpi-composite="NaN"'),
                encoding="utf-8",
            ),
        ),
        (
            "m76_scorecard_rival_mean_nan_bypass",
            "rival_matrix_sync",
            lambda r: (r / "docs/scorecard/blindtrial-adversarial-scorecard.html").write_text(
                (r / "docs/scorecard/blindtrial-adversarial-scorecard.html")
                .read_text(encoding="utf-8")
                .replace('data-rival-mean="8.00"', 'data-rival-mean="NaN"', 1),
                encoding="utf-8",
            ),
        ),
        (
            "m77_json_wall_string_nan_bypass",
            "json_non_finite",
            lambda r: (r / "results/round_3/checking18.json").write_text(
                (r / "results/round_3/checking18.json")
                .read_text(encoding="utf-8")
                .replace(
                    '"sum_verdict_wall_seconds":',
                    '"sum_verdict_wall_seconds": "NaN", "_x":',
                    1,
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m78_cross_vendor_kappa_string_nan_bypass",
            "json_non_finite",
            lambda r: (r / "results/round_3/cross_vendor/cross_vendor_blindness.json").write_text(
                (r / "results/round_3/cross_vendor/cross_vendor_blindness.json")
                .read_text(encoding="utf-8")
                .replace('"cohens_kappa":', '"cohens_kappa": "NaN", "_k":', 1),
                encoding="utf-8",
            ),
        ),
        (
            "m79_v10_raw_calibration_error_and_token_drift",
            "v10_json_sync",
            lambda r: (r / "results/v10/real_papers_12_r6/real_papers12_r6_codex.json").write_text(
                (r / "results/v10/real_papers_12_r6/real_papers12_r6_codex.json")
                .read_text(encoding="utf-8")
                .replace('"total_input_tokens": 0', '"total_input_tokens": 999', 1),
                encoding="utf-8",
            ),
        ),
        (
            "m80_v10_wipe_rp12_r6_arms",
            "v10_pooled_sync",
            lambda r: (r / "results/v10/pooled_summary_76_real_papers.json").write_text(
                (r / "results/v10/pooled_summary_76_real_papers.json")
                .read_text(encoding="utf-8")
                .replace(
                    '"rp12_r6_blind_3lab": {"arms": {',
                    '"rp12_r6_blind_3lab": {"arms": {}, "_old": {',
                ),
                encoding="utf-8",
            ),
        ),
        (
            "m81_v10_fabricate_stratum1_and_h03_disc_kills",
            "v10_pooled_sync",
            lambda r: (r / "results/v10/pooled_summary_76_real_papers.json").write_text(
                (r / "results/v10/pooled_summary_76_real_papers.json")
                .read_text(encoding="utf-8")
                .replace('"disc_kills": 33', '"disc_kills": 36', 1)
                .replace('"disc_kills": 27', '"disc_kills": 76', 1),
                encoding="utf-8",
            ),
        ),
        (
            "m82_release_hygiene_tools_and_tests_leak",
            "release_hygiene",
            lambda r: (
                (r / "tools").mkdir(exist_ok=True),
                (r / "tools/leaked_helper.py").write_text(
                    'KEY = "sk-' + 'proj-SyntheticKeyForAudit0123456789"\n',
                    encoding="utf-8",
                ),
            ),
        ),
        (
            "m83_v08_fabricated_calibration_and_hidden_error",
            "v08_json_sync",
            _mut_v08_cal,
        ),
        (
            "m84_v09_hidden_error_verdict_under_zero_error_count",
            "v09_json_sync",
            _mut_v09_err,
        ),
        (
            "m85_v10_fabricate_stratum1_clean_fp",
            "v10_pooled_sync",
            _mut_v10_s1_fp,
        ),
    ]
    for name, expected_id, mutate_fn in v10_mutations:
        with tempfile.TemporaryDirectory(prefix=f"bt_vtest_{name}_") as td:
            root = Path(td)
            _build_v10_fixture(root)
            mutate_fn(root)
            got = verify_all(
                root=root,
                results_dir=Path("results/round_3"),
                cross_vendor_dir=Path("results/round_3/cross_vendor"),
                freeze_dir=Path("results/freeze"),
                real_papers_dir=Path("results/real_papers"),
                real_papers_40_dir=Path("results/real_papers_40"),
                benchmarks_real40_dir=Path("benchmarks_real40"),
                v08_dir=Path("results/v08"),
                benchmarks_real12_blind_dir=Path("benchmarks_real12_blind"),
                v09_dir=Path("results/v09"),
                benchmarks_real12_r5_dir=Path("benchmarks_real12_r5"),
                v10_dir=Path("results/v10"),
                benchmarks_real12_r6_dir=Path("benchmarks_real12_r6"),
                release_gate=True,
                report_path=Path("docs/reports/round3-report.html"),
            )
            ids = {f.check_id for f in got}
            if expected_id not in ids:
                print(f"SELF_TEST_FAIL [{name}]: expected {expected_id!r}, got {sorted(ids)}")
                return 1
            refused += 1

    total_muts = (
        len(mutations)
        + 1
        + len(freeze_mutations)
        + len(real40_mutations)
        + len(v08_mutations)
        + len(v09_mutations)
        + len(v10_mutations)
    )
    print(f"SELF_TEST_OK refused={refused}/{total_muts} escapes=0")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BlindTrial deliverable verifier gate.")
    parser.add_argument("--self-test", action="store_true", help="Run 85-mutation self-test suite.")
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
        "--real-papers-40-dir",
        type=Path,
        default=None,
        help="Optional path to v0.7.0 40-paper real-world JSON directory.",
    )
    parser.add_argument(
        "--benchmarks-real40-dir",
        type=Path,
        default=None,
        help="Optional path to benchmarks_real40 provenance and LICENSE custody directory.",
    )
    parser.add_argument(
        "--v08-dir",
        type=Path,
        default=None,
        help="Optional path to v0.8.0 results dir (building_6, real12_blind, real40).",
    )
    parser.add_argument(
        "--benchmarks-real12-blind-dir",
        type=Path,
        default=None,
        help="Optional path to benchmarks_real12_blind provenance/disjointness dir.",
    )
    parser.add_argument(
        "--v09-dir",
        type=Path,
        default=None,
        help="Optional path to v0.9.0 results dir (building_6, real12_r5, real12_blind, real40).",
    )
    parser.add_argument(
        "--benchmarks-real12-r5-dir",
        type=Path,
        default=None,
        help="Optional path to benchmarks_real12_r5 provenance/disjointness/giveaway dir.",
    )
    parser.add_argument(
        "--v10-dir",
        type=Path,
        default=None,
        help="Optional path to v1.0.0 results dir (building_6, real12_r6, real12_r5, real40).",
    )
    parser.add_argument(
        "--benchmarks-real12-r6-dir",
        type=Path,
        default=None,
        help="Optional path to benchmarks_real12_r6 4-way disjoint 0-tell OSI provenance dir.",
    )
    parser.add_argument(
        "--release-gate",
        action="store_true",
        help="Enforce open-source release checks (LICENSE, THIRD_PARTY_NOTICES, secrets, paths).",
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
        real_papers_40_dir=args.real_papers_40_dir,
        benchmarks_real40_dir=args.benchmarks_real40_dir,
        v08_dir=args.v08_dir,
        benchmarks_real12_blind_dir=args.benchmarks_real12_blind_dir,
        v09_dir=args.v09_dir,
        benchmarks_real12_r5_dir=args.benchmarks_real12_r5_dir,
        v10_dir=args.v10_dir,
        benchmarks_real12_r6_dir=args.benchmarks_real12_r6_dir,
        release_gate=args.release_gate,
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
