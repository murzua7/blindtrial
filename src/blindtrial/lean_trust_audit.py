"""Pure-stdlib static Lean 4 trust-boundary auditor (P0-15 + P0-16 release policy).

NOTE: Wave A performs static lexical, axiom-closure, build-coverage, and replay-adapter
self-tests only. Live Lean 4 / leanchecker kernel replay requires an installed Lean 4
toolchain and is flagged explicitly via ``static_only_no_live_replay=True``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

STANDARD_LEAN_AXIOMS: frozenset[str] = frozenset(
    {"propext", "Classical.choice", "Quot.sound"}
)
NATIVE_EVAL_AXIOMS: frozenset[str] = frozenset(
    {"Lean.ofReduceBool", "Lean.trustCompiler"}
)
VALID_BOUNDARIES: frozenset[str] = frozenset({"M", "T", "A"})
TRUST_RANK: dict[str, int] = {"C0": 0, "C1": 1, "C2": 2, "C3": 3}

_SKIP_KERNEL_RE = re.compile(r"\bdebug\.skipKernelTC\b")
_SORRY_RE = re.compile(r"\b(?:sorry|admit)\b")
_MAX_HB_ZERO_RE = re.compile(r"\bmaxHeartbeats\s+0\b")
_OVERRIDE_RE = re.compile(r"@\[(?:implemented_by|extern)\b")
_AXIOM_DECL_RE = re.compile(r"^\s*axiom\s+([A-Za-z0-9_'.]+)", re.MULTILINE)


@dataclass(frozen=True)
class LeanTrustAuditReport:
    """Two-axis Lean Proof Trust Profile (C0..C3 x M/T/A) and gate verdict."""

    trust_class: str
    artifact_boundary: str
    passed: bool
    static_only_no_live_replay: bool
    reasons: tuple[str, ...]
    missing_built_modules: tuple[str, ...]
    lexical_flags: tuple[str, ...]


def _strip_lean_comments_and_strings(source: str) -> str:
    """Remove Lean line comments (-- ...), nested block comments (/- ... -/), and strings."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_str = False
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
        elif in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
            elif ch == '"':
                in_str = False
                out.append('""')
                i += 1
            else:
                i += 1
        else:
            if ch == "-" and nxt == "-":
                while i < n and source[i] != "\n":
                    i += 1
            elif ch == "/" and nxt == "-":
                block_depth = 1
                i += 2
            elif ch == '"':
                in_str = True
                i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def classify_trust_class(
    axioms: Sequence[str],
    lexical_flags: Sequence[str],
) -> str:
    """Classify Lean checking strength C0..C3 (Mahmud 2026 Sec. 2.1)."""
    ax_set = set(axioms)
    fl_set = set(lexical_flags)
    if (
        "sorryAx" in ax_set
        or "sorry" in fl_set
        or "debug.skipKernelTC" in fl_set
        or "maxHeartbeats_0" in fl_set
        or "embedded_proof_too_large" in fl_set
    ):
        return "C0"
    unknown_axioms = ax_set - STANDARD_LEAN_AXIOMS - NATIVE_EVAL_AXIOMS
    if unknown_axioms:
        return "C0"
    if "implemented_by" in fl_set or "extern" in fl_set:
        return "C1"
    if ax_set & NATIVE_EVAL_AXIOMS:
        return "C2"
    return "C3"


def decide_release_policy(
    checker_outcomes: Mapping[str, str],
    *,
    strict_disagreement: bool = True,
) -> str:
    """Three-valued fail-closed release policy (folded from QED_LEAF Eq. 1).

    Returns ``"passed"``, ``"failed"``, or ``"inconclusive"``. Any timeout/OOM/error
    yields ``"inconclusive"``; with ``strict_disagreement=True``, any disagreement
    between checkers also returns ``"inconclusive"``.
    """
    if not checker_outcomes:
        raise ValueError("checker_outcomes must be non-empty.")
    vals = set(checker_outcomes.values())
    bad_states = vals - {"passed", "failed"}
    if bad_states:
        return "inconclusive"
    if strict_disagreement and vals == {"passed", "failed"}:
        return "inconclusive"
    if "failed" in vals:
        return "failed"
    return "passed"


def run_replay_adapter_self_test(check_fn: Callable[[str], bool]) -> bool:
    """Inject a bypassed proof of False; return True iff the adapter refuses it."""
    poison = (
        "set_option debug.skipKernelTC true\n"
        "theorem injected_false_witness : False := by sorry\n"
    )
    clean = "theorem clean_witness : True := trivial\n"
    poison_passed = bool(check_fn(poison))
    clean_passed = bool(check_fn(clean))
    return (not poison_passed) and clean_passed


def audit_lean_project_static(
    *,
    source_files: Mapping[str, str],
    headline_modules: Sequence[str],
    built_modules: Sequence[str],
    transitive_axioms: Mapping[str, Sequence[str]],
    artifact_boundary: str = "M",
    positive_witnesses: Mapping[str, float],
    negative_witness_rejected: bool,
    min_trust_class: str = "C3",
    max_embedded_bytes: int = 10 * 1024 * 1024,
) -> LeanTrustAuditReport:
    """Audit Lean 4 sources, build coverage, axioms, and witnesses strictly fail-closed."""
    if artifact_boundary not in VALID_BOUNDARIES:
        raise ValueError(f"artifact_boundary must be in {sorted(VALID_BOUNDARIES)}")
    if min_trust_class not in TRUST_RANK:
        raise ValueError(f"min_trust_class must be in {sorted(TRUST_RANK)}")
    if isinstance(max_embedded_bytes, bool) or max_embedded_bytes <= 0:
        raise ValueError("max_embedded_bytes must be a positive integer")
    for k, v in positive_witnesses.items():
        if isinstance(v, bool) or not math.isfinite(float(v)):
            raise ValueError(f"Positive witness '{k}' must be a finite real number, got {v!r}")

    reasons: list[str] = []
    flags: list[str] = []

    for fname, raw_src in source_files.items():
        if len(raw_src.encode("utf-8")) > max_embedded_bytes:
            flags.append("embedded_proof_too_large")
            reasons.append(f"{fname} exceeds max_embedded_bytes={max_embedded_bytes}")
        stripped = _strip_lean_comments_and_strings(raw_src)
        if _SKIP_KERNEL_RE.search(stripped):
            flags.append("debug.skipKernelTC")
            reasons.append(f"{fname} contains debug.skipKernelTC")
        if _SORRY_RE.search(stripped):
            flags.append("sorry")
            reasons.append(f"{fname} contains sorry/admit")
        if _MAX_HB_ZERO_RE.search(stripped):
            flags.append("maxHeartbeats_0")
            reasons.append(f"{fname} disables maxHeartbeats")
        if _OVERRIDE_RE.search(stripped):
            flags.append("implemented_by")
            reasons.append(f"{fname} contains @[implemented_by]/@[extern] override")
        for m in _AXIOM_DECL_RE.finditer(stripped):
            reasons.append(f"{fname} declares custom axiom {m.group(1)}")

    built_set = set(built_modules)
    missing = tuple(sorted(m for m in headline_modules if m not in built_set))
    if missing:
        reasons.append(f"Headline modules skipped by build targets: {missing}")

    all_axioms: list[str] = []
    for ax_list in transitive_axioms.values():
        all_axioms.extend(ax_list)

    t_class = classify_trust_class(all_axioms, flags)
    if TRUST_RANK[t_class] < TRUST_RANK[min_trust_class]:
        reasons.append(f"Trust class {t_class} below required {min_trust_class}")
    if not positive_witnesses:
        reasons.append("No positive non-vacuity witnesses provided")
    if not negative_witness_rejected:
        reasons.append("Negative trivial-implementation witness was not rejected (vacuous risk)")

    passed = len(reasons) == 0
    return LeanTrustAuditReport(
        trust_class=t_class,
        artifact_boundary=artifact_boundary,
        passed=passed,
        static_only_no_live_replay=True,
        reasons=tuple(reasons),
        missing_built_modules=missing,
        lexical_flags=tuple(sorted(set(flags))),
    )


__all__ = [
    "LeanTrustAuditReport",
    "NATIVE_EVAL_AXIOMS",
    "STANDARD_LEAN_AXIOMS",
    "audit_lean_project_static",
    "classify_trust_class",
    "decide_release_policy",
    "run_replay_adapter_self_test",
]
