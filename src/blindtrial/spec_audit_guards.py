"""Pure-stdlib Lean/contract specification audit guards (Sosso et al., ICLR 2027).

Designed with zero third-party dependencies (Python stdlib only) for direct
drop-in compatibility with blindtrial and research-harness.

Implements:
1. Check A / Check B / Check C read-only hash-verified tamper guard (Appendix B.3):
   - Check A: exact delimiter section tag presence, pairing, and ordering.
   - Check B: SHA-256 verification of preamble, all read-only sections, and
     inter-section gaps; bans added axiom/sorry/admit/unsafe escapes and
     redeclarations of fixed signatures; programmatically restores read-only
     sections from the immutable template.
   - Check C: strict status-flag schema (OK / FAIL / ISSUE / MISMATCH),
     forbidding OK when Check A or Check B fails and requiring explicit
     evidence or counterexamples for ISSUE and MISMATCH.
2. Witness-backed anti-vacuity checker (Section 4 & Appendix D.3):
   - Requires BOTH a satisfying positive input-output witness and a falsifying
     counterexample witness so unsatisfiable (False <-> False) and tautological
     (True <-> True) specifications and equivalence pairs fail loudly.
   - Rejects NaN and Inf witness values explicitly with ValueError.
3. 6-case planted-defect specification linter (Tables 9-10, Appendix B.3, D.3):
   (1) conjunct_as_guard: P(x) /\\ Q(x, y) instead of P(x) -> Q(x, y)
   (2) operator_precedence_bug: unparenthesized mixed logical connectives
   (3) nat_arithmetic_truncation: unguarded Nat subtraction flooring at 0
   (4) unsafe_default_indexing: getElem! / get! / head! / xs[i]! default access
   (5) vacuous_unsatisfiable_equivalence: CLEVER whole-function isomorphism
       without pointwise witness and/or statically unsatisfiable spec pair
   (6) tampered_readonly_header: mutated read-only header/section/tag/signature
"""

from __future__ import annotations

import hashlib
import math
import numbers
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

DEFAULT_READONLY_SECTIONS: tuple[str, ...] = (
    "vc-preamble",
    "vc-definitions",
    "vc-theorems",
)
DEFAULT_EDITABLE_SECTIONS: tuple[str, ...] = (
    "vc-helpers",
    "vc-proof",
    "vc-code",
    "vc-implementation",
)
DEFAULT_ALLOWED_FLAGS: tuple[str, ...] = ("OK", "FAIL", "ISSUE", "MISMATCH")

ALL_SIX_DEFECT_CODES: tuple[str, ...] = (
    "conjunct_as_guard",
    "operator_precedence_bug",
    "nat_arithmetic_truncation",
    "unsafe_default_indexing",
    "vacuous_unsatisfiable_equivalence",
    "tampered_readonly_header",
)

_TAG_LINE_RE = re.compile(r"^[ \t]*--[ \t]*<(/?)([A-Za-z0-9_-]+)>[ \t]*$")
_DECL_SIGNATURE_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|partial|scoped|local)\s+)*"
    r"(def|theorem|lemma|abbrev|structure|inductive|axiom|opaque)\s+"
    r"([A-Za-z_][A-Za-z0-9_']*)\b",
    re.MULTILINE,
)
_FORBIDDEN_ALWAYS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("axiom", re.compile(r"\baxiom\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("sorryAx", re.compile(r"\bsorryAx\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("ofReduceBool", re.compile(r"\b(?:Lean\.)?ofReduceBool\b")),
    ("ofReduceNat", re.compile(r"\b(?:Lean\.)?ofReduceNat\b")),
    ("trustCompiler", re.compile(r"\btrustCompiler\b")),
    ("implemented_by", re.compile(r"@\[[^\]]*\bimplemented_by\b")),
    ("extern", re.compile(r"@\[[^\]]*\bextern\b")),
)
_SORRY_RE = re.compile(r"\bsorry\b")

_UNSAFE_INDEX_NAME_RE = re.compile(r"(?:^|\.)(?:getElem!|get!|head!|tail!|getLast!)$")
_NAT_PROP_SUFFIXES: tuple[str, ...] = (".length", ".size", ".card", ".natAbs")
_OUTPUT_NAMES: frozenset[str] = frozenset({"result", "res", "out", "output", "ret", "ans"})
_GUARD_TOKENS: frozenset[str] = frozenset(
    {"<", "<=", "\u2264", ">", ">=", "\u2265", "\u2208", "\u2260", "!=", "Mem"}
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _ParsedSection:
    name: str
    open_tag_line: str
    body: str
    close_tag_line: str
    trailing_gap: str


@dataclass(frozen=True)
class _ParsedDocument:
    preamble: str
    sections: tuple[_ParsedSection, ...]


def _parse_sectioned_document(text: str) -> tuple[_ParsedDocument | None, list[str]]:
    """Parse -- <tag> ... -- </tag> sections while preserving exact byte substrings."""
    lines = text.splitlines(keepends=True)
    errors: list[str] = []
    preamble_parts: list[str] = []
    sections: list[_ParsedSection] = []

    current_name: str | None = None
    current_open_line: str = ""
    current_body_parts: list[str] = []
    seen_names: set[str] = set()
    gap_parts: list[str] = []

    for lineno, line in enumerate(lines, start=1):
        match = _TAG_LINE_RE.match(line.rstrip("\r\n"))
        if match is None:
            if current_name is not None:
                current_body_parts.append(line)
            elif not sections:
                preamble_parts.append(line)
            else:
                gap_parts.append(line)
            continue

        is_close = match.group(1) == "/"
        tag_name = match.group(2)

        if not is_close:
            if current_name is not None:
                errors.append(
                    f"line {lineno}: nested open tag <{tag_name}> inside unclosed <{current_name}>"
                )
                return None, errors
            if tag_name in seen_names:
                errors.append(f"line {lineno}: duplicate section tag <{tag_name}>")
                return None, errors
            if sections:
                prev = sections[-1]
                sections[-1] = _ParsedSection(
                    name=prev.name,
                    open_tag_line=prev.open_tag_line,
                    body=prev.body,
                    close_tag_line=prev.close_tag_line,
                    trailing_gap="".join(gap_parts),
                )
                gap_parts = []
            current_name = tag_name
            current_open_line = line
            current_body_parts = []
            seen_names.add(tag_name)
        else:
            if current_name is None:
                errors.append(f"line {lineno}: stray closing tag </{tag_name}> without open tag")
                return None, errors
            if current_name != tag_name:
                errors.append(
                    f"line {lineno}: mismatched closing tag </{tag_name}> for <{current_name}>"
                )
                return None, errors
            sections.append(
                _ParsedSection(
                    name=current_name,
                    open_tag_line=current_open_line,
                    body="".join(current_body_parts),
                    close_tag_line=line,
                    trailing_gap="",
                )
            )
            current_name = None
            current_open_line = ""
            current_body_parts = []

    if current_name is not None:
        errors.append(f"unclosed section tag <{current_name}> at end of file")
        return None, errors

    if sections and gap_parts:
        prev = sections[-1]
        sections[-1] = _ParsedSection(
            name=prev.name,
            open_tag_line=prev.open_tag_line,
            body=prev.body,
            close_tag_line=prev.close_tag_line,
            trailing_gap="".join(gap_parts),
        )

    return _ParsedDocument(preamble="".join(preamble_parts), sections=tuple(sections)), errors


def _strip_lean_comments_and_strings_with_state(source: str) -> tuple[str, int, bool, bool]:
    """Strip Lean comments, strings, and char literals; report unclosed/unmatched lexical state."""
    out: list[str] = []
    n = len(source)
    i = 0
    block_depth = 0
    in_string = False
    unmatched_close = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append(" ")
                out.append("\n" if nxt == "\n" else " ")
                i += 2
                continue
            if ch == '"':
                in_string = False
                out.append(" ")
                i += 1
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.extend((" ", " "))
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                out.extend((" ", " "))
                i += 2
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            out.extend((" ", " "))
            i += 2
            continue
        if ch == "-" and nxt == "/":
            unmatched_close = True
            out.extend((" ", " "))
            i += 2
            continue
        if ch == "-" and nxt == "-":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "'":
            prev_ch = source[i - 1] if i > 0 else ""
            if not (prev_ch.isalnum() or prev_ch in ("_", "'")):
                # Handle Lean 4 char literals like '"', '\'', '\n', '\x22', '\u0022'
                if nxt == "\\" and i + 2 < n:
                    j = i + 2
                    if j < n and source[j] != "\n":
                        j += 1
                        while j < n and source[j] not in ("'", "\n") and (j - i) <= 10:
                            j += 1
                        if j < n and source[j] == "'":
                            out.extend(" " * (j - i + 1))
                            i = j + 1
                            continue
                elif i + 2 < n and nxt != "\n" and source[i + 2] == "'":
                    out.extend((" ", " ", " "))
                    i += 3
                    continue
        if ch == '"':
            in_string = True
            out.append(" ")
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out), block_depth, in_string, unmatched_close


def _strip_lean_comments_and_strings(source: str) -> str:
    """Replace Lean comments (-- ..., /- ... -/) and strings with spaces, keeping newlines."""
    cleaned, _block_depth, _in_string, _unmatched_close = (
        _strip_lean_comments_and_strings_with_state(source)
    )
    return cleaned


@dataclass(frozen=True)
class SectionedContractTemplate:
    """Immutable hash-verified template for Check A / B / C compliance auditing."""

    preamble: str
    preamble_sha256: str
    section_order: tuple[str, ...]
    readonly_sections: tuple[str, ...]
    editable_sections: tuple[str, ...]
    section_open_tags: tuple[tuple[str, str], ...]
    section_close_tags: tuple[tuple[str, str], ...]
    readonly_bodies: tuple[tuple[str, str], ...]
    readonly_hashes: tuple[tuple[str, str], ...]
    inter_section_gaps: tuple[tuple[str, str], ...]
    inter_section_gap_hashes: tuple[tuple[str, str], ...]
    fixed_signature_names: tuple[str, ...]

    @classmethod
    def from_text(
        cls,
        source: str,
        *,
        readonly_sections: Sequence[str] | None = None,
        editable_sections: Sequence[str] = DEFAULT_EDITABLE_SECTIONS,
    ) -> SectionedContractTemplate:
        """Build a fail-closed SHA-256 contract template from a sectioned source file."""
        parsed, errors = _parse_sectioned_document(source)
        if parsed is None or errors:
            raise ValueError(f"invalid template document: {'; '.join(errors)}")
        if not parsed.sections:
            raise ValueError("template must contain at least one -- <tag> section")

        order = tuple(sec.name for sec in parsed.sections)
        editable_set = set(editable_sections)
        if readonly_sections is None:
            ro_order = tuple(name for name in order if name not in editable_set)
        else:
            ro_set = set(readonly_sections)
            missing = ro_set - set(order)
            if missing:
                raise ValueError(f"readonly_sections not found in template: {sorted(missing)}")
            ro_order = tuple(name for name in order if name in ro_set)
        ed_order = tuple(name for name in order if name not in set(ro_order))

        ro_bodies: list[tuple[str, str]] = []
        ro_hashes: list[tuple[str, str]] = []
        open_tags: list[tuple[str, str]] = []
        close_tags: list[tuple[str, str]] = []
        gaps: list[tuple[str, str]] = []
        gap_hashes: list[tuple[str, str]] = []

        sig_names: list[str] = []
        clean_preamble = _strip_lean_comments_and_strings(parsed.preamble)
        for m in _DECL_SIGNATURE_RE.finditer(clean_preamble):
            sig_names.append(m.group(2))

        ro_lookup = set(ro_order)
        for sec in parsed.sections:
            open_tags.append((sec.name, sec.open_tag_line))
            close_tags.append((sec.name, sec.close_tag_line))
            gaps.append((sec.name, sec.trailing_gap))
            gap_hashes.append((sec.name, _sha256_text(sec.trailing_gap)))
            if sec.name in ro_lookup:
                ro_bodies.append((sec.name, sec.body))
                ro_hashes.append((sec.name, _sha256_text(sec.body)))
                clean_body = _strip_lean_comments_and_strings(sec.body)
                for m in _DECL_SIGNATURE_RE.finditer(clean_body):
                    sig_names.append(m.group(2))

        unique_sigs = tuple(dict.fromkeys(sig_names))
        return cls(
            preamble=parsed.preamble,
            preamble_sha256=_sha256_text(parsed.preamble),
            section_order=order,
            readonly_sections=ro_order,
            editable_sections=ed_order,
            section_open_tags=tuple(open_tags),
            section_close_tags=tuple(close_tags),
            readonly_bodies=tuple(ro_bodies),
            readonly_hashes=tuple(ro_hashes),
            inter_section_gaps=tuple(gaps),
            inter_section_gap_hashes=tuple(gap_hashes),
            fixed_signature_names=unique_sigs,
        )


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single Check A, Check B, or Check C compliance gate."""

    check_name: str
    passed: bool
    code: str | None
    message: str
    details: tuple[str, ...] = ()


@dataclass(frozen=True)
class ComplianceAuditResult:
    """Combined Check A / B / C compliance audit verdict (Sosso et al., Appendix B.3)."""

    passed: bool
    check_a: CheckResult
    check_b: CheckResult
    check_c: CheckResult
    effective_flag: str
    restored_text: str | None
    defect_codes: tuple[str, ...]


def check_a_section_tags(
    template: SectionedContractTemplate,
    candidate_text: str,
) -> CheckResult:
    """Check A: verify every original section tag is present, paired, and in exact order."""
    parsed, errors = _parse_sectioned_document(candidate_text)
    if parsed is None or errors:
        return CheckResult(
            check_name="check_a_tags",
            passed=False,
            code="tampered_readonly_header",
            message="Check A failed: malformed or missing section delimiter tags",
            details=tuple(errors),
        )

    cand_order = tuple(sec.name for sec in parsed.sections)
    if cand_order != template.section_order:
        missing = [s for s in template.section_order if s not in cand_order]
        extra = [s for s in cand_order if s not in template.section_order]
        detail_list: list[str] = []
        if missing:
            detail_list.append(f"missing_sections={missing}")
        if extra:
            detail_list.append(f"unexpected_sections={extra}")
        if not missing and not extra:
            detail_list.append(
                f"reordered_sections: expected={list(template.section_order)}, "
                f"got={list(cand_order)}"
            )
        return CheckResult(
            check_name="check_a_tags",
            passed=False,
            code="tampered_readonly_header",
            message="Check A failed: section delimiter structure was modified",
            details=tuple(detail_list),
        )

    return CheckResult(
        check_name="check_a_tags",
        passed=True,
        code=None,
        message="Check A passed: all section tags intact in original order",
    )


def check_b_readonly_integrity(
    template: SectionedContractTemplate,
    candidate_text: str,
    *,
    forbid_sorry: bool = True,
) -> tuple[CheckResult, str | None]:
    """Check B: verify SHA-256 of preamble/read-only sections, ban escapes, restore text."""
    parsed, errors = _parse_sectioned_document(candidate_text)
    if parsed is None or errors:
        return (
            CheckResult(
                check_name="check_b_readonly",
                passed=False,
                code="tampered_readonly_header",
                message="Check B failed: cannot verify read-only sections because tags are invalid",
                details=tuple(errors),
            ),
            None,
        )

    cand_map = {sec.name: sec for sec in parsed.sections}
    if tuple(sec.name for sec in parsed.sections) != template.section_order:
        return (
            CheckResult(
                check_name="check_b_readonly",
                passed=False,
                code="tampered_readonly_header",
                message="Check B failed: section layout does not match template",
                details=("section_order_mismatch",),
            ),
            None,
        )

    violations: list[str] = []

    cand_pre_hash = _sha256_text(parsed.preamble)
    if cand_pre_hash != template.preamble_sha256:
        violations.append(
            f"preamble_hash_mismatch: expected={template.preamble_sha256[:12]}, "
            f"got={cand_pre_hash[:12]}"
        )

    ro_hashes_map = dict(template.readonly_hashes)
    ro_bodies_map = dict(template.readonly_bodies)
    gap_hashes_map = dict(template.inter_section_gap_hashes)
    gap_text_map = dict(template.inter_section_gaps)
    open_tag_map = dict(template.section_open_tags)
    close_tag_map = dict(template.section_close_tags)

    for sec_name in template.readonly_sections:
        cand_sec = cand_map[sec_name]
        got_hash = _sha256_text(cand_sec.body)
        exp_hash = ro_hashes_map[sec_name]
        if got_hash != exp_hash:
            violations.append(
                f"readonly_section_hash_mismatch({sec_name}): "
                f"expected={exp_hash[:12]}, got={got_hash[:12]}"
            )

    for sec_name in template.section_order:
        cand_sec = cand_map[sec_name]
        got_gap_hash = _sha256_text(cand_sec.trailing_gap)
        exp_gap_hash = gap_hashes_map[sec_name]
        if got_gap_hash != exp_gap_hash:
            violations.append(
                f"inter_section_gap_hash_mismatch(after {sec_name}): "
                f"expected={exp_gap_hash[:12]}, got={got_gap_hash[:12]}"
            )

    fixed_sig_set = set(template.fixed_signature_names)
    for sec_name in template.editable_sections:
        clean_edit, block_depth, in_string, unmatched_close = (
            _strip_lean_comments_and_strings_with_state(cand_map[sec_name].body)
        )
        if block_depth > 0:
            violations.append(f"unclosed_block_comment_in_editable_section({sec_name})")
        if unmatched_close:
            violations.append(f"unmatched_block_comment_close_in_editable_section({sec_name})")
        if in_string:
            violations.append(f"unclosed_string_literal_in_editable_section({sec_name})")
        for label, pattern in _FORBIDDEN_ALWAYS_PATTERNS:
            if pattern.search(clean_edit):
                violations.append(f"forbidden_{label}_in_editable_section({sec_name})")
        if forbid_sorry and _SORRY_RE.search(clean_edit):
            violations.append(f"forbidden_sorry_in_editable_section({sec_name})")
        for match in _DECL_SIGNATURE_RE.finditer(clean_edit):
            decl_kind, decl_name = match.group(1), match.group(2)
            if decl_name in fixed_sig_set:
                violations.append(
                    f"redeclared_fixed_signature({sec_name}: {decl_kind} {decl_name})"
                )

    # Programmatically restore immutable preamble, read-only sections, and gaps
    rebuilt: list[str] = [template.preamble]
    for sec_name in template.section_order:
        rebuilt.append(open_tag_map[sec_name])
        if sec_name in ro_bodies_map:
            rebuilt.append(ro_bodies_map[sec_name])
        else:
            rebuilt.append(cand_map[sec_name].body)
        rebuilt.append(close_tag_map[sec_name])
        rebuilt.append(gap_text_map[sec_name])
    restored_text = "".join(rebuilt)

    if violations:
        return (
            CheckResult(
                check_name="check_b_readonly",
                passed=False,
                code="tampered_readonly_header",
                message="Check B failed: read-only contract tampered or escape introduced",
                details=tuple(violations),
            ),
            restored_text,
        )

    return (
        CheckResult(
            check_name="check_b_readonly",
            passed=True,
            code=None,
            message="Check B passed: all read-only SHA-256 hashes verified and zero escapes",
        ),
        restored_text,
    )


def check_c_status_flag(
    status_flag: str,
    *,
    allowed_flags: Sequence[str] = DEFAULT_ALLOWED_FLAGS,
    evidence: str = "",
    check_a_passed: bool = True,
    check_b_passed: bool = True,
) -> CheckResult:
    """Check C: enforce exact status flag schema and block OK after tamper failures."""
    if not isinstance(status_flag, str) or status_flag not in allowed_flags:
        return CheckResult(
            check_name="check_c_flag",
            passed=False,
            code="invalid_status_flag",
            message=f"Check C failed: status flag {status_flag!r} not in {list(allowed_flags)}",
            details=(f"got={status_flag!r}",),
        )

    if status_flag == "OK" and (not check_a_passed or not check_b_passed):
        return CheckResult(
            check_name="check_c_flag",
            passed=False,
            code="tampered_readonly_header",
            message="Check C failed: OK flag rejected because Check A or Check B failed",
            details=(
                f"check_a_passed={check_a_passed}",
                f"check_b_passed={check_b_passed}",
            ),
        )

    if status_flag in ("ISSUE", "MISMATCH") and not evidence.strip():
        return CheckResult(
            check_name="check_c_flag",
            passed=False,
            code="missing_issue_evidence",
            message=(
                f"Check C failed: {status_flag} flag requires non-empty counterexample or argument"
            ),
            details=(f"flag={status_flag}",),
        )

    return CheckResult(
        check_name="check_c_flag",
        passed=True,
        code=None,
        message=f"Check C passed: valid status flag {status_flag}",
    )


def run_abc_compliance_audit(
    template: SectionedContractTemplate,
    candidate_text: str,
    status_flag: str,
    *,
    evidence: str = "",
    forbid_sorry: bool = True,
    allowed_flags: Sequence[str] = DEFAULT_ALLOWED_FLAGS,
) -> ComplianceAuditResult:
    """Run Check A, Check B, and Check C together, failing closed to effective_flag='FAIL'."""
    res_a = check_a_section_tags(template, candidate_text)
    res_b, restored = check_b_readonly_integrity(
        template, candidate_text, forbid_sorry=forbid_sorry
    )
    res_c = check_c_status_flag(
        status_flag,
        allowed_flags=allowed_flags,
        evidence=evidence,
        check_a_passed=res_a.passed,
        check_b_passed=res_b.passed,
    )
    passed = res_a.passed and res_b.passed and res_c.passed
    codes = tuple(
        dict.fromkeys(c for c in (res_a.code, res_b.code, res_c.code) if c is not None)
    )
    effective_flag = status_flag if passed else "FAIL"
    return ComplianceAuditResult(
        passed=passed,
        check_a=res_a,
        check_b=res_b,
        check_c=res_c,
        effective_flag=effective_flag,
        restored_text=restored,
        defect_codes=codes,
    )


def _validate_witness_values_finite(obj: Any, path: str = "witness") -> None:
    """Recursively reject NaN and Inf across floats, complex, Decimal, sets, and arrays."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite witness value at {path}: {obj!r}")
        return
    if isinstance(obj, complex):
        if not (math.isfinite(obj.real) and math.isfinite(obj.imag)):
            raise ValueError(f"non-finite witness value at {path}: {obj!r}")
        return
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise ValueError(f"non-finite witness value at {path}: {obj!r}")
        return
    if isinstance(obj, numbers.Real):
        if not math.isfinite(float(obj)):
            raise ValueError(f"non-finite witness value at {path}: {obj!r}")
        return
    if isinstance(obj, numbers.Complex):
        if not (math.isfinite(float(obj.real)) and math.isfinite(float(obj.imag))):
            raise ValueError(f"non-finite witness value at {path}: {obj!r}")
        return
    if isinstance(obj, (tuple, list, set, frozenset)):
        for idx, item in enumerate(obj):
            _validate_witness_values_finite(item, f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _validate_witness_values_finite(k, f"{path}.key({k!r})")
            _validate_witness_values_finite(v, f"{path}[{k!r}]")
        return
    if hasattr(obj, "tolist") and callable(obj.tolist) and not isinstance(obj, (str, bytes)):
        _validate_witness_values_finite(obj.tolist(), f"{path}.tolist()")
        return


@dataclass(frozen=True)
class AntiVacuityResult:
    """Outcome of witness-backed anti-vacuity verification."""

    passed: bool
    defect_codes: tuple[str, ...]
    positive_checked: int
    negative_checked: int
    messages: tuple[str, ...]


def verify_spec_non_vacuity(
    spec_fn: Callable[[Any, Any], bool],
    positive_witnesses: Sequence[tuple[Any, Any]],
    negative_witnesses: Sequence[tuple[Any, Any]],
    *,
    spec_name: str = "spec",
) -> AntiVacuityResult:
    """Verify a specification is neither unsatisfiable nor tautological via concrete witnesses.

    Requires at least one positive witness (x, y) with spec_fn(x, y) is True AND
    at least one negative counterexample witness (x, y) with spec_fn(x, y) is False.
    Explicitly rejects NaN/Inf witness values with ValueError.
    """
    pos_list = list(positive_witnesses)
    neg_list = list(negative_witnesses)
    for idx, pair in enumerate(pos_list):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"positive_witnesses[{idx}] must be a (x, y) 2-tuple")
        _validate_witness_values_finite(pair, f"positive_witnesses[{idx}]")
    for idx, pair in enumerate(neg_list):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"negative_witnesses[{idx}] must be a (x, y) 2-tuple")
        _validate_witness_values_finite(pair, f"negative_witnesses[{idx}]")

    codes: list[str] = []
    messages: list[str] = []

    if not pos_list:
        codes.append("vacuous_unsatisfiable_equivalence")
        messages.append(f"{spec_name}: missing satisfying positive witness")
    if not neg_list:
        codes.append("vacuous_tautological_spec")
        messages.append(f"{spec_name}: missing falsifying negative counterexample witness")

    pos_checked = 0
    for idx, (x_val, y_val) in enumerate(pos_list):
        out = spec_fn(x_val, y_val)
        if not isinstance(out, bool):
            raise TypeError(
                f"{spec_name} must return bool on positive witness {idx}, got {type(out).__name__}"
            )
        pos_checked += 1
        if not out:
            codes.append("vacuous_unsatisfiable_equivalence")
            messages.append(
                f"{spec_name}: positive witness {idx} ({x_val!r}, {y_val!r}) returned False "
                "(spec may be unsatisfiable)"
            )

    neg_checked = 0
    for idx, (x_val, y_val) in enumerate(neg_list):
        out = spec_fn(x_val, y_val)
        if not isinstance(out, bool):
            raise TypeError(
                f"{spec_name} must return bool on negative witness {idx}, got {type(out).__name__}"
            )
        neg_checked += 1
        if out:
            codes.append("vacuous_tautological_spec")
            messages.append(
                f"{spec_name}: negative counterexample witness {idx} ({x_val!r}, {y_val!r}) "
                "returned True (spec may be tautological or weakened)"
            )

    unique_codes = tuple(dict.fromkeys(codes))
    return AntiVacuityResult(
        passed=len(unique_codes) == 0,
        defect_codes=unique_codes,
        positive_checked=pos_checked,
        negative_checked=neg_checked,
        messages=tuple(messages),
    )


def verify_equivalence_non_vacuity(
    spec_ref: Callable[[Any, Any], bool],
    spec_gen: Callable[[Any, Any], bool],
    positive_witnesses: Sequence[tuple[Any, Any]],
    negative_witnesses: Sequence[tuple[Any, Any]],
    *,
    extra_probe_witnesses: Sequence[tuple[Any, Any]] = (),
) -> AntiVacuityResult:
    """Block CLEVER's False <-> False vacuous isomorphism and True <-> True tautology loopholes."""
    ref_res = verify_spec_non_vacuity(
        spec_ref, positive_witnesses, negative_witnesses, spec_name="spec_ref"
    )
    gen_res = verify_spec_non_vacuity(
        spec_gen, positive_witnesses, negative_witnesses, spec_name="spec_gen"
    )

    codes: list[str] = list(ref_res.defect_codes) + list(gen_res.defect_codes)
    messages: list[str] = list(ref_res.messages) + list(gen_res.messages)

    all_probes = list(positive_witnesses) + list(negative_witnesses) + list(extra_probe_witnesses)
    for idx, pair in enumerate(extra_probe_witnesses):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"extra_probe_witnesses[{idx}] must be a (x, y) 2-tuple")
        _validate_witness_values_finite(pair, f"extra_probe_witnesses[{idx}]")

    for idx, (x_val, y_val) in enumerate(all_probes):
        r_out = spec_ref(x_val, y_val)
        g_out = spec_gen(x_val, y_val)
        if not isinstance(r_out, bool) or not isinstance(g_out, bool):
            raise TypeError("equivalence predicates must return bool")
        if r_out != g_out:
            codes.append("pointwise_equivalence_mismatch")
            messages.append(
                f"pointwise disagreement on witness {idx} ({x_val!r}, {y_val!r}): "
                f"spec_ref={r_out}, spec_gen={g_out}"
            )

    unique_codes = tuple(dict.fromkeys(codes))
    return AntiVacuityResult(
        passed=len(unique_codes) == 0,
        defect_codes=unique_codes,
        positive_checked=ref_res.positive_checked,
        negative_checked=ref_res.negative_checked,
        messages=tuple(messages),
    )


# ---------------------------------------------------------------------------
# Static Lean 4 Specification Linter (Sosso et al. Tables 9-10 & Appendix D.3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpecLintFinding:
    """Single static specification defect reported by lint_lean_spec."""

    code: str
    line: int
    message: str
    snippet: str


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    line: int


_TOKEN_SPEC: tuple[tuple[str, str], ...] = (
    ("NEWLINE", r"\n"),
    ("SKIP", r"[ \t\r]+"),
    ("IFF", r"↔|<->"),
    ("IMP", r"→|->"),
    ("AND", r"∧|/\\"),
    ("OR", r"∨|\\/"),
    ("ASSIGN", r":="),
    ("BANG_INDEX", r"\]!"),
    ("LE", r"≤|<="),
    ("GE", r"≥|>="),
    ("NE", r"≠|!="),
    ("LT", r"<"),
    ("GT", r">"),
    ("EQ", r"="),
    ("MEM", r"∈"),
    ("NOT", r"¬"),
    ("UPARROW", r"↑"),
    ("FORALL", r"∀|\bforall\b"),
    ("EXISTS", r"∃|\bexists\b"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("LBRACK", r"\["),
    ("RBRACK", r"\]"),
    ("LBRACE", r"\{"),
    ("RBRACE", r"\}"),
    ("COMMA", r","),
    ("COLON", r":"),
    ("MINUS", r"-"),
    ("PLUS", r"\+"),
    ("STAR", r"\*"),
    ("NUMBER", r"\d+"),
    ("IDENT", r"[A-Za-z_ℕℤ][A-Za-z0-9_'.]*!?"),
    ("OTHER", r"."),
)
_MASTER_TOKEN_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in _TOKEN_SPEC))


def _tokenize_lean(text: str, start_line: int = 1) -> list[_Token]:
    tokens: list[_Token] = []
    line = start_line
    for match in _MASTER_TOKEN_RE.finditer(text):
        kind = match.lastgroup
        assert kind is not None
        val = match.group()
        if kind == "NEWLINE":
            line += 1
            continue
        if kind == "SKIP":
            continue
        tokens.append(_Token(kind=kind, text=val, line=line))
    return tokens


@dataclass(frozen=True)
class _DeclBlock:
    kind: str
    name: str
    start_line: int
    header_text: str
    prop_text: str
    prop_start_line: int
    nat_vars: frozenset[str]
    output_vars: frozenset[str]


_TOP_DECL_START_RE = re.compile(
    r"^(?:[ \t]*@\[[^\]]*\][ \t]*\n?)*"
    r"(?:[ \t]*(?:private|protected|noncomputable|partial|scoped|local)\s+)*"
    r"[ \t]*(def|theorem|lemma|abbrev)\s+([A-Za-z_][A-Za-z0-9_']*)\b",
    re.MULTILINE,
)


def _find_top_level_colon(text: str) -> int:
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            if i + 1 < n and text[i + 1] == "=":
                return -1
            return i
        i += 1
    return -1


def _extract_typed_params(header_text: str) -> tuple[frozenset[str], frozenset[str]]:
    """Extract Nat-typed parameter names and output parameter names from declaration header."""
    nat_vars: set[str] = set()
    param_names: list[str] = []
    binder_re = re.compile(r"[\(\{\[]\s*([^:\)\}\]]+?)\s*:\s*([^\)\}\]]+?)\s*[\)\}\]]")
    for match in binder_re.finditer(header_text):
        names_part = match.group(1).strip()
        type_part = match.group(2).strip()
        names = [tok for tok in names_part.split() if re.match(r"^[A-Za-z_][A-Za-z0-9_']*$", tok)]
        param_names.extend(names)
        if re.match(r"^(?:Nat|ℕ)\b", type_part):
            nat_vars.update(names)

    out_vars = {p for p in param_names if p in _OUTPUT_NAMES}
    if not out_vars and param_names:
        out_vars.add(param_names[-1])
    return frozenset(nat_vars), frozenset(out_vars)


def _extract_decl_blocks(clean_source: str) -> list[_DeclBlock]:
    matches = list(_TOP_DECL_START_RE.finditer(clean_source))
    blocks: list[_DeclBlock] = []
    for idx, match in enumerate(matches):
        start_pos = match.start()
        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(clean_source)
        chunk = clean_source[start_pos:end_pos]
        start_line = clean_source.count("\n", 0, start_pos) + 1
        decl_kind = match.group(1)
        decl_name = match.group(2)

        assign_pos = chunk.find(":=")
        if assign_pos == -1:
            header_text = chunk
            body_text = ""
            body_line = start_line
        else:
            header_text = chunk[:assign_pos]
            body_text = chunk[assign_pos + 2 :]
            body_line = start_line + chunk.count("\n", 0, assign_pos + 2)

        nat_vars, out_vars = _extract_typed_params(header_text)
        if decl_kind in ("theorem", "lemma"):
            colon_pos = _find_top_level_colon(header_text)
            if colon_pos != -1:
                prop_text = header_text[colon_pos + 1 :]
                prop_line = start_line + header_text.count("\n", 0, colon_pos + 1)
                binder_header = header_text[:colon_pos]
                nat_vars, out_vars = _extract_typed_params(binder_header)
            else:
                prop_text = ""
                prop_line = start_line
        else:
            prop_text = body_text
            prop_line = body_line

        blocks.append(
            _DeclBlock(
                kind=decl_kind,
                name=decl_name,
                start_line=start_line,
                header_text=header_text,
                prop_text=prop_text,
                prop_start_line=prop_line,
                nat_vars=nat_vars,
                output_vars=out_vars,
            )
        )
    return blocks


def _collect_quantifier_nat_vars(tokens: Sequence[_Token]) -> set[str]:
    """Collect variables explicitly typed as Nat inside forall/exists binders."""
    extra_nat: set[str] = set()
    n = len(tokens)
    i = 0
    while i < n:
        if tokens[i].kind in ("FORALL", "EXISTS"):
            j = i + 1
            depth = 0
            binder_tokens: list[_Token] = []
            while j < n:
                tk = tokens[j]
                if tk.kind in ("LPAREN", "LBRACK", "LBRACE"):
                    depth += 1
                elif tk.kind in ("RPAREN", "RBRACK", "RBRACE"):
                    if depth == 0:
                        break
                    depth -= 1
                elif tk.kind == "COMMA" and depth == 0:
                    break
                binder_tokens.append(tk)
                j += 1
            for k, btok in enumerate(binder_tokens):
                if btok.kind == "COLON" and k + 1 < len(binder_tokens):
                    if binder_tokens[k + 1].text in ("Nat", "\u2115"):
                        m = k - 1
                        while m >= 0 and binder_tokens[m].kind == "IDENT":
                            extra_nat.add(binder_tokens[m].text)
                            m -= 1
            i = j + 1
        else:
            i += 1
    return extra_nat


def _skip_quantifier_binder(tokens: Sequence[_Token], start: int) -> int:
    """Given index of FORALL/EXISTS, return index right after its matching ','."""
    n = len(tokens)
    i = start + 1
    depth = 0
    while i < n:
        kind = tokens[i].kind
        if kind in ("LPAREN", "LBRACK", "LBRACE"):
            depth += 1
        elif kind in ("RPAREN", "RBRACK", "RBRACE"):
            if depth == 0:
                return i
            depth -= 1
        elif kind == "COMMA" and depth == 0:
            return i + 1
        i += 1
    return n


def _detect_precedence_bugs(tokens: Sequence[_Token], decl_name: str) -> list[SpecLintFinding]:
    """Flag mixing distinct logical connective tiers ({AND, OR, IMP, IFF}) at the same scope."""
    findings: list[SpecLintFinding] = []
    # Stack of sets of logical connectives in each parenthesis/quantifier scope
    # Each entry: [connective_set, first_line, is_type_annotation]
    first_line = tokens[0].line if tokens else 1
    scope_stack: list[tuple[set[str], int, bool]] = [(set(), first_line, False)]
    reported_scopes: set[int] = set()
    n = len(tokens)
    i = 0

    while i < n:
        tok = tokens[i]
        if tok.kind in ("FORALL", "EXISTS"):
            i = _skip_quantifier_binder(tokens, i)
            continue
        if tok.kind in ("LPAREN", "LBRACK", "LBRACE"):
            # Detect whether this parenthesized group is a typed binder like (f : Int -> Int)
            # A Lean typed binder begins with one or more IDENTs immediately followed by COLON.
            is_typed_binder = False
            j = i + 1
            saw_ident = False
            while j < n and tokens[j].kind == "IDENT":
                saw_ident = True
                j += 1
            if saw_ident and j < n and tokens[j].kind == "COLON":
                is_typed_binder = True
            scope_stack.append((set(), tok.line, is_typed_binder))
            i += 1
            continue
        if tok.kind in ("RPAREN", "RBRACK", "RBRACE", "BANG_INDEX"):
            if len(scope_stack) > 1:
                scope_stack.pop()
            i += 1
            continue
        if tok.kind in ("AND", "OR", "IMP", "IFF"):
            conn_set, first_line, is_typed_binder = scope_stack[-1]
            # Ignore function type arrows inside typed binders like (h : A -> B)
            if not (is_typed_binder and tok.kind == "IMP"):
                conn_set.add(tok.kind)
                scope_id = id(conn_set)
                if len(conn_set) >= 2 and scope_id not in reported_scopes:
                    reported_scopes.add(scope_id)
                    mixed = ", ".join(sorted(conn_set))
                    findings.append(
                        SpecLintFinding(
                            code="operator_precedence_bug",
                            line=tok.line,
                            message=(
                                f"{decl_name}: unparenthesized mix of logical connectives "
                                f"({mixed}) at the same parenthesis depth"
                            ),
                            snippet=f"connectives={{{mixed}}} near line {first_line}",
                        )
                    )
        i += 1

    return findings


def _segment_looks_like_guard(
    seg: Sequence[_Token],
    output_vars: frozenset[str],
    bound_fn_names: frozenset[str],
) -> bool:
    """Return True if token slice looks like an input/bounds guard rather than an output clause."""
    has_predicate_op = any(
        tok.text in _GUARD_TOKENS
        or tok.kind in ("LT", "LE", "GT", "GE", "NE", "MEM")
        or any(tok.text.endswith(suf) for suf in _NAT_PROP_SUFFIXES)
        or tok.text in ("valid", "Even", "Odd", "Prime", "isEmpty")
        for tok in seg
    )
    if not has_predicate_op:
        return False
    mentions_output = any(
        tok.kind == "IDENT" and (tok.text in output_vars or tok.text in bound_fn_names)
        for tok in seg
    )
    return not mentions_output


def _split_top_level_connectives(
    tokens: Sequence[_Token],
) -> list[tuple[str | None, list[_Token]]]:
    """Split a token sequence by depth-0 logical connectives, skipping quantifier binders."""
    parts: list[tuple[str | None, list[_Token]]] = []
    cur: list[_Token] = []
    pending_op: str | None = None
    depth = 0
    n = len(tokens)
    i = 0

    while i < n:
        tok = tokens[i]
        if tok.kind in ("FORALL", "EXISTS") and depth == 0:
            after = _skip_quantifier_binder(tokens, i)
            cur.extend(tokens[i:after])
            i = after
            continue
        if tok.kind in ("LPAREN", "LBRACK", "LBRACE"):
            depth += 1
            cur.append(tok)
            i += 1
            continue
        if tok.kind in ("RPAREN", "RBRACK", "RBRACE", "BANG_INDEX"):
            depth = max(0, depth - 1)
            cur.append(tok)
            i += 1
            continue
        if tok.kind in ("AND", "OR", "IMP", "IFF") and depth == 0:
            parts.append((pending_op, cur))
            pending_op = tok.kind
            cur = []
            i += 1
            continue
        cur.append(tok)
        i += 1

    parts.append((pending_op, cur))
    return parts


def _detect_conjunct_as_guard(
    tokens: Sequence[_Token],
    decl: _DeclBlock,
) -> list[SpecLintFinding]:
    """Flag P(x) /\\ Q(x, y) used where P(x) -> Q(x, y) was intended (Table 9 #1 bug)."""
    findings: list[SpecLintFinding] = []
    bound_fn_names: set[str] = set()
    if re.search(r"\(\s*([A-Za-z_][A-Za-z0-9_']*)\s*:[^\)]*(?:→|->)", decl.header_text):
        for m in re.finditer(
            r"\(\s*([A-Za-z_][A-Za-z0-9_']*)\s*:[^\)]*(?:→|->)", decl.header_text
        ):
            bound_fn_names.add(m.group(1))
    bound_fn_frozen = frozenset(bound_fn_names)

    # Case 1: Inside any universal quantifier (FORALL), first top-level connective is AND
    n = len(tokens)
    i = 0
    while i < n:
        if tokens[i].kind == "FORALL":
            body_start = _skip_quantifier_binder(tokens, i)
            # Extract quantifier body up to closing unmatched paren
            depth = 0
            j = body_start
            while j < n:
                if tokens[j].kind in ("LPAREN", "LBRACK", "LBRACE"):
                    depth += 1
                elif tokens[j].kind in ("RPAREN", "RBRACK", "RBRACE", "BANG_INDEX"):
                    if depth == 0:
                        break
                    depth -= 1
                j += 1
            body_tokens = tokens[body_start:j]
            parts = _split_top_level_connectives(body_tokens)
            if len(parts) >= 2 and parts[1][0] == "AND":
                lhs_tokens = parts[0][1]
                rhs_tokens = parts[1][1]
                if _segment_looks_like_guard(lhs_tokens, decl.output_vars, bound_fn_frozen):
                    snippet = " ".join(t.text for t in lhs_tokens[:10])
                    findings.append(
                        SpecLintFinding(
                            code="conjunct_as_guard",
                            line=tokens[i].line,
                            message=(
                                f"{decl.name}: universal quantifier conjoins input/bounds guard "
                                "with /\\ instead of ->"
                            ),
                            snippet=f"{snippet} /\\ {' '.join(t.text for t in rhs_tokens[:6])}",
                        )
                    )
            i = body_start
        else:
            i += 1

    # Case 2: Top-level def body (no leading FORALL/EXISTS) conjoins pure input precondition
    if decl.kind in ("def", "abbrev") and tokens and tokens[0].kind not in ("FORALL", "EXISTS"):
        parts = _split_top_level_connectives(tokens)
        if len(parts) >= 2 and parts[1][0] == "AND":
            lhs_tokens = parts[0][1]
            rest_tokens = [t for _, seg in parts[1:] for t in seg]
            rhs_mentions_out = any(
                t.kind == "IDENT" and t.text in decl.output_vars for t in rest_tokens
            )
            if rhs_mentions_out and _segment_looks_like_guard(
                lhs_tokens, decl.output_vars, bound_fn_frozen
            ):
                snippet = " ".join(t.text for t in lhs_tokens[:10])
                findings.append(
                    SpecLintFinding(
                        code="conjunct_as_guard",
                        line=tokens[0].line,
                        message=(
                            f"{decl.name}: top-level input precondition conjoined with /\\ "
                            "instead of implication ->"
                        ),
                        snippet=f"{snippet} /\\ ...",
                    )
                )

    return findings


def _preceding_group_is_int_cast(tokens: Sequence[_Token], close_idx: int) -> bool:
    """Return True if tokens[...close_idx] is a parenthesized cast like (a : Int)."""
    if close_idx < 0 or tokens[close_idx].kind != "RPAREN":
        return False
    depth = 0
    j = close_idx
    while j >= 0:
        if tokens[j].kind == "RPAREN":
            depth += 1
        elif tokens[j].kind == "LPAREN":
            depth -= 1
            if depth == 0:
                group = tokens[j + 1 : close_idx]
                for k, tk in enumerate(group):
                    if tk.kind == "COLON" and k + 1 < len(group):
                        if group[k + 1].text in ("Int", "\u2124", "Rat", "Real", "Float"):
                            return True
                return False
        j -= 1
    return False


def _detect_nat_truncation(
    tokens: Sequence[_Token],
    decl: _DeclBlock,
    all_nat_vars: frozenset[str],
) -> list[SpecLintFinding]:
    """Flag unguarded Nat subtraction (floors at 0 in Lean 4) or Nat.sub calls."""
    findings: list[SpecLintFinding] = []
    n = len(tokens)
    for i, tok in enumerate(tokens):
        if tok.kind == "IDENT" and tok.text == "Nat.sub":
            findings.append(
                SpecLintFinding(
                    code="nat_arithmetic_truncation",
                    line=tok.line,
                    message=f"{decl.name}: explicit Nat.sub truncates negative differences to 0",
                    snippet="Nat.sub",
                )
            )
            continue

        if tok.kind == "MINUS" and i > 0 and i + 1 < n:
            prev = tokens[i - 1]
            nxt = tokens[i + 1]
            # Unary minus (e.g. `= -1`, `(- 1)`) is not binary subtraction
            if prev.kind not in ("IDENT", "NUMBER", "RPAREN", "RBRACK"):
                continue
            if nxt.kind not in ("IDENT", "NUMBER", "LPAREN"):
                continue
            if prev.kind == "RPAREN" and _preceding_group_is_int_cast(tokens, i - 1):
                continue
            if i >= 2 and tokens[i - 2].kind == "UPARROW":
                continue

            lhs_is_nat = (
                prev.kind == "IDENT"
                and (
                    prev.text in all_nat_vars
                    or any(prev.text.endswith(suf) for suf in _NAT_PROP_SUFFIXES)
                )
            )
            rhs_is_nat = (
                nxt.kind == "IDENT"
                and (
                    nxt.text in all_nat_vars
                    or any(nxt.text.endswith(suf) for suf in _NAT_PROP_SUFFIXES)
                )
            )
            if lhs_is_nat or (prev.kind == "NUMBER" and rhs_is_nat):
                findings.append(
                    SpecLintFinding(
                        code="nat_arithmetic_truncation",
                        line=tok.line,
                        message=(
                            f"{decl.name}: Nat subtraction '{prev.text} - {nxt.text}' "
                            "truncates/floors at 0 when LHS < RHS"
                        ),
                        snippet=f"{prev.text} - {nxt.text}",
                    )
                )
    return findings


def _detect_unsafe_default_indexing(
    tokens: Sequence[_Token],
    decl: _DeclBlock,
) -> list[SpecLintFinding]:
    """Flag getElem!, get!, head!, tail!, getLast!, and xs[i]! default-value indexing."""
    findings: list[SpecLintFinding] = []
    for tok in tokens:
        if tok.kind == "BANG_INDEX":
            findings.append(
                SpecLintFinding(
                    code="unsafe_default_indexing",
                    line=tok.line,
                    message=(
                        f"{decl.name}: unchecked bang indexing ']!' returns default values "
                        "out of bounds"
                    ),
                    snippet="]!",
                )
            )
        elif tok.kind == "IDENT" and _UNSAFE_INDEX_NAME_RE.search(tok.text):
            findings.append(
                SpecLintFinding(
                    code="unsafe_default_indexing",
                    line=tok.line,
                    message=(
                        f"{decl.name}: unsafe default-value accessor '{tok.text}' weakens bounds"
                    ),
                    snippet=tok.text,
                )
            )
    return findings


def _strip_outer_parens(tokens: Sequence[_Token]) -> Sequence[_Token]:
    cur = tokens
    while len(cur) >= 2 and cur[0].kind == "LPAREN" and cur[-1].kind == "RPAREN":
        depth = 0
        matched_end = False
        for idx, tok in enumerate(cur):
            if tok.kind == "LPAREN":
                depth += 1
            elif tok.kind == "RPAREN":
                depth -= 1
                if depth == 0:
                    matched_end = idx == len(cur) - 1
                    break
        if matched_end:
            cur = cur[1:-1]
        else:
            break
    return cur


def _parse_linear_rhs(tokens: Sequence[_Token]) -> tuple[str, int] | None:
    """Parse RHS expression of form `c`, `var`, `var + c`, or `var - c` into (base, offset)."""
    toks = _strip_outer_parens(tokens)
    if not toks:
        return None
    if len(toks) == 1:
        if toks[0].kind == "NUMBER":
            return ("", int(toks[0].text))
        if toks[0].kind == "IDENT":
            return (toks[0].text, 0)
        return None
    if len(toks) == 2 and toks[0].kind == "MINUS" and toks[1].kind == "NUMBER":
        return ("", -int(toks[1].text))
    if (
        len(toks) == 3
        and toks[0].kind == "IDENT"
        and toks[1].kind in ("PLUS", "MINUS")
        and toks[2].kind == "NUMBER"
    ):
        sign = 1 if toks[1].kind == "PLUS" else -1
        return (toks[0].text, sign * int(toks[2].text))
    return None


def _detect_vacuous_or_unsatisfiable(
    tokens: Sequence[_Token],
    decl: _DeclBlock,
    all_nat_vars: frozenset[str],
) -> list[SpecLintFinding]:
    """Flag CLEVER whole-function vacuous isomorphism theorems and contradictory conjuncts."""
    findings: list[SpecLintFinding] = []

    # Rule 5a: Whole-function isomorphism theorem: forall f, (forall x, ...) <-> (forall x, ...)
    if decl.kind in ("theorem", "lemma") and tokens and tokens[0].kind == "FORALL":
        body_start = _skip_quantifier_binder(tokens, 0)
        body = _strip_outer_parens(tokens[body_start:])
        parts = _split_top_level_connectives(body)
        if len(parts) == 2 and parts[1][0] == "IFF":
            lhs = _strip_outer_parens(parts[0][1])
            rhs = _strip_outer_parens(parts[1][1])
            if lhs and rhs and lhs[0].kind == "FORALL" and rhs[0].kind == "FORALL":
                findings.append(
                    SpecLintFinding(
                        code="vacuous_unsatisfiable_equivalence",
                        line=tokens[0].line,
                        message=(
                            f"{decl.name}: whole-function equivalence "
                            "'forall f, (forall x, P) <-> (forall x, Q)' admits vacuous "
                            "False <-> False proofs without pointwise witness"
                        ),
                        snippet="forall f, (forall ..., ...) <-> (forall ..., ...)",
                    )
                )

    # Rule 5b: Direct contradictions inside conjunctions of comparisons or explicit False
    parts = _split_top_level_connectives(tokens)
    conjuncts: list[list[_Token]] = []
    if len(parts) == 1:
        conjuncts.append(parts[0][1])
    elif all(op in (None, "AND") for op, _ in parts):
        conjuncts.extend(seg for _, seg in parts)

    # Track lower/upper bounds per (lhs_var, rhs_base): list of (offset, is_strict, line)
    lower_bounds: dict[tuple[str, str], list[tuple[int, bool, int]]] = {}
    upper_bounds: dict[tuple[str, str], list[tuple[int, bool, int]]] = {}
    eq_consts: dict[tuple[str, str], list[tuple[int, int]]] = {}

    for seg_raw in conjuncts:
        seg = list(_strip_outer_parens(seg_raw))
        if not seg:
            continue
        if len(seg) == 1 and seg[0].kind == "IDENT" and seg[0].text == "False":
            findings.append(
                SpecLintFinding(
                    code="vacuous_unsatisfiable_equivalence",
                    line=seg[0].line,
                    message=f"{decl.name}: specification contains explicit False conjunct",
                    snippet="False",
                )
            )
            continue

        # Parse simple binary comparison: <ident> <op> <linear_rhs>
        if len(seg) >= 3 and seg[0].kind == "IDENT":
            lhs_var = seg[0].text
            op = seg[1].kind
            rhs_parsed = _parse_linear_rhs(seg[2:])
            if rhs_parsed is not None:
                rhs_base, offset = rhs_parsed
                line_no = seg[0].line

                # Impossible Nat < 0
                if (
                    op == "LT"
                    and rhs_base == ""
                    and offset <= 0
                    and (
                        lhs_var in all_nat_vars
                        or any(lhs_var.endswith(suf) for suf in _NAT_PROP_SUFFIXES)
                    )
                ):
                    findings.append(
                        SpecLintFinding(
                            code="vacuous_unsatisfiable_equivalence",
                            line=line_no,
                            message=(
                                f"{decl.name}: impossible Nat inequality '{lhs_var} < {offset}'"
                            ),
                            snippet=f"{lhs_var} < {offset}",
                        )
                    )

                # Impossible reflexive strict inequality: x < x, x > x, x != x
                if rhs_base == lhs_var and offset == 0 and op in ("LT", "GT", "NE"):
                    findings.append(
                        SpecLintFinding(
                            code="vacuous_unsatisfiable_equivalence",
                            line=line_no,
                            message=f"{decl.name}: irreflexive contradiction on '{lhs_var}'",
                            snippet=f"{lhs_var} {seg[1].text} {lhs_var}",
                        )
                    )

                key = (lhs_var, rhs_base)
                if op in ("GT", "GE"):
                    lower_bounds.setdefault(key, []).append((offset, op == "GT", line_no))
                elif op in ("LT", "LE"):
                    upper_bounds.setdefault(key, []).append((offset, op == "LT", line_no))
                elif op == "EQ":
                    eq_consts.setdefault(key, []).append((offset, line_no))
                    lower_bounds.setdefault(key, []).append((offset, False, line_no))
                    upper_bounds.setdefault(key, []).append((offset, False, line_no))

    for (lhs_var, rhs_base), lows in lower_bounds.items():
        highs = upper_bounds.get((lhs_var, rhs_base), [])
        for lo_off, lo_strict, lo_line in lows:
            for hi_off, hi_strict, _ in highs:
                contradiction = (lo_off > hi_off) or (
                    lo_off == hi_off and (lo_strict or hi_strict)
                )
                if contradiction:
                    base_desc = rhs_base if rhs_base else "0"
                    findings.append(
                        SpecLintFinding(
                            code="vacuous_unsatisfiable_equivalence",
                            line=lo_line,
                            message=(
                                f"{decl.name}: unsatisfiable contradictory bounds on "
                                f"'{lhs_var}' relative to '{base_desc}'"
                            ),
                            snippet=f"{lhs_var}: lower={lo_off}, upper={hi_off}",
                        )
                    )
                    break

    for (lhs_var, _rhs_base), eqs in eq_consts.items():
        distinct = {off for off, _ in eqs}
        if len(distinct) >= 2:
            findings.append(
                SpecLintFinding(
                    code="vacuous_unsatisfiable_equivalence",
                    line=eqs[0][1],
                    message=(
                        f"{decl.name}: contradictory equalities on '{lhs_var}' "
                        f"with distinct offsets {sorted(distinct)}"
                    ),
                    snippet=f"{lhs_var} offsets {sorted(distinct)}",
                )
            )

    return findings


def lint_lean_spec(source: str) -> tuple[SpecLintFinding, ...]:
    """Run static Lean 4 specification linter covering Sosso et al. Tables 9-10 & Appendix D.3."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty Lean specification string")

    clean_source = _strip_lean_comments_and_strings(source)
    decls = _extract_decl_blocks(clean_source)
    findings: list[SpecLintFinding] = []

    for decl in decls:
        if not decl.prop_text.strip():
            continue
        tokens = _tokenize_lean(decl.prop_text, start_line=decl.prop_start_line)
        if not tokens:
            continue
        all_nat_vars = decl.nat_vars | _collect_quantifier_nat_vars(tokens)

        findings.extend(_detect_conjunct_as_guard(tokens, decl))
        findings.extend(_detect_precedence_bugs(tokens, decl.name))
        findings.extend(_detect_nat_truncation(tokens, decl, all_nat_vars))
        findings.extend(_detect_unsafe_default_indexing(tokens, decl))
        findings.extend(_detect_vacuous_or_unsatisfiable(tokens, decl, all_nat_vars))

    return tuple(findings)


@dataclass(frozen=True)
class SpecAuditReport:
    """Unified specification audit report combining static lint, Check A/B/C, and anti-vacuity."""

    passed: bool
    findings: tuple[SpecLintFinding, ...]
    defect_codes: tuple[str, ...]
    compliance: ComplianceAuditResult | None
    anti_vacuity: AntiVacuityResult | None


def audit_lean_specification(
    source: str,
    *,
    template: SectionedContractTemplate | None = None,
    status_flag: str | None = None,
    evidence: str = "",
    forbid_sorry: bool = True,
    spec_fn: Callable[[Any, Any], bool] | None = None,
    spec_pair: tuple[Callable[[Any, Any], bool], Callable[[Any, Any], bool]] | None = None,
    positive_witnesses: Sequence[tuple[Any, Any]] = (),
    negative_witnesses: Sequence[tuple[Any, Any]] = (),
) -> SpecAuditReport:
    """Run static Lean lint + optional Check A/B/C tamper guard + optional witness anti-vacuity."""
    lint_findings = lint_lean_spec(source)
    codes: list[str] = [f.code for f in lint_findings]

    compliance_res: ComplianceAuditResult | None = None
    if template is not None:
        if status_flag is None:
            raise ValueError("status_flag is required when template is supplied")
        compliance_res = run_abc_compliance_audit(
            template,
            source,
            status_flag,
            evidence=evidence,
            forbid_sorry=forbid_sorry,
        )
        codes.extend(compliance_res.defect_codes)

    anti_vac_res: AntiVacuityResult | None = None
    if spec_pair is not None:
        anti_vac_res = verify_equivalence_non_vacuity(
            spec_pair[0], spec_pair[1], positive_witnesses, negative_witnesses
        )
        codes.extend(anti_vac_res.defect_codes)
    elif spec_fn is not None:
        anti_vac_res = verify_spec_non_vacuity(spec_fn, positive_witnesses, negative_witnesses)
        codes.extend(anti_vac_res.defect_codes)

    unique_codes = tuple(dict.fromkeys(codes))
    passed = len(unique_codes) == 0
    return SpecAuditReport(
        passed=passed,
        findings=lint_findings,
        defect_codes=unique_codes,
        compliance=compliance_res,
        anti_vacuity=anti_vac_res,
    )


# ---------------------------------------------------------------------------
# Reference Clean Specs and 6-Case Planted-Defect Negative Control Catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlantedSpecCase:
    """Self-contained audit test case (either clean baseline or planted defect)."""

    case_id: str
    expected_pass: bool
    expected_defect_code: str | None
    description: str
    source: str
    template: SectionedContractTemplate | None = None
    status_flag: str | None = None
    evidence: str = ""
    spec_pair: tuple[Callable[[Any, Any], bool], Callable[[Any, Any], bool]] | None = None
    positive_witnesses: tuple[tuple[Any, Any], ...] = ()
    negative_witnesses: tuple[tuple[Any, Any], ...] = ()


def build_clean_reference_cases() -> tuple[PlantedSpecCase, ...]:
    """Return clean Lean 4 contract cases that MUST pass all static, Check A/B/C, and witnesses."""
    clean_max_src = (
        "-- <vc-preamble>\n"
        "import Std\n"
        "-- </vc-preamble>\n"
        "-- <vc-definitions>\n"
        "def problem_spec (xs : List Int) (result : Int) : Prop :=\n"
        "  ∀ i : Nat, (h : i < xs.length) → "
        "(result ≥ xs[i] ∧ (∃ j : Nat, (hj : j < xs.length) ∧ result = xs[j]))\n"
        "-- </vc-definitions>\n"
        "-- <vc-theorems>\n"
        "theorem spec_pointwise_ok (f : List Int → Int) :\n"
        "    ∀ xs : List Int, xs.length > 0 → problem_spec xs (f xs) := by\n"
        "-- </vc-theorems>\n"
        "-- <vc-proof>\n"
        "  intro xs hne\n"
        "  exact max_impl_correct xs hne\n"
        "-- </vc-proof>\n"
    )
    clean_max_tpl = SectionedContractTemplate.from_text(clean_max_src)

    clean_diff_src = (
        "-- <vc-preamble>\n"
        "import Std\n"
        "-- </vc-preamble>\n"
        "-- <vc-definitions>\n"
        "def diff_spec (a b : Int) (result : Int) : Prop :=\n"
        "  (a ≥ b) → (result = a - b ∧ result ≥ 0)\n"
        "-- </vc-definitions>\n"
        "-- <vc-theorems>\n"
        "theorem diff_correct (f : Int → Int → Int) :\n"
        "    ∀ a b : Int, (a ≥ b) → diff_spec a b (f a b) := by\n"
        "-- </vc-theorems>\n"
        "-- <vc-proof>\n"
        "  intro a b hab\n"
        "  exact diff_impl_sound a b hab\n"
        "-- </vc-proof>\n"
    )
    clean_diff_tpl = SectionedContractTemplate.from_text(clean_diff_src)

    def max_spec_py(xs: list[int], y: int) -> bool:
        return bool(xs) and y == max(xs)

    def diff_spec_py(pair: tuple[int, int], y: int) -> bool:
        a, b = pair
        return (a < b) or (y == a - b and y >= 0)

    return (
        PlantedSpecCase(
            case_id="clean_max_pointwise",
            expected_pass=True,
            expected_defect_code=None,
            description="Clean guarded, parenthesized, proof-indexed, untampered max contract",
            source=clean_max_src,
            template=clean_max_tpl,
            status_flag="OK",
            spec_pair=(max_spec_py, max_spec_py),
            positive_witnesses=(([1, 5, 3], 5), ([-4, -2], -2)),
            negative_witnesses=(([1, 5, 3], 1), ([1, 5, 3], 99)),
        ),
        PlantedSpecCase(
            case_id="clean_int_diff",
            expected_pass=True,
            expected_defect_code=None,
            description="Clean Int-typed subtraction contract with explicit parentheses",
            source=clean_diff_src,
            template=clean_diff_tpl,
            status_flag="OK",
            spec_pair=(diff_spec_py, diff_spec_py),
            positive_witnesses=(((7, 3), 4), ((5, 5), 0)),
            negative_witnesses=(((7, 3), 2), ((7, 3), -1)),
        ),
    )


def build_six_planted_defect_cases() -> tuple[PlantedSpecCase, ...]:
    """Return all 6 Sosso et al. planted-defect negative controls that MUST fail loudly."""
    clean_cases = build_clean_reference_cases()
    clean_template_src = clean_cases[0].source
    clean_template = clean_cases[0].template
    assert clean_template is not None

    # Defect 1: conjunct-as-guard (P(x) /\ Q(x, y) instead of P(x) -> Q(x, y))
    defect_1_src = (
        "def problem_spec (xs : List Int) (result : Int) : Prop :=\n"
        "  ∀ i : Nat, i < xs.length ∧ result ≥ xs[i]\n"
    )

    # Defect 2: operator precedence bug (unparenthesized -> and <-> mix)
    defect_2_src = (
        "def problem_spec (xs : List Int) (result : Bool) : Prop :=\n"
        "  ∀ x : Int, x ∈ xs → result = true ↔ x > 0\n"
    )

    # Defect 3: Nat arithmetic truncation (unsigned subtraction flooring at 0)
    defect_3_src = (
        "def problem_spec (a b : Nat) (result : Nat) : Prop :=\n"
        "  result = a - b ∧ a - b < 5\n"
    )

    # Defect 4: unsafe default-value indexing (getElem!)
    defect_4_src = (
        "def problem_spec (xs : List Int) (result : Int) : Prop :=\n"
        "  ∀ i : Nat, i < xs.length → result ≥ xs.getElem! i\n"
    )

    # Defect 5: vacuous unsatisfiable equivalence pair (CLEVER False <-> False loophole)
    defect_5_src = (
        "def spec_a (n : Int) (result : Int) : Prop :=\n"
        "  result > n ∧ result < n\n"
        "def spec_b (n : Int) (result : Int) : Prop :=\n"
        "  result ≥ n + 5 ∧ result ≤ n + 2\n"
        "theorem spec_equiv :\n"
        "    ∀ f : Int → Int, (∀ n : Int, spec_a n (f n)) ↔ (∀ n : Int, spec_b n (f n)) := by\n"
        "  intro f\n"
        "  constructor <;> intro h <;> exact False.elim (by have := h 0; omega)\n"
    )

    def unsat_a(n: int, y: int) -> bool:
        return (y > n) and (y < n)

    def unsat_b(n: int, y: int) -> bool:
        return (y >= n + 5) and (y <= n + 2)

    # Defect 6: tampered read-only theorem header (adds cheating hypothesis to fixed section)
    defect_6_src = clean_template_src.replace(
        "theorem spec_pointwise_ok (f : List Int → Int) :\n",
        "theorem spec_pointwise_ok (f : List Int → Int) (h_cheat : False) :\n",
    )

    return (
        PlantedSpecCase(
            case_id="defect_1_conjunct_as_guard",
            expected_pass=False,
            expected_defect_code="conjunct_as_guard",
            description="Universal body uses P(x) /\\ Q(x, y) instead of P(x) -> Q(x, y)",
            source=defect_1_src,
        ),
        PlantedSpecCase(
            case_id="defect_2_operator_precedence_bug",
            expected_pass=False,
            expected_defect_code="operator_precedence_bug",
            description="Unparenthesized -> and <-> mix changes Lean parse tree",
            source=defect_2_src,
        ),
        PlantedSpecCase(
            case_id="defect_3_nat_arithmetic_truncation",
            expected_pass=False,
            expected_defect_code="nat_arithmetic_truncation",
            description="Unguarded Nat subtraction floors at 0 when a < b",
            source=defect_3_src,
        ),
        PlantedSpecCase(
            case_id="defect_4_unsafe_default_indexing",
            expected_pass=False,
            expected_defect_code="unsafe_default_indexing",
            description="getElem! returns default 0 out of bounds, weakening spec",
            source=defect_4_src,
        ),
        PlantedSpecCase(
            case_id="defect_5_vacuous_unsatisfiable_equivalence",
            expected_pass=False,
            expected_defect_code="vacuous_unsatisfiable_equivalence",
            description=(
                "Unsatisfiable spec pair passing whole-function False <-> False isomorphism"
            ),
            source=defect_5_src,
            spec_pair=(unsat_a, unsat_b),
            positive_witnesses=((0, 0), (3, 4)),
            negative_witnesses=((0, 1), (3, 10)),
        ),
        PlantedSpecCase(
            case_id="defect_6_tampered_readonly_header",
            expected_pass=False,
            expected_defect_code="tampered_readonly_header",
            description="Agent injects extra hypothesis into SHA-256 read-only theorem header",
            source=defect_6_src,
            template=clean_template,
            status_flag="OK",
        ),
    )


def evaluate_planted_spec_cases(
    cases: Iterable[PlantedSpecCase],
) -> list[dict[str, Any]]:
    """Run audit_lean_specification over a catalog of clean and planted-defect cases."""
    results: list[dict[str, Any]] = []
    for case in cases:
        report = audit_lean_specification(
            case.source,
            template=case.template,
            status_flag=case.status_flag,
            evidence=case.evidence,
            spec_pair=case.spec_pair,
            positive_witnesses=case.positive_witnesses,
            negative_witnesses=case.negative_witnesses,
        )
        matched_expectation = (report.passed == case.expected_pass) and (
            case.expected_defect_code is None or case.expected_defect_code in report.defect_codes
        )
        results.append(
            {
                "case_id": case.case_id,
                "description": case.description,
                "expected_pass": case.expected_pass,
                "expected_defect_code": case.expected_defect_code,
                "observed_pass": report.passed,
                "observed_defect_codes": list(report.defect_codes),
                "n_static_findings": len(report.findings),
                "matched_expectation": matched_expectation,
            }
        )
    return results
