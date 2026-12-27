"""Detect in-place sequence shrinkage during direct forward iteration."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d18_list_mutate_during_iteration"
TITLE = "In-place collection shrinkage during direct forward iteration"
FAILURE_CLASS = "symmetry_violation"

_TRY_NODES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


def _expr_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return f"Name:{node.id}"
    if isinstance(node, ast.Attribute):
        base = _expr_key(node.value)
        return f"Attr:{base}.{node.attr}" if base else None
    if isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Slice):
            return None
        base = _expr_key(node.value)
        if not base:
            return None
        return f"Sub:{base}[{ast.dump(node.slice, include_attributes=False)}]"
    return None


def _iter_target_key(iter_node: ast.AST) -> str | None:
    if isinstance(iter_node, ast.Call):
        fn = iter_node.func
        if isinstance(fn, ast.Name) and fn.id == "enumerate" and iter_node.args:
            return _expr_key(iter_node.args[0])
        return None
    return _expr_key(iter_node)


def _block_always_exits(stmts: list[ast.stmt], loop_depth: int) -> bool:
    return any(_stmt_always_exits(s, loop_depth) for s in stmts)


def _stmt_always_exits(stmt: ast.stmt, loop_depth: int) -> bool:
    if isinstance(stmt, (ast.Return, ast.Raise)):
        return True
    if isinstance(stmt, ast.Break) and loop_depth == 0:
        return True
    if isinstance(stmt, ast.If) and stmt.body and stmt.orelse:
        return _block_always_exits(stmt.body, loop_depth) and _block_always_exits(
            stmt.orelse, loop_depth
        )
    return False


def _block_exits_after(stmts: list[ast.stmt], idx: int, loop_depth: int) -> bool:
    for s in stmts[idx + 1 :]:
        if _stmt_always_exits(s, loop_depth):
            return True
    return False


def _is_target_rebound(stmts: list[ast.stmt], target_key: str) -> bool:
    for s in stmts:
        if isinstance(s, ast.Assign):
            for t in s.targets:
                if _expr_key(t) == target_key:
                    return True
        elif isinstance(s, ast.AnnAssign):
            if _expr_key(s.target) == target_key:
                return True
    return False


def _collect_target_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
    return names


def _has_bpy_import(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name == "bpy" or a.name.startswith("bpy.") for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "bpy" or node.module.startswith("bpy."):
                return True
    return False


_BLENDER_RNA_ATTRS = frozenset({"nodes", "objects", "materials", "meshes", "images", "links"})


def _mutation_in_stmt(
    stmt: ast.stmt,
    target_key: str,
    loop_var_names: set[str],
) -> tuple[str, ast.AST] | None:
    if isinstance(stmt, ast.Delete):
        for t in stmt.targets:
            if isinstance(t, ast.Subscript) and _expr_key(t.value) == target_key:
                return ("del", stmt)
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value
        if isinstance(call.func, ast.Attribute) and call.func.attr in ("remove", "pop", "clear"):
            if _expr_key(call.func.value) == target_key:
                if call.func.attr == "remove" and call.args and loop_var_names:
                    arg_names = _collect_target_names(call.args[0])
                    if not (arg_names & loop_var_names):
                        return None
                return (call.func.attr, call)
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and isinstance(stmt.value, ast.Call):
        call = stmt.value
        if isinstance(call.func, ast.Attribute) and call.func.attr == "pop":
            if _expr_key(call.func.value) == target_key:
                return ("pop", call)
    return None


def _scan_stmts(
    stmts: list[ast.stmt],
    target_key: str,
    target_src: str,
    loop_var_names: set[str],
    loop_depth: int,
    parent_exits: bool,
    findings: list[dict[str, Any]],
    seen: set[tuple[int, int, str]],
    symbol: str,
) -> None:
    if _is_target_rebound(stmts, target_key):
        return
    for idx, stmt in enumerate(stmts):
        exits_here = parent_exits or _block_exits_after(stmts, idx, loop_depth)
        mut = _mutation_in_stmt(stmt, target_key, loop_var_names)
        if mut is not None and not exits_here:
            op, node = mut
            line = getattr(node, "lineno", 1)
            col = getattr(node, "col_offset", 0)
            key = (line, col, target_key)
            if key not in seen:
                seen.add(key)
                findings.append(
                    {
                        "line": line,
                        "col": col,
                        "symbol": symbol,
                        "confidence": "high",
                        "message": (
                            f"In-place `{op}` mutates `{target_src}` during direct forward "
                            f"iteration without exiting the loop, shifting indices and silently "
                            f"skipping adjacent elements (breaking permutation invariance)."
                        ),
                    }
                )
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, ast.If):
            _scan_stmts(
                stmt.body, target_key, target_src, loop_var_names, loop_depth, exits_here, findings, seen, symbol
            )
            _scan_stmts(
                stmt.orelse, target_key, target_src, loop_var_names, loop_depth, exits_here, findings, seen, symbol
            )
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            _scan_stmts(
                stmt.body, target_key, target_src, loop_var_names, loop_depth + 1, False, findings, seen, symbol
            )
            _scan_stmts(
                stmt.orelse, target_key, target_src, loop_var_names, loop_depth, exits_here, findings, seen, symbol
            )
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            _scan_stmts(
                stmt.body, target_key, target_src, loop_var_names, loop_depth, exits_here, findings, seen, symbol
            )
        elif isinstance(stmt, _TRY_NODES):
            _scan_stmts(
                stmt.body, target_key, target_src, loop_var_names, loop_depth, exits_here, findings, seen, symbol
            )
            for handler in stmt.handlers:
                _scan_stmts(
                    handler.body,
                    target_key,
                    target_src,
                    loop_var_names,
                    loop_depth,
                    exits_here,
                    findings,
                    seen,
                    symbol,
                )
            _scan_stmts(
                stmt.orelse, target_key, target_src, loop_var_names, loop_depth, exits_here, findings, seen, symbol
            )
            _scan_stmts(
                stmt.finalbody,
                target_key,
                target_src,
                loop_var_names,
                loop_depth,
                exits_here,
                findings,
                seen,
                symbol,
            )
        elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            for case in stmt.cases:
                _scan_stmts(
                    case.body,
                    target_key,
                    target_src,
                    loop_var_names,
                    loop_depth,
                    exits_here,
                    findings,
                    seen,
                    symbol,
                )


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    uses_bpy = _has_bpy_import(tree)

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.visit_FunctionDef(node)  # type: ignore[arg-type]

        def visit_For(self, node: ast.For) -> None:
            tkey = _iter_target_key(node.iter)
            if tkey is not None:
                iter_expr = (
                    node.iter.args[0]
                    if isinstance(node.iter, ast.Call) and node.iter.args
                    else node.iter
                )
                is_blender_rna = (
                    uses_bpy
                    and isinstance(iter_expr, ast.Attribute)
                    and iter_expr.attr in _BLENDER_RNA_ATTRS
                )
                if not is_blender_rna:
                    target_src = ast.unparse(iter_expr)
                    loop_vars = _collect_target_names(node.target)
                    sym = ".".join(self.scope) if self.scope else "<module>"
                    _scan_stmts(
                        node.body, tkey, target_src, loop_vars, 0, False, findings, seen, sym
                    )
            self.generic_visit(node)

    _Visitor().visit(tree)
    return findings


SELF_TEST_POSITIVES = [
    """
def filter_substrings(matches, target):
    for term in matches:
        if term in target and term != target:
            matches.remove(term)
    return matches
""",
    """
class Locator:
    def prune(self, rect):
        for poly in self.items:
            if not rect.contains(poly):
                self.items.remove(poly)
        return self.items
""",
    """
def drop_negatives(values):
    for idx, val in enumerate(values):
        if val < 0:
            del values[idx]
    return values
""",
]

SELF_TEST_NEGATIVES = [
    """
def filter_substrings_clean(matches, target):
    return [m for m in matches if not (m in target and m != target)]
""",
    """
def filter_substrings_copy(matches, target):
    for term in matches[:]:
        if term in target and term != target:
            matches.remove(term)
    return matches
""",
    """
def remove_first_match(matches, target):
    for term in matches:
        if term == target:
            matches.remove(term)
            break
    return matches
""",
    """
def remove_from_other_list(source_items, target_items):
    for item in source_items:
        if item in target_items:
            target_items.remove(item)
    return target_items
""",
    """
def remove_and_conditional_exit(matches, target, return_item):
    for term in matches:
        if term == target:
            matches.remove(term)
            if return_item:
                return term
            else:
                break
    return None
""",
]
