"""Zero-token static detector for flawed multiset equality checks via set() and len()."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d10_set_len_multiset_equality"
TITLE = "Flawed Multiset Equality via set(A) == set(B) and len(A) == len(B)"
FAILURE_CLASS = "identity_violation"

_UNIQUE_PRODUCER_FUNCS = frozenset({"set", "frozenset", "range", "unique", "dict"})
_UNIQUE_PRODUCER_METHODS = frozenset({"keys", "unique", "fromkeys"})
_UNIQUE_ANNOTATION_NAMES = frozenset(
    {
        "set",
        "frozenset",
        "dict",
        "Mapping",
        "MutableMapping",
        "AbstractSet",
        "MutableSet",
        "Set",
        "KeysView",
        "OrderedDict",
        "defaultdict",
    }
)
_MUTATING_METHODS = frozenset({"append", "extend", "insert"})


def _iter_local_nodes(root: ast.AST) -> Any:
    """Yield AST descendants inside `root` without descending into nested defs/classes."""
    stack = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _canonical(node: ast.AST) -> str:
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def _is_distinct_const_seq(node: ast.AST) -> bool:
    if not isinstance(node, (ast.List, ast.Tuple)):
        return False
    vals: list[Any] = []
    for elt in node.elts:
        if not isinstance(elt, ast.Constant):
            return False
        vals.append(elt.value)
    try:
        return len(vals) == len(set(vals))
    except TypeError:
        return False


def _is_inherently_unique(node: ast.AST, unique_vars: set[str] | None = None) -> bool:
    if unique_vars and isinstance(node, ast.Name) and node.id in unique_vars:
        return True
    if isinstance(node, (ast.Set, ast.SetComp, ast.Dict, ast.DictComp)):
        return True
    if _is_distinct_const_seq(node):
        return True
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in _UNIQUE_PRODUCER_FUNCS:
            return True
        if isinstance(fn, ast.Attribute) and fn.attr in _UNIQUE_PRODUCER_METHODS:
            return True
        if (
            isinstance(fn, ast.Name)
            and fn.id in ("sorted", "list", "tuple")
            and len(node.args) == 1
        ):
            return _is_inherently_unique(node.args[0], unique_vars)
    return False


def _annotation_is_unique(ann: ast.AST | None) -> bool:
    if ann is None:
        return False
    base = ann.value if isinstance(ann, ast.Subscript) else ann
    if isinstance(base, ast.Name) and base.id in _UNIQUE_ANNOTATION_NAMES:
        return True
    if isinstance(base, ast.Attribute) and base.attr in _UNIQUE_ANNOTATION_NAMES:
        return True
    return False


def _collect_unique_vars(scope: ast.AST) -> set[str]:
    unique_vars: set[str] = set()
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for arg in scope.args.posonlyargs + scope.args.args + scope.args.kwonlyargs:
            if _annotation_is_unique(arg.annotation):
                unique_vars.add(arg.arg)

    store_counts: dict[str, int] = {}
    mutated: set[str] = set()
    assigns: list[tuple[str, ast.AST | None, ast.AST | None]] = []

    for node in _iter_local_nodes(scope):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            store_counts[node.id] = store_counts.get(node.id, 0) + 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in _MUTATING_METHODS and isinstance(node.func.value, ast.Name):
                mutated.add(node.func.value.id)
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            assigns.append((node.targets[0].id, node.value, None))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            assigns.append((node.target.id, node.value, node.annotation))

    for _ in range(2):
        for name, val, ann in assigns:
            if name in mutated or store_counts.get(name, 0) > 1:
                continue
            if _annotation_is_unique(ann) or (
                val is not None and _is_inherently_unique(val, unique_vars)
            ):
                unique_vars.add(name)

    return {v for v in unique_vars if v not in mutated and store_counts.get(v, 0) <= 1}


def _extract_single_arg_call(node: ast.AST, names: frozenset[str]) -> ast.AST | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in names
        and len(node.args) == 1
        and not node.keywords
    ):
        return node.args[0]
    return None


def _extract_pair_compare(
    node: ast.AST, func_names: frozenset[str], target_op: type[ast.cmpop]
) -> tuple[str, str, ast.AST, ast.AST] | None:
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
        return None
    if not isinstance(node.ops[0], target_op):
        return None
    left_arg = _extract_single_arg_call(node.left, func_names)
    right_arg = _extract_single_arg_call(node.comparators[0], func_names)
    if left_arg is None or right_arg is None:
        return None
    c1, c2 = _canonical(left_arg), _canonical(right_arg)
    if c1 == c2:
        return None
    if c1 <= c2:
        return (c1, c2, left_arg, right_arg)
    return (c2, c1, right_arg, left_arg)


def _extract_uniqueness_guarded_exprs(scope: ast.AST) -> set[str]:
    guarded: set[str] = set()
    for node in _iter_local_nodes(scope):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            if not isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                continue
            a, b = node.left, node.comparators[0]
            for first, second in ((a, b), (b, a)):
                arg_len_outer = _extract_single_arg_call(first, frozenset({"len"}))
                arg_len_plain = _extract_single_arg_call(second, frozenset({"len"}))
                if arg_len_outer is not None and arg_len_plain is not None:
                    inner_set = _extract_single_arg_call(
                        arg_len_outer, frozenset({"set", "frozenset"})
                    )
                    if inner_set is not None and _canonical(inner_set) == _canonical(arg_len_plain):
                        guarded.add(_canonical(arg_len_plain))
    return guarded


def _collect_bool_aliases(scope: ast.AST) -> dict[str, ast.AST]:
    counts: dict[str, int] = {}
    aliases: dict[str, ast.AST] = {}
    for node in _iter_local_nodes(scope):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            counts[node.id] = counts.get(node.id, 0) + 1
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and isinstance(node.value, ast.Compare):
                aliases[tgt.id] = node.value
    return {k: v for k, v in aliases.items() if counts.get(k, 0) == 1}


def _resolve_expr(node: ast.AST, aliases: dict[str, ast.AST]) -> ast.AST:
    if isinstance(node, ast.Name) and node.id in aliases:
        return aliases[node.id]
    return node


def _flatten_boolop(node: ast.BoolOp, op_type: type[ast.boolop]) -> list[ast.AST]:
    out: list[ast.AST] = []
    for val in node.values:
        if isinstance(val, ast.BoolOp) and isinstance(val.op, op_type):
            out.extend(_flatten_boolop(val, op_type))
        else:
            out.append(val)
    return out


def _returns_bool_false(stmts: list[ast.stmt]) -> bool:
    if len(stmts) != 1 or not isinstance(stmts[0], ast.Return):
        return False
    val = stmts[0].value
    return isinstance(val, ast.Constant) and val.value in (False, 0, 0.0)


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []

    findings: list[dict[str, Any]] = []
    seen_locs: set[tuple[int, int]] = set()

    def _check_scope(scope: ast.AST, symbol: str) -> None:
        guarded = _extract_uniqueness_guarded_exprs(scope)
        aliases = _collect_bool_aliases(scope)
        unique_vars = _collect_unique_vars(scope)

        def _maybe_report(
            anchor: ast.AST,
            left_expr: ast.AST,
            right_expr: ast.AST,
            c1: str,
            c2: str,
            op_label: str,
        ) -> None:
            if c1 in guarded or c2 in guarded:
                return
            if _is_inherently_unique(left_expr, unique_vars) or _is_inherently_unique(
                right_expr, unique_vars
            ):
                return
            loc = (getattr(anchor, "lineno", 1), getattr(anchor, "col_offset", 0))
            if loc in seen_locs:
                return
            seen_locs.add(loc)
            findings.append(
                {
                    "line": loc[0],
                    "col": loc[1],
                    "symbol": symbol,
                    "confidence": "high",
                    "message": (
                        f"Comparing set(A) {op_label} set(B) together with len(A) {op_label} len(B) "
                        "ignores element multiplicities (e.g. ['a','a','b'] vs ['a','b','b'] both have "
                        "the same set and length); use collections.Counter(A) == collections.Counter(B) "
                        "or sorted(A) == sorted(B) for multiset equality."
                    ),
                }
            )

        for node in _iter_local_nodes(scope):
            if isinstance(node, ast.BoolOp):
                if isinstance(node.op, ast.And):
                    terms = [_resolve_expr(v, aliases) for v in _flatten_boolop(node, ast.And)]
                    cmp_op: type[ast.cmpop] = ast.Eq
                    op_label = "=="
                elif isinstance(node.op, ast.Or):
                    terms = [_resolve_expr(v, aliases) for v in _flatten_boolop(node, ast.Or)]
                    cmp_op = ast.NotEq
                    op_label = "!="
                else:
                    continue

                set_pairs: dict[tuple[str, str], tuple[ast.AST, ast.AST]] = {}
                len_pairs: dict[tuple[str, str], tuple[ast.AST, ast.AST]] = {}
                for t in terms:
                    sp = _extract_pair_compare(t, frozenset({"set", "frozenset"}), cmp_op)
                    if sp is not None:
                        set_pairs[(sp[0], sp[1])] = (sp[2], sp[3])
                    lp = _extract_pair_compare(t, frozenset({"len"}), cmp_op)
                    if lp is not None:
                        len_pairs[(lp[0], lp[1])] = (lp[2], lp[3])
                for key in set_pairs.keys() & len_pairs.keys():
                    left_expr, right_expr = set_pairs[key]
                    _maybe_report(node, left_expr, right_expr, key[0], key[1], op_label)

            if (
                isinstance(node, ast.If)
                and len(node.body) == 1
                and isinstance(node.body[0], ast.If)
            ):
                outer_test = _resolve_expr(node.test, aliases)
                inner_test = _resolve_expr(node.body[0].test, aliases)
                sp1 = _extract_pair_compare(outer_test, frozenset({"set", "frozenset"}), ast.Eq)
                lp2 = _extract_pair_compare(inner_test, frozenset({"len"}), ast.Eq)
                lp1 = _extract_pair_compare(outer_test, frozenset({"len"}), ast.Eq)
                sp2 = _extract_pair_compare(inner_test, frozenset({"set", "frozenset"}), ast.Eq)
                if sp1 is not None and lp2 is not None and sp1[:2] == lp2[:2]:
                    _maybe_report(node, sp1[2], sp1[3], sp1[0], sp1[1], "==")
                elif lp1 is not None and sp2 is not None and lp1[:2] == sp2[:2]:
                    _maybe_report(node, sp2[2], sp2[3], sp2[0], sp2[1], "==")

        body = getattr(scope, "body", None)
        if isinstance(body, list):
            for idx in range(len(body) - 1):
                st1, st2 = body[idx], body[idx + 1]
                if isinstance(st1, ast.If) and not st1.orelse and _returns_bool_false(st1.body):
                    lp = _extract_pair_compare(
                        _resolve_expr(st1.test, aliases), frozenset({"len"}), ast.NotEq
                    )
                    if lp is not None and isinstance(st2, ast.Return) and st2.value is not None:
                        sp = _extract_pair_compare(
                            _resolve_expr(st2.value, aliases),
                            frozenset({"set", "frozenset"}),
                            ast.Eq,
                        )
                        if sp is not None and sp[:2] == lp[:2]:
                            _maybe_report(st2, sp[2], sp[3], sp[0], sp[1], "==")

    class _ScopeVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.stack.append(node.name)
            _check_scope(node, ".".join(self.stack))
            self.generic_visit(node)
            self.stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.stack.append(node.name)
            _check_scope(node, ".".join(self.stack))
            self.generic_visit(node)
            self.stack.pop()

    _check_scope(tree, "<module>")
    _ScopeVisitor().visit(tree)
    return findings


SELF_TEST_POSITIVES = [
    """
def exact_match(pred, gold):
    if set(pred) == set(gold) and len(pred) == len(gold):
        return 1.0
    return 0.0
""",
    """
def bags_differ(a, b):
    return len(a) != len(b) or set(a) != set(b)
""",
    """
def same_multiset(xs, ys):
    if len(xs) != len(ys):
        return False
    return set(xs) == set(ys)
""",
]

SELF_TEST_NEGATIVES = [
    """
from collections import Counter

def exact_match(pred, gold):
    return 1.0 if Counter(pred) == Counter(gold) else 0.0
""",
    """
def exact_match_unique_guarded(pred, gold):
    assert len(set(pred)) == len(pred)
    return set(pred) == set(gold) and len(pred) == len(gold)
""",
    """
def same_dict_keys(d1, d2):
    return set(d1.keys()) == set(d2.keys()) and len(d1.keys()) == len(d2.keys())
""",
    """
def same_support_only(pred, gold):
    return set(pred) == set(gold)
""",
    """
def matches_distinct_literal_schema(keys):
    expected = ["loss", "acc", "lr"]
    return len(keys) == len(expected) and set(keys) == set(expected)
""",
    """
def same_unique_local(d1, xs):
    k1 = list(d1.keys())
    return len(k1) == len(xs) and set(k1) == set(xs)
""",
]
