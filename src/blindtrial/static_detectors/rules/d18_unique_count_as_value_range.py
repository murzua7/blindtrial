"""Detect comparing array values directly to range(len(unique(arr))) indices."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d18_unique_count_as_value_range"
TITLE = "Comparing array values directly to range(len(unique(arr))) indices"
FAILURE_CLASS = "symmetry_violation"

_REMAP_CALLS = frozenset(
    {
        "factorize",
        "searchsorted",
        "LabelEncoder",
        "OrdinalEncoder",
        "Categorical",
        "arange",
        "randint",
    }
)


def _call_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Attribute):
        return fn.attr
    if isinstance(fn, ast.Name):
        return fn.id
    return ""


def _expr_key(node: ast.AST) -> str:
    return ast.unparse(node)


def _walk_without_nested_defs(root: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return out


def _extract_unique_arg(node: ast.AST) -> ast.AST | None:
    if isinstance(node, ast.Call) and _call_name(node) == "len" and len(node.args) == 1:
        inner = node.args[0]
        if isinstance(inner, ast.Call) and _call_name(inner) in ("unique", "set") and inner.args:
            return inner.args[0]
    if isinstance(node, ast.Attribute) and node.attr == "size":
        if (
            isinstance(node.value, ast.Call)
            and _call_name(node.value) == "unique"
            and node.value.args
        ):
            return node.value.args[0]
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "shape"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, int)
        and not isinstance(node.slice.value, bool)
        and node.slice.value == 0
    ):
        if (
            isinstance(node.value.value, ast.Call)
            and _call_name(node.value.value) == "unique"
            and node.value.value.args
        ):
            return node.value.value.args[0]
    if (
        isinstance(node, ast.Call)
        and _call_name(node) == "numel"
        and isinstance(node.func, ast.Attribute)
    ):
        if (
            isinstance(node.func.value, ast.Call)
            and _call_name(node.func.value) == "unique"
            and node.func.value.args
        ):
            return node.func.value.args[0]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "nunique"
    ):
        return node.func.value
    return None


def _arr_matches(cmp_side: ast.AST, arr_key: str) -> bool:
    cur = cmp_side
    while True:
        if _expr_key(cur) == arr_key:
            return True
        if isinstance(cur, ast.Subscript):
            cur = cur.value
        else:
            return False


def _is_remapped_in_nodes(fn_nodes: list[ast.AST], arr_key: str) -> bool:
    for sub in fn_nodes:
        if isinstance(sub, ast.Call):
            cn = _call_name(sub)
            if cn == "unique":
                for kw in sub.keywords:
                    if (
                        kw.arg == "return_inverse"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    ):
                        if sub.args and _expr_key(sub.args[0]) == arr_key:
                            return True
            if cn in _REMAP_CALLS:
                for a in sub.args:
                    if _expr_key(a) == arr_key:
                        return True
        if isinstance(sub, (ast.Assign, ast.AnnAssign)):
            targets = list(sub.targets) if isinstance(sub, ast.Assign) else [sub.target]
            val = sub.value
            if val is None:
                continue
            assigned_target = False
            for t in targets:
                if _expr_key(t) == arr_key:
                    assigned_target = True
                elif isinstance(t, (ast.Tuple, ast.List)):
                    if any(_expr_key(el) == arr_key for el in t.elts):
                        assigned_target = True
            if assigned_target:
                for inner in ast.walk(val):
                    if isinstance(inner, ast.Attribute) and inner.attr == "codes":
                        return True
                    if isinstance(inner, ast.Call):
                        cn = _call_name(inner)
                        if cn in (
                            "fit_transform",
                            "transform",
                            "factorize",
                            "searchsorted",
                            "Categorical",
                            "arange",
                            "randint",
                        ):
                            return True
                        if cn == "unique":
                            for kw in inner.keywords:
                                if (
                                    kw.arg == "return_inverse"
                                    and isinstance(kw.value, ast.Constant)
                                    and kw.value.value is True
                                ):
                                    return True
    return False


def _idx_is_reassigned(nodes: list[ast.AST], idx_name: str) -> bool:
    for root in nodes:
        for sub in _walk_without_nested_defs(root) + [root]:
            if isinstance(sub, ast.Assign):
                for t in sub.targets:
                    if isinstance(t, ast.Name) and t.id == idx_name:
                        return True
            elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                if isinstance(sub.target, ast.Name) and sub.target.id == idx_name:
                    return True
            elif isinstance(sub, ast.NamedExpr):
                if isinstance(sub.target, ast.Name) and sub.target.id == idx_name:
                    return True
    return False


def _find_direct_value_cmp(nodes: list[ast.AST], idx_name: str, arr_key: str) -> ast.Compare | None:
    if _idx_is_reassigned(nodes, idx_name):
        return None
    found: ast.Compare | None = None

    class _CmpFinder(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            return

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:

            self.visit_FunctionDef(node)  # type: ignore[arg-type]
        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            return

        def visit_Compare(self, node: ast.Compare) -> None:
            nonlocal found
            if found is not None:
                return
            if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                left, right = node.left, node.comparators[0]
                if (
                    isinstance(right, ast.Name)
                    and right.id == idx_name
                    and _arr_matches(left, arr_key)
                ):
                    found = node
                    return
                if (
                    isinstance(left, ast.Name)
                    and left.id == idx_name
                    and _arr_matches(right, arr_key)
                ):
                    found = node
                    return
            self.generic_visit(node)

    finder = _CmpFinder()
    for n in nodes:
        finder.visit(n)
        if found is not None:
            return found
    return None


def _range_target_arr(
    target: ast.AST, iter_node: ast.AST, counts: dict[str, ast.AST]
) -> tuple[str, ast.AST] | None:
    if (
        isinstance(target, ast.Name)
        and isinstance(iter_node, ast.Call)
        and isinstance(iter_node.func, ast.Name)
        and iter_node.func.id == "range"
    ):
        r_arg: ast.AST | None = None
        if len(iter_node.args) == 1:
            r_arg = iter_node.args[0]
        elif (
            len(iter_node.args) == 2
            and isinstance(iter_node.args[0], ast.Constant)
            and isinstance(iter_node.args[0].value, int)
            and not isinstance(iter_node.args[0].value, bool)
            and iter_node.args[0].value == 0
        ):
            r_arg = iter_node.args[1]
        if r_arg is not None:
            arr_node = _extract_unique_arg(r_arg)
            if arr_node is None and isinstance(r_arg, ast.Name) and r_arg.id in counts:
                arr_node = counts[r_arg.id]
            if arr_node is not None:
                return (target.id, arr_node)
    return None


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def _scan_function(func_node: ast.FunctionDef | ast.AsyncFunctionDef, sym: str) -> None:
        fn_nodes = _walk_without_nested_defs(func_node)
        count_map: dict[str, ast.AST] = {}
        dict_count_map: dict[str, tuple[str, ast.AST]] = {}

        for sub in fn_nodes:
            if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                arr = _extract_unique_arg(sub.value)
                if arr is not None:
                    t = sub.targets[0]
                    if isinstance(t, ast.Name):
                        count_map[t.id] = arr
                    elif (
                        isinstance(t, ast.Subscript)
                        and isinstance(t.value, ast.Name)
                        and isinstance(t.slice, ast.Name)
                    ):
                        dict_count_map[t.value.id] = (t.slice.id, arr)
            elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                arr = _extract_unique_arg(sub.value)
                if arr is not None and isinstance(sub.target, ast.Name):
                    count_map[sub.target.id] = arr

        def _check_loop(idx_name: str, arr_node: ast.AST, search_nodes: list[ast.AST]) -> None:
            arr_key = _expr_key(arr_node)
            if _is_remapped_in_nodes(fn_nodes, arr_key):
                return
            cmp_node = _find_direct_value_cmp(search_nodes, idx_name, arr_key)
            if cmp_node is not None:
                key = (cmp_node.lineno, cmp_node.col_offset)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        {
                            "line": cmp_node.lineno,
                            "col": cmp_node.col_offset,
                            "symbol": sym,
                            "confidence": "high",
                            "message": (
                                f"`{ast.unparse(cmp_node)}` compares values of "
                                f"`{arr_key}` directly against loop index "
                                f"`{idx_name}` over `range(len(unique(...)))`, assuming "
                                f"0-indexed contiguous labels `0..n-1` and silently "
                                f"dropping non-contiguous labels (e.g. `{{-1, 1}}`, "
                                f"`{{10, 20}}`); iterate over `unique(...)` values instead."
                            ),
                        }
                    )

        class _LoopVisitor(ast.NodeVisitor):
            def __init__(self, counts: dict[str, ast.AST]) -> None:
                self.counts = dict(counts)

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                return

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:

                self.visit_FunctionDef(node)  # type: ignore[arg-type]
            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                return

            def _check_comp(
                self, node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp
            ) -> None:
                body_nodes: list[ast.AST] = (
                    [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
                )
                for gen in node.generators:
                    res = _range_target_arr(gen.target, gen.iter, self.counts)
                    if res is not None:
                        _check_loop(res[0], res[1], body_nodes + list(gen.ifs))
                self.generic_visit(node)

            visit_ListComp = _check_comp
            visit_SetComp = _check_comp
            visit_GeneratorExp = _check_comp
            visit_DictComp = _check_comp

            def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
                added: dict[str, ast.AST] = {}
                if (
                    isinstance(node.iter, ast.Call)
                    and isinstance(node.iter.func, ast.Attribute)
                    and node.iter.func.attr == "items"
                    and isinstance(node.iter.func.value, ast.Name)
                ):
                    dname = node.iter.func.value.id
                    if (
                        dname in dict_count_map
                        and isinstance(node.target, (ast.Tuple, ast.List))
                        and len(node.target.elts) == 2
                    ):
                        k_elt, v_elt = node.target.elts
                        if isinstance(k_elt, ast.Name) and isinstance(v_elt, ast.Name):
                            orig_k, orig_arr = dict_count_map[dname]
                            if orig_k == k_elt.id:
                                added[v_elt.id] = orig_arr

                prev_counts = self.counts
                if added:
                    self.counts = {**prev_counts, **added}

                res = _range_target_arr(node.target, node.iter, self.counts)
                if res is not None:
                    _check_loop(res[0], res[1], list(node.body))

                self.generic_visit(node)
                self.counts = prev_counts

            visit_AsyncFor = visit_For

        lv = _LoopVisitor(count_map)
        for stmt in func_node.body:
            lv.visit(stmt)

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.scope.append(node.name)
            _scan_function(node, ".".join(self.scope))
            self.generic_visit(node)
            self.scope.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:

            self.visit_FunctionDef(node)  # type: ignore[arg-type]
    _Visitor().visit(tree)
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np

def cond_probs(X, y):
    n_y = len(np.unique(y))
    probs = np.zeros(n_y)
    for c in range(n_y):
        probs[c] = np.mean(y == c)
    return probs
""",
    """
import numpy as np

def class_counts(y, idx):
    out = []
    for k in range(len(np.unique(y))):
        out.append(np.sum(y[idx] == k))
    return out
""",
    """
import numpy as np

def per_col_masks(X, cat_vars):
    for col in list(cat_vars.keys()):
        cat_vars[col] = len(np.unique(X[:, col]))
    masks = {}
    for col, n_cat in cat_vars.items():
        masks[col] = [np.where(X[:, col] == i)[0] for i in range(n_cat)]
    return masks
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np

def cond_probs_fixed(X, y):
    classes = np.unique(y)
    probs = np.zeros(len(classes))
    for i, cls in enumerate(classes):
        probs[i] = np.mean(y == cls)
    return probs
""",
    """
import numpy as np

def cond_probs_indexed_classes(y):
    classes = np.unique(y)
    n_y = len(classes)
    return [np.mean(y == classes[i]) for i in range(n_y)]
""",
    """
import numpy as np

def cond_probs_return_inverse(y):
    classes, y_inv = np.unique(y, return_inverse=True)
    n_y = len(np.unique(y_inv))
    return [np.mean(y_inv == i) for i in range(n_y)]
""",
    """
import numpy as np

def count_alloc_only(y):
    n_y = len(np.unique(y))
    buf = np.zeros(n_y)
    for i in range(n_y):
        buf[i] = i * 2.0
    return buf
""",
    """
import numpy as np

def cond_probs_reassigned_loop_var(y):
    classes = np.unique(y)
    probs = []
    for i in range(len(np.unique(y))):
        i = classes[i]
        probs.append(np.mean(y == i))
    return probs
""",
]
