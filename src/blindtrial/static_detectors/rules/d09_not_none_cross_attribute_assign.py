import ast
from collections.abc import Sequence
from typing import Any

DETECTOR_ID = "d09_not_none_cross_attribute_assign"
TITLE = "Non-None guard assigns a different variable to self.<guarded_name>"
FAILURE_CLASS = "identity_violation"

_TRY_TYPES = tuple(t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None)
_MATCH_TYPE = getattr(ast, "Match", None)


def _extract_not_none_vars(test: ast.AST) -> list[str]:
    out: list[str] = []
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op = test.ops[0]
        if isinstance(op, (ast.IsNot, ast.NotEq)):
            left, right = test.left, test.comparators[0]
            if (
                isinstance(left, ast.Name)
                and isinstance(right, ast.Constant)
                and right.value is None
            ):
                out.append(left.id)
            elif (
                isinstance(right, ast.Name)
                and isinstance(left, ast.Constant)
                and left.value is None
            ):
                out.append(right.id)
    elif isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        for val in test.values:
            if isinstance(val, ast.Compare) and len(val.ops) == 1 and len(val.comparators) == 1:
                op = val.ops[0]
                if isinstance(op, (ast.IsNot, ast.NotEq)):
                    left, right = val.left, val.comparators[0]
                    cand = None
                    if (
                        isinstance(left, ast.Name)
                        and isinstance(right, ast.Constant)
                        and right.value is None
                    ):
                        cand = left.id
                    elif (
                        isinstance(right, ast.Name)
                        and isinstance(left, ast.Constant)
                        and left.value is None
                    ):
                        cand = right.id
                    if cand is not None:
                        other_loads = {
                            n.id
                            for ov in test.values
                            if ov is not val
                            for n in ast.walk(ov)
                            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                        }
                        if cand not in other_loads:
                            out.append(cand)
    return out


def _shared_token(a: str, b: str) -> bool:
    ta = {t for t in a.lower().split("_") if len(t) >= 2}
    tb = {t for t in b.lower().split("_") if len(t) >= 2}
    return bool(ta & tb)


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    if "None" not in source or "self." not in source:
        return []

    findings: list[dict[str, Any]] = []

    def check_function(fn: ast.FunctionDef | ast.AsyncFunctionDef, cls_name: str | None) -> None:
        all_args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
        if not all_args or all_args[0].arg != "self":
            return
        param_names = {a.arg for a in all_args[1:]}
        if fn.args.vararg:
            param_names.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            param_names.add(fn.args.kwarg.arg)

        symbol = f"{cls_name}.{fn.name}" if cls_name else fn.name
        prior_locals: set[str] = set()
        local_deps: dict[str, set[str]] = {}

        def _record_assign(targets: Sequence[ast.AST], value: ast.AST | None) -> None:
            rhs_loads: set[str] = set()
            if value is not None:
                for n in ast.walk(value):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        rhs_loads.add(n.id)
                        rhs_loads |= local_deps.get(n.id, set())
            for tgt in targets:
                for n in ast.walk(tgt):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        prior_locals.add(n.id)
                        local_deps[n.id] = set(rhs_loads)

        def walk_block(stmts: list[ast.stmt]) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(st, ast.If):
                    guarded_vars = _extract_not_none_vars(st.test)
                    known_vars = param_names | prior_locals
                    body_loads = {
                        n.id
                        for bst in st.body
                        for n in ast.walk(bst)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                    }
                    body_stores = {
                        n.id
                        for bst in st.body
                        for n in ast.walk(bst)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                    }
                    for var in guarded_vars:
                        if var not in known_vars or var in body_loads:
                            continue
                        for bst in st.body:
                            assign_pairs: list[tuple[ast.AST, ast.AST, int, int]] = []
                            if isinstance(bst, ast.Assign):
                                for tgt in bst.targets:
                                    assign_pairs.append(
                                        (tgt, bst.value, bst.lineno, bst.col_offset)
                                    )
                            elif isinstance(bst, ast.AnnAssign) and bst.value is not None:
                                assign_pairs.append(
                                    (bst.target, bst.value, bst.lineno, bst.col_offset)
                                )
                            tgt_n: ast.AST
                            val_n: ast.AST
                            for tgt_n, val_n, lineno, col in assign_pairs:
                                tgt, val = tgt_n, val_n  # type: ignore[assignment]
                                if (
                                    isinstance(tgt, ast.Attribute)
                                    and isinstance(tgt.value, ast.Name)
                                    and tgt.value.id == "self"
                                    and tgt.attr in (var, f"_{var}")
                                    and isinstance(val, ast.Name)
                                    and val.id != var
                                    and val.id != "self"
                                    and val.id in known_vars
                                    and val.id not in body_stores
                                    and var not in local_deps.get(val.id, set())
                                ):
                                    both_params = var in param_names and val.id in param_names
                                    conf = (
                                        "high"
                                        if (both_params or _shared_token(var, val.id))
                                        else "medium"
                                    )
                                    findings.append(
                                        {
                                            "line": lineno,
                                            "col": col,
                                            "symbol": symbol,
                                            "confidence": conf,
                                            "message": (
                                                f"Guarded branch checks '{var} is not None' and never reads "
                                                f"'{var}', yet assigns 'self.{tgt.attr} = {val.id}' "
                                                f"(likely copy-paste cross-wiring of '{val.id}' for '{var}')."
                                            ),
                                        }
                                    )
                    walk_block(st.body)
                    walk_block(st.orelse)
                elif isinstance(st, ast.Assign):
                    _record_assign(st.targets, st.value)
                elif isinstance(st, ast.AnnAssign):
                    _record_assign([st.target], st.value)
                elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                    walk_block(st.body)
                    walk_block(st.orelse)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    walk_block(st.body)
                elif isinstance(st, _TRY_TYPES):
                    walk_block(st.body)
                    for h in st.handlers:
                        walk_block(h.body)
                    walk_block(st.orelse)
                    walk_block(st.finalbody)
                elif _MATCH_TYPE is not None and isinstance(st, _MATCH_TYPE):
                    for case in st.cases:
                        walk_block(case.body)

        walk_block(fn.body)

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    check_function(item, node.name)

    return findings


SELF_TEST_POSITIVES = [
    """
class MatrixModel:
    def __init__(self, scores, lengths_rows=None, lengths_cols=None):
        if lengths_rows is not None:
            self.lengths_rows = lengths_rows
        else:
            self.lengths_rows = scores.shape[-2]
        if lengths_cols is not None:
            self.lengths_cols = lengths_rows
        else:
            self.lengths_cols = scores.shape[-1]
""",
    """
class IntervalBox:
    def __init__(self, x_min=None, x_max=None):
        if x_min is not None:
            self._x_min = x_min
        if x_max is not None:
            self._x_max = x_min
""",
]

SELF_TEST_NEGATIVES = [
    """
class MatrixModelFixed:
    def __init__(self, scores, lengths_rows=None, lengths_cols=None):
        if lengths_rows is not None:
            self.lengths_rows = lengths_rows
        if lengths_cols is not None:
            self.lengths_cols = lengths_cols
""",
    """
class FallbackOnNone:
    def __init__(self, lengths_rows=None, lengths_cols=None):
        self.lengths_rows = lengths_rows
        if lengths_cols is None:
            self.lengths_cols = lengths_rows
        else:
            self.lengths_cols = lengths_cols
""",
    """
class TransformedInBranch:
    def __init__(self, x_min=None, x_max=None):
        if x_max is not None:
            clamped = max(x_max, 0.0)
            self.x_max = clamped
""",
    """
class ConstantFlagAssign:
    def __init__(self, override=None, fallback=None):
        if override is not None:
            self.override = True
""",
    """
class DerivedBeforeGuard:
    def __init__(self, weights=None):
        parsed_weights = self._parse(weights) if weights is not None else None
        if weights is not None:
            self.weights = parsed_weights
""",
]
