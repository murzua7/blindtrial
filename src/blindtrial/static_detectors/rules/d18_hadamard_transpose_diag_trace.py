"""Detect elementwise Hadamard product with transpose inside diag() or trace()."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d18_hadamard_transpose_diag_trace"
TITLE = "Elementwise product with transpose inside diag() or trace() (MATLAB * vs @ confusion)"
FAILURE_CLASS = "symmetry_violation"

_MATRIX_CTORS = frozenset(
    {
        "matrix",
        "asmatrix",
        "csr_matrix",
        "csc_matrix",
        "coo_matrix",
        "lil_matrix",
        "dok_matrix",
        "bsr_matrix",
        "dia_matrix",
        "spmatrix",
        "bmat",
        "todense",
        "Matrix",
        "SparseMatrix",
        "DenseMatrix",
        "ImmutableMatrix",
        "ImmutableDenseMatrix",
        "ImmutableSparseMatrix",
        "MutableMatrix",
        "MutableDenseMatrix",
        "MutableSparseMatrix",
        "MatrixSymbol",
        "ZeroMatrix",
        "Identity",
        "BlockMatrix",
    }
)
_MATRIX_PROPAGATE_METHODS = frozenset(
    {"tocsr", "tocsc", "tocoo", "tolil", "todok", "tobsr", "todia", "copy", "astype", "transpose"}
)


def _call_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Attribute):
        return fn.attr
    if isinstance(fn, ast.Name):
        return fn.id
    return ""


def _var_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return None


def _is_zero_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_zero_literal(node.operand)
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value == 0
    )


def _is_nonzero_offset(call: ast.Call, is_method: bool) -> bool:
    for kw in call.keywords:
        if kw.arg in ("k", "offset") and not _is_zero_literal(kw.value):
            return True
    if is_method:
        if len(call.args) >= 1 and not _is_zero_literal(call.args[0]):
            return True
    else:
        if len(call.args) >= 2 and not _is_zero_literal(call.args[1]):
            return True
    return False


def _is_transpose(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("conj", "conjugate")
        and not node.args
    ):
        return _is_transpose(node.func.value)
    if isinstance(node, ast.Attribute) and node.attr in ("T", "mT", "H", "mH"):
        return True
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname == "transpose":
            return len(node.args) in (0, 1, 2, 3)
        if cname == "t" and isinstance(node.func, ast.Attribute) and len(node.args) == 0:
            return True
        if cname == "swapaxes" and len(node.args) in (2, 3):
            return True
    return False


def _has_newaxis(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr == "newaxis":
            return True
        if isinstance(sub, ast.Subscript):
            for el in ast.walk(sub.slice):
                if isinstance(el, ast.Constant) and el.value is None:
                    return True
    return False


def _is_scalar_const(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex)):
        return not isinstance(node.value, bool)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_scalar_const(node.operand)
    return False


def _factor_var_keys(node: ast.AST) -> set[str]:
    keys: set[str] = set()
    for sub in ast.walk(node):
        vk = _var_key(sub)
        if vk is not None:
            keys.add(vk)
    return keys


def _flatten_mult(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _flatten_mult(node.left) + _flatten_mult(node.right)
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname in ("multiply", "mul"):
            if len(node.args) == 2:
                return _flatten_mult(node.args[0]) + _flatten_mult(node.args[1])
            if isinstance(node.func, ast.Attribute) and len(node.args) == 1:
                return _flatten_mult(node.func.value) + _flatten_mult(node.args[0])
    return [node]


def _annotation_is_matrix(ann: ast.AST | None) -> bool:
    if ann is None:
        return False
    text = ast.unparse(ann).lower()
    return any(tok in text for tok in ("matrix", "spmatrix"))


def _is_matrix_rhs(node: ast.AST, mvars: set[str]) -> bool:
    vk = _var_key(node)
    if vk is not None and vk in mvars:
        return True
    if isinstance(node, ast.Attribute) and node.attr in ("T", "mT", "H", "mH"):
        return _is_matrix_rhs(node.value, mvars)
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname in _MATRIX_CTORS:
            return True
        if cname in _MATRIX_PROPAGATE_METHODS and isinstance(node.func, ast.Attribute):
            return _is_matrix_rhs(node.func.value, mvars)
    return False


def _collect_matrix_vars_in_nodes(nodes: list[ast.AST], seed: set[str]) -> set[str]:
    mvars = set(seed)
    for _ in range(2):
        for sub in nodes:
            if isinstance(sub, ast.Assign):
                if _is_matrix_rhs(sub.value, mvars):
                    for t in sub.targets:
                        vk = _var_key(t)
                        if vk is not None:
                            mvars.add(vk)
            elif isinstance(sub, ast.AnnAssign):
                vk = _var_key(sub.target)
                if vk is not None:
                    if _annotation_is_matrix(sub.annotation):
                        mvars.add(vk)
                    elif sub.value is not None and _is_matrix_rhs(sub.value, mvars):
                        mvars.add(vk)
    return mvars


def _walk_scope_nodes(root: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack = list(ast.iter_child_nodes(root))
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(n)
        stack.extend(ast.iter_child_nodes(n))
    return out


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    sympy_aliases: set[str] = set()
    sympy_trace_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "sympy" or alias.name.startswith("sympy."):
                    sympy_aliases.add(alias.asname or alias.name.split(".")[0])
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and (node.module == "sympy" or node.module.startswith("sympy."))
        ):
            for alias in node.names:
                if alias.name == "trace":
                    sympy_trace_names.add(alias.asname or "trace")

    module_mvars = _collect_matrix_vars_in_nodes(_walk_scope_nodes(tree), set())
    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []
            self.matrix_vars: set[str] = set(module_mvars)

        def _collect_func_matrix_vars(
            self, func_node: ast.FunctionDef | ast.AsyncFunctionDef
        ) -> set[str]:
            mvars = set(self.matrix_vars)
            all_args = (
                list(func_node.args.posonlyargs)
                + list(func_node.args.args)
                + list(func_node.args.kwonlyargs)
            )
            for arg in all_args:
                if _annotation_is_matrix(arg.annotation):
                    mvars.add(arg.arg)
            return _collect_matrix_vars_in_nodes(_walk_scope_nodes(func_node), mvars)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            prev = self.matrix_vars
            self.matrix_vars = _collect_matrix_vars_in_nodes(_walk_scope_nodes(node), prev)
            self.generic_visit(node)
            self.matrix_vars = prev
            self.scope.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.scope.append(node.name)
            prev = self.matrix_vars
            self.matrix_vars = self._collect_func_matrix_vars(node)
            self.generic_visit(node)
            self.matrix_vars = prev
            self.scope.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:

            self.visit_FunctionDef(node)  # type: ignore[arg-type]
        def visit_Call(self, node: ast.Call) -> None:
            expr: ast.AST | None = None
            is_method = False
            fn = node.func

            if isinstance(fn, ast.Attribute) and fn.attr in ("diag", "diagonal", "trace"):
                if (
                    fn.attr == "trace"
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id in sympy_aliases
                ):
                    self.generic_visit(node)
                    return
                if not node.args:
                    if fn.attr in ("diagonal", "trace"):
                        expr = fn.value
                        is_method = True
                elif len(_flatten_mult(fn.value)) >= 2 and fn.attr in ("diagonal", "trace"):
                    expr = fn.value
                    is_method = True
                else:
                    expr = node.args[0]
                    is_method = False
            elif isinstance(fn, ast.Name) and fn.id in ("diag", "diagonal", "trace"):
                if fn.id in sympy_trace_names:
                    self.generic_visit(node)
                    return
                if node.args:
                    expr = node.args[0]
                    is_method = False

            if expr is not None and not _is_nonzero_offset(node, is_method):
                factors = _flatten_mult(expr)
                if len(factors) >= 2:
                    transposed = [f for f in factors if _is_transpose(f)]
                    untransposed_nonconst = [
                        f for f in factors if not _is_transpose(f) and not _is_scalar_const(f)
                    ]
                    if (
                        len(transposed) >= 1
                        and len(untransposed_nonconst) >= 1
                        and not any(_has_newaxis(f) for f in factors)
                    ):
                        all_keys: set[str] = set()
                        for f in factors:
                            all_keys.update(_factor_var_keys(f))
                        if not (all_keys & self.matrix_vars):
                            key = (node.lineno, node.col_offset)
                            if key not in seen:
                                seen.add(key)
                                sym = ".".join(self.scope) if self.scope else "<module>"
                                findings.append(
                                    {
                                        "line": node.lineno,
                                        "col": node.col_offset,
                                        "symbol": sym,
                                        "confidence": "high",
                                        "message": (
                                            f"`{ast.unparse(node)}` takes the main diagonal/trace "
                                            f"of an elementwise product `*` with a transpose `.T`. "
                                            f"On 2D ndarrays, diag(A * B.T) == diag(A) * diag(B) "
                                            f"ignores all off-diagonal entries and breaks "
                                            f"permutation invariance; use `@` (or `np.sum(A * B)`) "
                                            f"for matrix multiplication."
                                        ),
                                    }
                                )
            self.generic_visit(node)

    _Visitor().visit(tree)
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np

def fit_ar(E):
    e1 = E[:, 1:-1]
    e2 = E[:, :-2]
    a1 = np.sum(np.diag(e1 * e1.T))
    a3 = np.sum(np.diag(e1 * e2.T))
    return a1, a3
""",
    """
import numpy as np

def frobenius_inner(A, B):
    return np.trace(A.T * B)
""",
    """
import numpy as np

def diag_prod(X, Y):
    return (X * Y.transpose()).diagonal()
""",
    """
import numpy as np

def method_trace_and_np_transpose(A, B):
    return (A * np.transpose(B)).trace()
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np

def fit_ar_fixed(E):
    e1 = E[:, 1:-1]
    e2 = E[:, :-2]
    a1 = np.sum(np.diag(e1 @ e1.T))
    a3 = np.sum(e1 * e2)
    return a1, a3
""",
    """
import numpy as np

def legacy_np_matrix(A, B):
    M1 = np.asmatrix(A)
    M2 = np.asmatrix(B)
    return np.trace(M1 * M2.T)
""",
    """
import numpy as np

def symmetric_edge_overlap(adj):
    return np.sum(adj * adj.T)
""",
    """
import numpy as np

def elementwise_diag(A, B):
    return np.diag(A * B)
""",
    """
import numpy as np

def superdiagonal_product(A, B):
    # Non-zero offset k=1 makes transpose non-vacuous: A[i, i+1] * B[i+1, i]
    return np.diag(A * B.T, k=1)
""",
    """
from sympy import Matrix, trace

def sympy_matrix_trace(A, B):
    M1 = Matrix(A)
    M2 = Matrix(B)
    return trace(M1 * M2.T)
""",
]
