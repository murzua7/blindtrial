"""Static detector for accidental double composition of identical vmap calls."""

import ast
from typing import Any

DETECTOR_ID: str = "d07_double_identical_vmap"
TITLE: str = "Accidental Double Invocation of Identical vmap Call (vmap(f)(vmap(f)(x)))"
FAILURE_CLASS: str = "formula_or_lag"

_VMAP_NAMES: set[str] = {"vmap", "filter_vmap"}
_SKIP_TEST_TOKENS: tuple[str, ...] = ("idempoten", "double", "twice", "repeat", "compose")


def _is_vmap_call(node: ast.expr) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id in _VMAP_NAMES
    if isinstance(fn, ast.Attribute):
        return fn.attr in _VMAP_NAMES
    return False


def _same_ast(a: ast.AST, b: ast.AST) -> bool:
    return ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    """Detect vmap(f)(vmap(f)(x)) where the exact same vmap transform is invoked twice in a row."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return []

    findings: list[dict[str, Any]] = []
    stack: list[tuple[ast.AST, str]] = [(tree, "<module>")]

    while stack:
        node, scope_name = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lname = node.name.lower()
            if lname.startswith("test_") and any(tok in lname for tok in _SKIP_TEST_TOKENS):
                continue
            scope_name = node.name
        elif isinstance(node, ast.ClassDef):
            scope_name = node.name

        if (
            isinstance(node, ast.Call)
            and _is_vmap_call(node.func)
            and len(node.args) == 1
            and not node.keywords
        ):
            inner = node.args[0]
            if isinstance(inner, ast.Call) and _is_vmap_call(inner.func):
                if _same_ast(node.func, inner.func):
                    findings.append(
                        {
                            "line": node.lineno,
                            "col": node.col_offset,
                            "symbol": scope_name,
                            "confidence": "high",
                            "message": (
                                "Redundant double invocation `vmap(f)(vmap(f)(x))` applies `f` twice in "
                                "sequence to the data instead of once (or instead of nested 2D "
                                "vectorization `vmap(vmap(f))(x)`), silently corrupting non-idempotent "
                                "operations such as variance or sum-of-squares."
                            ),
                        }
                    )

        children = list(ast.iter_child_nodes(node))
        for child in reversed(children):
            stack.append((child, scope_name))

    return findings


SELF_TEST_POSITIVES: list[str] = [
    """import jax
def pool1d(x, target_size, op):
    dims = x.shape[0]
    return jax.vmap(op)(jax.vmap(op)(x.reshape(-1, dims // target_size)))
""",
    """import torch
def apply_batched(fn, tensor):
    return torch.vmap(fn, in_dims=0)(torch.vmap(fn, in_dims=0)(tensor))
""",
    """from jax import vmap
def bad_reduce(f, arr):
    return vmap(f)(vmap(f)(arr))
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """import jax
def nested_2d_vmap(op, matrix):
    return jax.vmap(jax.vmap(op))(matrix)
""",
    """import jax
def pool1d_fixed(x, target_size, op):
    dims = x.shape[0]
    return jax.vmap(op)(x.reshape(-1, dims // target_size))
""",
    """import jax
def different_ops(f, g, x):
    return jax.vmap(g)(jax.vmap(f)(x))
""",
    """import jax
def different_axes(f, x):
    return jax.vmap(f, in_axes=1)(jax.vmap(f, in_axes=0)(x))
""",
    """import jax
def different_out_axes(f, x):
    return jax.vmap(f, out_axes=1)(jax.vmap(f, out_axes=0)(x))
""",
]
