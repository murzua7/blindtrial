"""Detector: Default 'xy' meshgrid fed into 'ij'-indexed grid interpolators."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from typing import Any

DETECTOR_ID: str = "d19_meshgrid_xy_interpn_mismatch"
TITLE: str = "Default 'xy' meshgrid paired with 'ij'-indexed grid interpolator without transpose"
FAILURE_CLASS: str = "symmetry_violation"

_INTERP_FUNCS = frozenset({"interpn", "RegularGridInterpolator", "RectBivariateSpline"})
_TRANSPOSE_FUNCS = frozenset({"transpose", "swapaxes", "moveaxis", "permute"})
_PASSTHROUGH_WRAPPERS = frozenset(
    {
        "copy",
        "astype",
        "ascontiguousarray",
        "asarray",
        "array",
        "contiguous",
        "numpy",
        "detach",
        "cpu",
    }
)


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _is_torch_meshgrid(
    call: ast.Call, torch_aliases: set[str], torch_meshgrid_names: set[str]
) -> bool:
    if (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in torch_aliases
    ):
        return True
    if isinstance(call.func, ast.Name) and call.func.id in torch_meshgrid_names:
        return True
    return False


def _is_fortran_reshape(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or _call_name(node) != "reshape":
        return False
    for kw in node.keywords:
        if (
            kw.arg == "order"
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
            and kw.value.value.upper() == "F"
        ):
            return True
    if (
        len(node.args) >= 3
        and isinstance(node.args[2], ast.Constant)
        and isinstance(node.args[2].value, str)
        and node.args[2].value.upper() == "F"
    ):
        return True
    return False


def _is_transposed(node: ast.AST, transposed_vars: set[str]) -> bool:
    if isinstance(node, ast.Attribute) and node.attr in ("T", "mT"):
        return True
    if isinstance(node, ast.Name) and node.id in transposed_vars:
        return True
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname in _TRANSPOSE_FUNCS or _is_fortran_reshape(node):
            return True
        if cname in _PASSTHROUGH_WRAPPERS:
            if isinstance(node.func, ast.Attribute) and not node.args:
                return _is_transposed(node.func.value, transposed_vars)
            if isinstance(node.func, ast.Attribute) and cname in ("astype", "copy"):
                return _is_transposed(node.func.value, transposed_vars)
            if node.args:
                return _is_transposed(node.args[0], transposed_vars)
    return False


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


def _names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    """Detect 'xy'-indexed meshgrid paired with 'ij'-indexed SciPy/JAX grid interpolators."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    torch_aliases: set[str] = {"torch"}
    torch_meshgrid_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch":
                    torch_aliases.add(alias.asname or "torch")
        elif isinstance(node, ast.ImportFrom) and node.module == "torch":
            for alias in node.names:
                if alias.name == "meshgrid":
                    torch_meshgrid_names.add(alias.asname or "meshgrid")

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def analyze_units(units: Sequence[tuple[ast.AST, str]],
        is_class: bool,
    ) -> None:
        xy_meshgrids: list[tuple[tuple[str, str], set[str], ast.Call, ast.AST]] = []
        transposed_vars_by_unit: dict[ast.AST, set[str]] = {}
        tuple_aliases_by_unit: dict[ast.AST, dict[str, tuple[str, str]]] = {}

        for unit_node, _ in units:
            nodes = _walk_without_nested_defs(unit_node)
            t_vars: set[str] = set()
            t_aliases: dict[str, tuple[str, str]] = {}
            for _ in range(2):
                for n in nodes:
                    if isinstance(n, ast.Assign):
                        if _is_transposed(n.value, t_vars):
                            for tgt in n.targets:
                                if isinstance(tgt, ast.Name):
                                    t_vars.add(tgt.id)
                        if isinstance(n.value, (ast.Tuple, ast.List)):
                            if len(n.value.elts) >= 2:
                                pair = (_expr_key(n.value.elts[0]), _expr_key(n.value.elts[1]))
                                for tgt in n.targets:
                                    if isinstance(tgt, ast.Name):
                                        t_aliases[tgt.id] = pair
                            for tgt in n.targets:
                                if isinstance(tgt, (ast.Tuple, ast.List)) and len(tgt.elts) == len(
                                    n.value.elts
                                ):
                                    for t_el, v_el in zip(tgt.elts, n.value.elts, strict=False):
                                        if isinstance(t_el, ast.Name) and _is_transposed(
                                            v_el, t_vars
                                        ):
                                            t_vars.add(t_el.id)
                    elif isinstance(n, ast.AnnAssign) and n.value is not None:
                        if isinstance(n.target, ast.Name) and _is_transposed(n.value, t_vars):
                            t_vars.add(n.target.id)
            for n in nodes:
                if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
                    call = n.value
                    if _call_name(call) == "meshgrid" and len(call.args) >= 2:
                        idx_kw = next(
                            (kw.value for kw in call.keywords if kw.arg == "indexing"),
                            None,
                        )
                        if _is_torch_meshgrid(call, torch_aliases, torch_meshgrid_names):
                            is_xy = isinstance(idx_kw, ast.Constant) and idx_kw.value == "xy"
                        else:
                            is_xy = not (isinstance(idx_kw, ast.Constant) and idx_kw.value == "ij")
                        if is_xy:
                            axes = (_expr_key(call.args[0]), _expr_key(call.args[1]))
                            assigned: set[str] = set()
                            for tgt in n.targets:
                                assigned.update(_names_in(tgt))
                            xy_meshgrids.append((axes, assigned, call, unit_node))
            transposed_vars_by_unit[unit_node] = t_vars
            tuple_aliases_by_unit[unit_node] = t_aliases

        if not xy_meshgrids:
            return

        for unit_node, sym_name in units:
            nodes = _walk_without_nested_defs(unit_node)
            t_vars = transposed_vars_by_unit[unit_node]
            t_aliases = tuple_aliases_by_unit[unit_node]

            for n in nodes:
                if not isinstance(n, ast.Call):
                    continue
                fn = _call_name(n)
                if fn not in _INTERP_FUNCS:
                    continue

                grid_pair: tuple[str, str] | None = None
                val_node: ast.AST | None = None

                if fn in {"interpn", "RegularGridInterpolator"}:
                    p_arg = (
                        n.args[0]
                        if len(n.args) >= 1
                        else next((kw.value for kw in n.keywords if kw.arg == "points"), None)
                    )
                    val_node = (
                        n.args[1]
                        if len(n.args) >= 2
                        else next((kw.value for kw in n.keywords if kw.arg == "values"), None)
                    )
                    if isinstance(p_arg, (ast.Tuple, ast.List)) and len(p_arg.elts) >= 2:
                        grid_pair = (_expr_key(p_arg.elts[0]), _expr_key(p_arg.elts[1]))
                    elif isinstance(p_arg, ast.Name) and p_arg.id in t_aliases:
                        grid_pair = t_aliases[p_arg.id]
                elif fn == "RectBivariateSpline":
                    x_arg = (
                        n.args[0]
                        if len(n.args) >= 1
                        else next((kw.value for kw in n.keywords if kw.arg == "x"), None)
                    )
                    y_arg = (
                        n.args[1]
                        if len(n.args) >= 2
                        else next((kw.value for kw in n.keywords if kw.arg == "y"), None)
                    )
                    val_node = (
                        n.args[2]
                        if len(n.args) >= 3
                        else next((kw.value for kw in n.keywords if kw.arg == "z"), None)
                    )
                    if x_arg is not None and y_arg is not None:
                        grid_pair = (_expr_key(x_arg), _expr_key(y_arg))

                if grid_pair is None or val_node is None:
                    continue
                if _is_transposed(val_node, t_vars):
                    continue
                # Also skip if lambda inside map(..., transposed_iterable) passes transposed values
                for parent_call in nodes:
                    if isinstance(parent_call, ast.Call) and _call_name(parent_call) == "map":
                        if len(parent_call.args) >= 2 and any(
                            ch is n for ch in ast.walk(parent_call.args[0])
                        ):
                            if _is_transposed(parent_call.args[1], t_vars):
                                val_node = None
                                break
                if val_node is None:
                    continue

                for axes, mg_vars, mg_call, mg_unit in xy_meshgrids:
                    if axes != grid_pair:
                        continue
                    if mg_unit is unit_node:
                        tainted = set(mg_vars) - t_vars
                        if not tainted:
                            continue
                        for _ in range(4):
                            for st in nodes:
                                if isinstance(st, ast.Assign):
                                    if _names_in(st.value) & tainted:
                                        for tgt in st.targets:
                                            if isinstance(tgt, ast.Name) and tgt.id not in t_vars:
                                                tainted.add(tgt.id)
                        val_names = _names_in(val_node)
                        if not (val_names & tainted):
                            continue
                    else:
                        if not is_class:
                            continue
                        mg_t_vars = transposed_vars_by_unit.get(mg_unit, set())
                        tainted = set(mg_vars) - mg_t_vars
                        if not tainted:
                            continue
                        mg_nodes = _walk_without_nested_defs(mg_unit)
                        feeds_self = False
                        for _ in range(3):
                            for st in mg_nodes:
                                if isinstance(st, ast.Assign):
                                    if _names_in(st.value) & tainted:
                                        for tgt in st.targets:
                                            if (
                                                isinstance(tgt, ast.Attribute)
                                                and isinstance(tgt.value, ast.Name)
                                                and tgt.value.id == "self"
                                            ):
                                                feeds_self = True
                                            elif (
                                                isinstance(tgt, ast.Name)
                                                and tgt.id not in mg_t_vars
                                            ):
                                                tainted.add(tgt.id)
                        if not feeds_self:
                            continue

                    key = (n.lineno, n.col_offset)
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            {
                                "line": n.lineno,
                                "col": n.col_offset,
                                "symbol": sym_name,
                                "confidence": "high",
                                "message": (
                                    f"meshgrid({axes[0]}, {axes[1]}) at line {mg_call.lineno} "
                                    f"uses 'xy' indexing (shape (Ny, Nx)), but {fn} expects 'ij' "
                                    f"ordering for ({axes[0]}, {axes[1]}) and values are not "
                                    f"transposed."
                                ),
                            }
                        )
                    break

    def walk_tree(scope: ast.AST, prefix: list[str]) -> None:
        for child in ast.iter_child_nodes(scope):
            if isinstance(child, ast.ClassDef):
                methods = [
                    (m, ".".join(prefix + [child.name, m.name]))
                    for m in child.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                analyze_units(methods, is_class=True)
                walk_tree(child, prefix + [child.name])
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                analyze_units([(child, ".".join(prefix + [child.name]))], is_class=False)
                walk_tree(child, prefix + [child.name])

    walk_tree(tree, [])
    findings.sort(key=lambda d: (d["line"], d["col"]))
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
import numpy as np
from scipy import interpolate

def eval_field(x, y, xi):
    xv, yv = np.meshgrid(x, y)
    z = np.sin(xv) + 2.0 * yv
    return interpolate.interpn((x, y), z, xi)
""",
    """
import numpy as np
from scipy import interpolate

class Field2D:
    def __init__(self, n=32):
        self.n = n
        self.x = np.linspace(0, 1, n)
        self.y = np.linspace(0, 1, n)
        xv, yv = np.meshgrid(self.x, self.y)
        self.grid_pts = np.vstack((xv.ravel(), yv.ravel())).T

    def evaluate(self, flat_vals, query):
        grid = np.reshape(flat_vals, (self.n, self.n))
        return interpolate.interpn((self.x, self.y), grid, query)
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
import numpy as np
from scipy import interpolate

def eval_field_ij(x, y, xi):
    xv, yv = np.meshgrid(x, y, indexing="ij")
    z = np.sin(xv) + 2.0 * yv
    return interpolate.interpn((x, y), z, xi)
""",
    """
import numpy as np
from scipy import interpolate

def eval_field_transposed(x, y, xi):
    xv, yv = np.meshgrid(x, y)
    z = np.sin(xv) + 2.0 * yv
    return interpolate.interpn((x, y), z.T, xi)
""",
    """
import numpy as np
from scipy import interpolate

def eval_field_query_only(x, y, z):
    # Meshgrid only constructs query points xi; z already has (Nx, Ny) layout
    xq, yq = np.meshgrid(x, y)
    xi = np.stack([xq.ravel(), yq.ravel()], axis=-1)
    return interpolate.interpn((x, y), z, xi)
""",
    """
import torch
from scipy import interpolate

def eval_torch_default_ij(x, y, xi):
    # torch.meshgrid defaults to 'ij', not 'xy'
    xv, yv = torch.meshgrid(x, y)
    z = (xv + yv).numpy()
    return interpolate.interpn((x, y), z, xi)
""",
    """
import numpy as np
from scipy import interpolate

def eval_field_transposed_grid_vars(x, y, xi):
    xv, yv = np.meshgrid(x, y)
    xv, yv = xv.T, yv.T
    z = np.sin(xv) + 2.0 * yv
    return interpolate.interpn((x, y), z, xi)
""",
    """
import numpy as np
from scipy import interpolate

class Field2DFortranOrder:
    def __init__(self, n=32):
        self.n = n
        self.x = np.linspace(0, 1, n)
        self.y = np.linspace(0, 1, n)
        xv, yv = np.meshgrid(self.x, self.y)
        self.grid_pts = np.vstack((xv.ravel(), yv.ravel())).T

    def evaluate(self, flat_vals, query):
        grid = np.reshape(flat_vals, (self.n, self.n), order="F")
        return interpolate.interpn((self.x, self.y), grid, query)
""",
]
