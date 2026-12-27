"""Static AST detector for masked softmax / zero-masked log-sum-exp underflow."""

from __future__ import annotations

import ast
import re
from typing import Any

DETECTOR_ID = "d13_masked_softmax_logsumexp_underflow"
TITLE = "Masked Softmax Post-Multiplication Before Argmax or Zero-Masked Max Shift Before Exp"
FAILURE_CLASS = "identity_violation"

_ARRAY_MODULE_ROOTS = frozenset({"np", "numpy", "torch", "th", "jnp", "jax", "tf"})
_MASK_VAR_RE = re.compile(
    r"(?:^|_)(?:mask|masks|masked|valid|is_valid|active|is_active|alive|is_alive|feasible|legal|allowed|available|indicator)(?:_|\d|$)"
)
_STRICT_MASK_RE = re.compile(
    r"(?:^|_)(?:mask|masks|is_valid|is_active|is_alive|valid_mask|active_mask|legal_mask|allowed_mask|feasible_mask|indicator)(?:_|\d|$)"
)
_SCALAR_PARAM_NAMES = frozenset(
    {
        "temp",
        "temperature",
        "tau",
        "beta",
        "alpha",
        "gamma",
        "scale",
        "inv_temp",
        "lr",
        "rate",
        "dt",
        "sigma",
        "std",
        "lam",
        "lambda_",
        "eps",
    }
)
_NEGINF_RE = re.compile(r"(?:\binf\b|finfo|-1e|-float\s*\()")
_TRY_NODES: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
    return None


def _is_module_chain(node: ast.AST) -> bool:
    cur = node
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return isinstance(cur, ast.Name) and cur.id in _ARRAY_MODULE_ROOTS


def _is_zero_constant(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value) == 0.0
    if isinstance(node, ast.Call) and _call_name(node) in ("zeros_like", "zeros"):
        return True
    return False


def _is_neginf_expr(node: ast.AST) -> bool:
    return bool(_NEGINF_RE.search(ast.unparse(node).lower()))


def _is_mask_factor(node: ast.AST) -> bool:
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
        return True
    if isinstance(node, ast.Name):
        return bool(_MASK_VAR_RE.search(node.id.lower()))
    if isinstance(node, ast.Attribute):
        return bool(_MASK_VAR_RE.search(node.attr.lower())) or _is_mask_factor(node.value)
    if isinstance(node, ast.Subscript):
        return _is_mask_factor(node.value)
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname in (
            "astype",
            "to",
            "float",
            "double",
            "bool",
            "logical_not",
            "bitwise_not",
            "squeeze",
            "unsqueeze",
        ):
            if isinstance(node.func, ast.Attribute) and not _is_module_chain(node.func.value):
                return _is_mask_factor(node.func.value)
            if node.args:
                return _is_mask_factor(node.args[0])
    return False


def _is_direct_mult_with_softmax(node: ast.AST, softmax_vars: set[str]) -> bool:
    if isinstance(node, ast.IfExp):
        return _is_direct_mult_with_softmax(
            node.body, softmax_vars
        ) or _is_direct_mult_with_softmax(node.orelse, softmax_vars)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left, right = node.left, node.right
        left_is_sm = (isinstance(left, ast.Name) and left.id in softmax_vars) or _call_name(
            left
        ) == "softmax"
        right_is_sm = (isinstance(right, ast.Name) and right.id in softmax_vars) or _call_name(
            right
        ) == "softmax"
        if left_is_sm and _is_mask_factor(right):
            return True
        if right_is_sm and _is_mask_factor(left):
            return True
    return False


def _collect_mult_factor_names(node: ast.AST) -> set[str]:
    """Return identifier names multiplied (not merely divided) in a Mul/Div tree."""
    factors: set[str] = set()
    has_mult = False
    stack: list[tuple[ast.AST, bool]] = [(node, False)]
    while stack:
        cur, in_mult = stack.pop()
        if isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Mult):
            has_mult = True
            stack.append((cur.left, True))
            stack.append((cur.right, True))
        elif isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
            stack.append((cur.left, in_mult))
        elif in_mult and isinstance(cur, ast.Name):
            factors.add(cur.id)
    return factors if has_mult else set()


def _is_explicit_zero_masked_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname in ("where", "select") and len(node.args) >= 3:
            if _is_zero_constant(node.args[1]) != _is_zero_constant(node.args[2]):
                return True
        if cname in ("masked_fill", "masked_fill_") and len(node.args) >= 2:
            if _is_zero_constant(node.args[1]):
                return True
    factors = _collect_mult_factor_names(node)
    if any(_STRICT_MASK_RE.search(nm.lower()) for nm in factors):
        return True
    return False


def _is_unmasked_max_of(node: ast.AST, varname: str) -> bool:
    if not isinstance(node, ast.Call) or _call_name(node) not in ("max", "amax", "nanmax"):
        return False
    if any(kw.arg == "where" for kw in node.keywords):
        return False
    if (
        isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == varname
    ):
        return True
    if node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == varname:
        return True
    return False


def _is_max_wrapper_transform(node: ast.AST, max_var: str) -> bool:
    if isinstance(node, ast.Call) and _call_name(node) in (
        "stop_gradient",
        "pmax",
        "detach",
        "select",
        "where",
        "squeeze",
        "unsqueeze",
        "expand_dims",
    ):
        return any(isinstance(n, ast.Name) and n.id == max_var for n in ast.walk(node))
    return False


def _fn_masks_var_with_neginf(fn: ast.AST, varname: str) -> bool:
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Call) and _call_name(cur) in (
            "where",
            "select",
            "masked_fill",
            "masked_fill_",
        ):
            if any(isinstance(n, ast.Name) and n.id == varname for n in ast.walk(cur)):
                if any(_is_neginf_expr(a) for a in cur.args):
                    return True
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _walk_expr_with_parent(node: ast.AST) -> Any:
    stack: list[tuple[ast.AST, ast.AST | None]] = [(node, None)]
    while stack:
        cur, par = stack.pop()
        yield cur, par
        for child in ast.iter_child_nodes(cur):
            if not isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                stack.append((child, cur))


def _extract_argmax_input(node: ast.Call) -> ast.AST | None:
    if isinstance(node.func, ast.Attribute):
        if _is_module_chain(node.func.value):
            return node.args[0] if node.args else None
        return node.func.value
    if node.args:
        return node.args[0]
    return None


def _shared_gate_factor_on_exp(parent: ast.AST | None, mult_factors: set[str]) -> str | None:
    if not isinstance(parent, ast.BinOp) or not isinstance(parent.op, ast.Mult):
        return None
    for side in (parent.left, parent.right):
        if isinstance(side, ast.Name) and side.id in mult_factors:
            nm = side.id.lower()
            if len(nm) >= 2 and nm not in _SCALAR_PARAM_NAMES:
                return side.id
    return None


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        def scan_expr(
            expr: ast.AST,
            softmax_vars: set[str],
            masked_softmax_vars: set[str],
            max_of_zero_masked: dict[str, str],
            max_of_mult_gated: dict[str, tuple[str, set[str]]],
        ) -> None:
            for node, parent in _walk_expr_with_parent(expr):
                if isinstance(node, ast.Call) and _call_name(node) == "argmax":
                    arg = _extract_argmax_input(node)
                    if arg is not None and (
                        (isinstance(arg, ast.Name) and arg.id in masked_softmax_vars)
                        or _is_direct_mult_with_softmax(arg, softmax_vars)
                    ):
                        key = (node.lineno, node.col_offset)
                        if key not in seen:
                            seen.add(key)
                            findings.append(
                                {
                                    "line": node.lineno,
                                    "col": node.col_offset,
                                    "symbol": fn.name,
                                    "confidence": "high",
                                    "message": (
                                        "Post-softmax multiplicative masking followed by argmax: large forbidden "
                                        "logits can underflow all allowed probabilities to 0.0, causing argmax "
                                        "to return index 0 (potentially forbidden); mask logits with -inf before "
                                        "softmax or argmax."
                                    ),
                                }
                            )
                elif isinstance(node, ast.Call) and _call_name(node) == "exp":
                    if (
                        node.args
                        and isinstance(node.args[0], ast.BinOp)
                        and isinstance(node.args[0].op, ast.Sub)
                    ):
                        sub = node.args[0]
                        if isinstance(sub.left, ast.Name) and isinstance(sub.right, ast.Name):
                            is_explicit = max_of_zero_masked.get(sub.right.id) == sub.left.id
                            gated_info = max_of_mult_gated.get(sub.right.id)
                            is_shared_gate = (
                                gated_info is not None
                                and gated_info[0] == sub.left.id
                                and _shared_gate_factor_on_exp(parent, gated_info[1]) is not None
                            )
                            if is_explicit or is_shared_gate:
                                key = (node.lineno, node.col_offset)
                                if key not in seen:
                                    seen.add(key)
                                    findings.append(
                                        {
                                            "line": node.lineno,
                                            "col": node.col_offset,
                                            "symbol": fn.name,
                                            "confidence": "high",
                                            "message": (
                                                f"Unmasked max '{sub.right.id}' taken over zero-masked values "
                                                f"'{sub.left.id}' before exp({sub.left.id} - {sub.right.id}): when "
                                                f"all valid entries are negative, masked zeros force shift=0 and "
                                                f"defeat log-sum-exp stabilization; mask excluded entries with -inf "
                                                f"before taking max."
                                            ),
                                        }
                                    )

        def update_binding(
            t: str,
            v: ast.AST,
            softmax_vars: set[str],
            masked_softmax_vars: set[str],
            zero_masked_vars: set[str],
            mult_gated_vars: dict[str, set[str]],
            max_of_zero_masked: dict[str, str],
            max_of_mult_gated: dict[str, tuple[str, set[str]]],
        ) -> None:
            if _call_name(v) == "softmax":
                if not (
                    isinstance(v, ast.Call)
                    and v.args
                    and isinstance(v.args[0], ast.Name)
                    and _fn_masks_var_with_neginf(fn, v.args[0].id)
                ):
                    softmax_vars.add(t)
                masked_softmax_vars.discard(t)
            elif _is_direct_mult_with_softmax(v, softmax_vars):
                masked_softmax_vars.add(t)
                softmax_vars.discard(t)
            else:
                softmax_vars.discard(t)
                masked_softmax_vars.discard(t)

            if _is_explicit_zero_masked_expr(v) and not _fn_masks_var_with_neginf(fn, t):
                zero_masked_vars.add(t)
                mult_gated_vars.pop(t, None)
            elif (
                isinstance(v, ast.Call)
                and _call_name(v) in ("where", "select", "masked_fill", "masked_fill_")
                and any(_is_neginf_expr(a) for a in v.args)
            ):
                zero_masked_vars.discard(t)
                mult_gated_vars.pop(t, None)
            else:
                zero_masked_vars.discard(t)
                factors = _collect_mult_factor_names(v)
                if factors and not _fn_masks_var_with_neginf(fn, t):
                    mult_gated_vars[t] = factors
                else:
                    mult_gated_vars.pop(t, None)

            matched_explicit = False
            for xv in zero_masked_vars:
                if _is_unmasked_max_of(v, xv):
                    max_of_zero_masked[t] = xv
                    matched_explicit = True
                    break
            if not matched_explicit:
                if not (t in max_of_zero_masked and _is_max_wrapper_transform(v, t)):
                    max_of_zero_masked.pop(t, None)

            matched_gated = False
            for xv, facs in mult_gated_vars.items():
                if _is_unmasked_max_of(v, xv):
                    max_of_mult_gated[t] = (xv, set(facs))
                    matched_gated = True
                    break
            if not matched_gated:
                if not (t in max_of_mult_gated and _is_max_wrapper_transform(v, t)):
                    max_of_mult_gated.pop(t, None)

        def visit_block(
            stmts: list[ast.stmt],
            softmax_vars: set[str],
            masked_softmax_vars: set[str],
            zero_masked_vars: set[str],
            mult_gated_vars: dict[str, set[str]],
            max_of_zero_masked: dict[str, str],
            max_of_mult_gated: dict[str, tuple[str, set[str]]],
        ) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue

                if isinstance(st, ast.Assign):
                    scan_expr(
                        st.value,
                        softmax_vars,
                        masked_softmax_vars,
                        max_of_zero_masked,
                        max_of_mult_gated,
                    )
                    if len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        update_binding(
                            st.targets[0].id,
                            st.value,
                            softmax_vars,
                            masked_softmax_vars,
                            zero_masked_vars,
                            mult_gated_vars,
                            max_of_zero_masked,
                            max_of_mult_gated,
                        )
                    continue

                if isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        scan_expr(
                            st.value,
                            softmax_vars,
                            masked_softmax_vars,
                            max_of_zero_masked,
                            max_of_mult_gated,
                        )
                        if isinstance(st.target, ast.Name):
                            update_binding(
                                st.target.id,
                                st.value,
                                softmax_vars,
                                masked_softmax_vars,
                                zero_masked_vars,
                                mult_gated_vars,
                                max_of_zero_masked,
                                max_of_mult_gated,
                            )
                    continue

                if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                    scan_expr(
                        st.value,
                        softmax_vars,
                        masked_softmax_vars,
                        max_of_zero_masked,
                        max_of_mult_gated,
                    )
                    t = st.target.id
                    if (
                        isinstance(st.op, ast.Mult)
                        and t in softmax_vars
                        and _is_mask_factor(st.value)
                    ):
                        masked_softmax_vars.add(t)
                        softmax_vars.discard(t)
                    else:
                        softmax_vars.discard(t)
                        masked_softmax_vars.discard(t)
                        zero_masked_vars.discard(t)
                        mult_gated_vars.pop(t, None)
                        max_of_zero_masked.pop(t, None)
                        max_of_mult_gated.pop(t, None)
                    continue

                def _clone() -> Any:
                    return (
                        set(softmax_vars),
                        set(masked_softmax_vars),
                        set(zero_masked_vars),
                        {k: set(v) for k, v in mult_gated_vars.items()},
                        dict(max_of_zero_masked),
                        {k: (v[0], set(v[1])) for k, v in max_of_mult_gated.items()},
                    )

                if isinstance(st, ast.If):
                    scan_expr(
                        st.test,
                        softmax_vars,
                        masked_softmax_vars,
                        max_of_zero_masked,
                        max_of_mult_gated,
                    )
                    visit_block(st.body, *_clone())
                    visit_block(st.orelse, *_clone())
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    scan_expr(
                        st.iter,
                        softmax_vars,
                        masked_softmax_vars,
                        max_of_zero_masked,
                        max_of_mult_gated,
                    )
                    visit_block(st.body, *_clone())
                    visit_block(st.orelse, *_clone())
                elif isinstance(st, ast.While):
                    scan_expr(
                        st.test,
                        softmax_vars,
                        masked_softmax_vars,
                        max_of_zero_masked,
                        max_of_mult_gated,
                    )
                    visit_block(st.body, *_clone())
                    visit_block(st.orelse, *_clone())
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        scan_expr(
                            item.context_expr,
                            softmax_vars,
                            masked_softmax_vars,
                            max_of_zero_masked,
                            max_of_mult_gated,
                        )
                    visit_block(
                        st.body,
                        softmax_vars,
                        masked_softmax_vars,
                        zero_masked_vars,
                        mult_gated_vars,
                        max_of_zero_masked,
                        max_of_mult_gated,
                    )
                elif isinstance(st, _TRY_NODES):
                    visit_block(getattr(st, "body", []), *_clone())
                    for h in getattr(st, "handlers", []):
                        visit_block(h.body, *_clone())
                    visit_block(getattr(st, "orelse", []), *_clone())
                    visit_block(getattr(st, "finalbody", []), *_clone())
                else:
                    scan_expr(
                        st, softmax_vars, masked_softmax_vars, max_of_zero_masked, max_of_mult_gated
                    )

        visit_block(fn.body, set(), set(), set(), {}, {}, {})

    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np
from scipy.special import softmax
def sample_feasible(logits, mask):
    proba = softmax(logits, axis=1)
    proba = proba * mask
    return np.argmax(proba, axis=1)
""",
    """
import jax.numpy as jnp
def masked_boltzmann_weights(advantages, restarting_weights, temp):
    scaled = restarting_weights * advantages / temp
    max_scaled = jnp.max(scaled)
    return restarting_weights * jnp.exp(scaled - max_scaled)
""",
    """
import numpy as np
def where_zero_masked_exp(logits, valid_mask):
    masked = np.where(valid_mask, logits, 0.0)
    m = np.max(masked, axis=-1, keepdims=True)
    return valid_mask * np.exp(masked - m)
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np
def sample_feasible_fixed(logits, mask):
    masked_logits = np.where(mask > 0, logits, -np.inf)
    return np.argmax(masked_logits, axis=1)
""",
    """
import jax.numpy as jnp
def masked_boltzmann_fixed(advantages, restarting_weights, temp):
    scaled = advantages / temp
    max_scaled = jnp.max(jnp.where(restarting_weights > 0, scaled, -jnp.inf))
    return restarting_weights * jnp.exp(scaled - max_scaled)
""",
    """
import jax
import jax.numpy as jnp
def distributional_q_greedy(q_logits, q_atoms):
    q_probs = jax.nn.softmax(q_logits)
    q_mean = jnp.sum(q_probs * q_atoms, axis=-1)
    return jnp.argmax(q_mean, axis=-1)
""",
    """
import numpy as np
def unmasked_logsumexp(logits):
    m = np.max(logits, axis=-1, keepdims=True)
    return np.exp(logits - m)
""",
    """
import numpy as np
from scipy.special import softmax
def scaled_percent_argmax(logits):
    probs = softmax(logits, axis=-1)
    pct = probs * 100.0
    return np.argmax(pct, axis=-1)
""",
    """
import numpy as np
def valid_subset_scaled_exp(valid_logits, temp):
    scaled = valid_logits / temp
    m = np.max(scaled, axis=-1, keepdims=True)
    return np.exp(scaled - m)
""",
]
