"""Static detector for dividing a randomly subsampled tensor sum by population size instead of sample size."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID: str = "d16_sampled_sum_population_denom_mismatch"
TITLE: str = "Subsampled Tensor Sum Divided by Population Size Instead of Sample Size"
FAILURE_CLASS: str = "subsampling_denominator_mismatch"

_REDUCTION_METHODS: frozenset[str] = frozenset(
    {"sum", "mean", "max", "min", "prod", "std", "var", "argmax", "argmin", "topk"}
)
_TRY_NODES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _extract_size_elems(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, (ast.Tuple, ast.List)):
        return list(node.elts)
    return [node]


def _extract_sample_index_pop(rhs: ast.expr) -> str | None:
    """Return population-bound variable name if rhs samples k < N indices from range [0, N)."""
    if isinstance(rhs, ast.Call):
        fname = _call_name(rhs)
        if fname == "randint":
            pop_expr: ast.expr | None = None
            size_expr: ast.expr | None = None
            kw_map = {kw.arg: kw.value for kw in rhs.keywords if kw.arg}
            if len(rhs.args) == 2 and isinstance(rhs.args[1], (ast.Tuple, ast.List)):
                pop_expr, size_expr = rhs.args[0], rhs.args[1]
            elif len(rhs.args) >= 3:
                pop_expr, size_expr = rhs.args[1], rhs.args[2]
            elif "high" in kw_map and "size" in kw_map:
                pop_expr, size_expr = kw_map["high"], kw_map["size"]
            elif len(rhs.args) == 1 and "size" in kw_map:
                pop_expr, size_expr = rhs.args[0], kw_map["size"]
            if isinstance(pop_expr, ast.Name) and size_expr is not None:
                elems = _extract_size_elems(size_expr)
                if elems and not any(
                    isinstance(e, ast.Name) and e.id == pop_expr.id for e in elems
                ):
                    return pop_expr.id
        elif fname == "choice" and len(rhs.args) >= 1:
            pop_expr = rhs.args[0]
            kw_map = {kw.arg: kw.value for kw in rhs.keywords if kw.arg}
            size_expr = rhs.args[1] if len(rhs.args) >= 2 else kw_map.get("size")
            if isinstance(pop_expr, ast.Name) and size_expr is not None:
                elems = _extract_size_elems(size_expr)
                if elems and not any(
                    isinstance(e, ast.Name) and e.id == pop_expr.id for e in elems
                ):
                    return pop_expr.id
    elif isinstance(rhs, ast.Subscript) and isinstance(rhs.value, ast.Call):
        if _call_name(rhs.value) == "randperm" and rhs.value.args:
            pop_expr = rhs.value.args[0]
            if isinstance(pop_expr, ast.Name) and isinstance(rhs.slice, ast.Slice):
                upper = rhs.slice.upper
                if upper is not None and not (
                    isinstance(upper, ast.Name) and upper.id == pop_expr.id
                ):
                    return pop_expr.id
    return None


def _is_reduction_call(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Call) and _call_name(expr) in _REDUCTION_METHODS:
        return True
    if isinstance(expr, ast.Subscript):
        return _is_reduction_call(expr.value)
    return False


def _sum_explicit_positive_axis(call: ast.Call) -> int | None:
    is_method = isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
    axis_expr: ast.expr | None = None
    for kw in call.keywords:
        if kw.arg in ("dim", "axis"):
            axis_expr = kw.value
            break
    if axis_expr is None:
        if is_method and len(call.args) >= 1:
            axis_expr = call.args[0]
        elif not is_method and len(call.args) >= 2:
            axis_expr = call.args[1]
    if (
        isinstance(axis_expr, ast.Constant)
        and isinstance(axis_expr.value, int)
        and not isinstance(axis_expr.value, bool)
        and axis_expr.value > 0
    ):
        return axis_expr.value
    return None


def _extract_sum_target(
    expr: ast.expr, known_sampled: dict[str, str], direct_axis0_vars: set[str]
) -> str | None:
    if not isinstance(expr, ast.Call) or _call_name(expr) != "sum":
        return None
    target: str | None = None
    if (
        isinstance(expr.func, ast.Attribute)
        and isinstance(expr.func.value, ast.Name)
        and expr.func.value.id in known_sampled
    ):
        target = expr.func.value.id
    elif expr.args and isinstance(expr.args[0], ast.Name) and expr.args[0].id in known_sampled:
        target = expr.args[0].id
    if target is None:
        return None
    if target in direct_axis0_vars and _sum_explicit_positive_axis(expr) is not None:
        return None
    return target


def _analyze_function(func: ast.FunctionDef | ast.AsyncFunctionDef, scope: str) -> list[dict[str, Any]]:
    assigns: list[tuple[str, ast.expr, int]] = []

    def _collect_assigns(stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
            ):
                assigns.append((st.targets[0].id, st.value, st.lineno))
            elif (
                isinstance(st, ast.AnnAssign)
                and isinstance(st.target, ast.Name)
                and st.value is not None
            ):
                assigns.append((st.target.id, st.value, st.lineno))
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(st, attr, None)
                if isinstance(sub, list):
                    _collect_assigns(sub)
            if isinstance(st, _TRY_NODES):
                for h in st.handlers:
                    _collect_assigns(h.body)
            if hasattr(ast, "Match") and isinstance(st, ast.Match):
                for case in st.cases:
                    _collect_assigns(case.body)

    _collect_assigns(func.body)

    idx_to_pop: dict[str, str] = {}
    for lhs, rhs, _ in assigns:
        pop = _extract_sample_index_pop(rhs)
        if pop is not None:
            idx_to_pop[lhs] = pop

    if not idx_to_pop:
        return []

    sampled_to_pop: dict[str, str] = {}
    direct_axis0_vars: set[str] = set()
    for lhs, rhs, _ in assigns:
        if lhs in idx_to_pop and _extract_sample_index_pop(rhs) is not None:
            continue
        if _is_reduction_call(rhs):
            sampled_to_pop.pop(lhs, None)
            direct_axis0_vars.discard(lhs)
            continue
        rhs_names = {n.id for n in ast.walk(rhs) if isinstance(n, ast.Name)}
        matched = False
        for iv, pop in idx_to_pop.items():
            if iv in rhs_names and lhs != iv:
                used_for_index = any(
                    isinstance(n, ast.Subscript)
                    and any(isinstance(s, ast.Name) and s.id == iv for s in ast.walk(n.slice))
                    for n in ast.walk(rhs)
                ) or any(
                    isinstance(n, ast.Call)
                    and _call_name(n) in ("gather", "index_select", "take")
                    and any(isinstance(s, ast.Name) and s.id == iv for s in ast.walk(n))
                    for n in ast.walk(rhs)
                )
                if used_for_index:
                    sampled_to_pop[lhs] = pop
                    if (
                        isinstance(rhs, ast.Subscript)
                        and isinstance(rhs.slice, ast.Name)
                        and rhs.slice.id == iv
                    ):
                        direct_axis0_vars.add(lhs)
                    else:
                        direct_axis0_vars.discard(lhs)
                    matched = True
                    break
        if matched:
            continue
        for sv, pop in list(sampled_to_pop.items()):
            if sv in rhs_names and pop not in rhs_names:
                sampled_to_pop[lhs] = pop
                direct_axis0_vars.discard(lhs)
                matched = True
                break
        if not matched:
            sampled_to_pop.pop(lhs, None)
            direct_axis0_vars.discard(lhs)

    if not sampled_to_pop:
        return []

    findings: list[dict[str, Any]] = []
    seen_lines: set[int] = set()

    def _check_exprs(node: ast.AST) -> None:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node is not func
        ):
            return
        numer: ast.expr | None = None
        denom: ast.expr | None = None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            numer, denom = node.left, node.right
        elif isinstance(node, ast.Call) and _call_name(node) in (
            "div",
            "divide",
            "true_divide",
        ):
            if len(node.args) >= 2:
                numer, denom = node.args[0], node.args[1]

        if numer is not None and isinstance(denom, ast.Name):
            s_var = _extract_sum_target(numer, sampled_to_pop, direct_axis0_vars)
            if s_var is not None:
                pop = sampled_to_pop[s_var]
                if denom.id == pop and int(getattr(node, "lineno", 0)) not in seen_lines:
                    seen_lines.add(int(getattr(node, "lineno", 0)))
                    findings.append(
                        {
                            "line": int(getattr(node, "lineno", 0)),
                            "col": int(getattr(node, "col_offset", 0)),
                            "symbol": scope,
                            "confidence": "high",
                            "message": (
                                f"Sum of randomly subsampled tensor `{s_var}` is divided "
                                f"by population size `{pop}` instead of the sample size, "
                                "shrinking the mean estimate by sample_size / population_size."
                            ),
                        }
                    )
        for ch_node in ast.iter_child_nodes(node):
            _check_exprs(ch_node)

    _check_exprs(func)
    return findings


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    findings: list[dict[str, Any]] = []

    def _walk(node: ast.AST, scope: str) -> None:
        if isinstance(node, ast.ClassDef):
            next_scope = f"{scope}.{node.name}" if scope != "<module>" else node.name
            for child in node.body:
                _walk(child, next_scope)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            next_scope = f"{scope}.{node.name}" if scope != "<module>" else node.name
            findings.extend(_analyze_function(node, next_scope))
            for child in node.body:
                _walk(child, next_scope)
            return
        for ch_node in ast.iter_child_nodes(node):
            _walk(ch_node, scope)

    _walk(tree, "<module>")
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
def sparse_query_scores(Q, K, sample_k):
    B, H, L_K, E = K.shape
    _, _, L_Q, _ = Q.shape
    K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
    index_sample = torch.randint(L_K, (L_Q, sample_k))
    K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]
    Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze()
    M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)
    return M
""",
    """
def mc_mean_estimate(values, k):
    n_total = values.shape[0]
    idx = np.random.choice(n_total, k, replace=False)
    sub = values[idx]
    return sub.sum(axis=0) / n_total
""",
    """
def subsample_energy(x, m):
    n = x.shape[0]
    perm = torch.randperm(n)[:m]
    x_sub = x[perm]
    return torch.sum(x_sub, dim=0) / n
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
def sparse_query_scores_fixed(Q, K, sample_k):
    B, H, L_K, E = K.shape
    _, _, L_Q, _ = Q.shape
    K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
    index_sample = torch.randint(L_K, (L_Q, sample_k))
    K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]
    Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze()
    M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), sample_k)
    return M
""",
    """
def sparse_query_scores_mean(Q, K, sample_k):
    B, H, L_K, E = K.shape
    _, _, L_Q, _ = Q.shape
    K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
    index_sample = torch.randint(L_K, (L_Q, sample_k))
    K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]
    Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze()
    M = Q_K_sample.max(-1)[0] - Q_K_sample.mean(-1)
    return M
""",
    """
def full_bootstrap_mean(values):
    n = values.shape[0]
    idx = np.random.randint(0, n, size=(n,))
    boot = values[idx]
    return boot.sum(axis=0) / n
""",
    """
def mc_mean_fixed(values, k):
    n_total = values.shape[0]
    idx = np.random.choice(n_total, k, replace=False)
    sub = values[idx]
    return sub.sum(axis=0) / k
""",
    """
def multi_bootstrap_mean(values, num_reps):
    n = values.shape[0]
    idx = np.random.randint(0, n, size=(n, num_reps))
    boot = values[idx]
    return boot.sum(axis=0) / n
""",
    """
def subsampled_row_means_of_square_matrix(adj, k):
    n = adj.shape[0]
    perm = torch.randperm(n)[:k]
    sub = adj[perm]
    return sub.sum(dim=1) / n
""",
]
