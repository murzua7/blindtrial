"""Detect variance or covariance passed directly as standard-deviation scale to univariate Normal APIs."""

import ast
import re
from typing import Any, TypeGuard, cast

DETECTOR_ID = "d01_variance_passed_as_normal_scale"
TITLE = (
    "Variance or Covariance Passed Directly as Standard Deviation (scale) to Univariate Normal API"
)
FAILURE_CLASS = "formula_or_lag"

_KNOWN_DIST_MODS = (
    "torch.distributions",
    "pyro.distributions",
    "numpyro.distributions",
    "tensorflow_probability",
    "distrax",
)
_VAR_STRICT = frozenset(
    {
        "variance",
        "variances",
        "cov",
        "covs",
        "covar",
        "covars",
        "covariance",
        "covariances",
        "sigma2",
        "sigma_2",
        "sigma_sq",
        "sigma_squared",
        "logvar",
        "log_var",
        "pred_var",
        "post_var",
        "prior_var",
        "noise_var",
        "obs_var",
        "diag_var",
        "diag_cov",
        "y_var",
        "x_var",
        "f_var",
        "q_var",
        "p_var",
        "var_hat",
        "var_x",
        "var_y",
    }
)
_STD_EXPLICIT_RE = re.compile(
    r"(^|_)(std|stddev|stdev|sd|scale|sigma|noise_std|log_std|logstd)($|_)",
    re.I,
)
_LITERAL_TENSOR_CTORS = frozenset(
    {"tensor", "as_tensor", "array", "asarray", "full", "ones", "zeros"}
)


def _unparse(node: ast.AST) -> str:
    return re.sub(r"\s+", "", ast.unparse(node))


def _is_num_const(node: ast.AST) -> TypeGuard[ast.Constant]:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def _call_attr(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _is_explicit_std_name(leaf: str | None) -> bool:
    if not leaf:
        return False
    low = leaf.lower()
    if (
        low in _VAR_STRICT
        or "var" in low
        or "cov" in low
        or "sigma2" in low
        or "sigma_2" in low
        or "sigma_sq" in low
    ):
        return False
    return bool(_STD_EXPLICIT_RE.search(low))


def _has_root_transform(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_attr(sub).lower() in {
            "sqrt",
            "rsqrt",
            "cholesky",
            "std",
        }:
            return True
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow):
            rhs = sub.right
            if _is_num_const(rhs) and abs(float(cast(int | float, rhs.value)) - 0.5) < 1e-6:
                return True
            if (
                isinstance(rhs, ast.BinOp)
                and isinstance(rhs.op, ast.Div)
                and _is_num_const(rhs.left)
                and _is_num_const(rhs.right)
                and float(cast(int | float, rhs.left.value)) == 1.0
                and float(cast(int | float, rhs.right.value)) == 2.0
            ):
                return True
        if isinstance(sub, ast.Call) and _call_attr(sub) == "exp" and sub.args:
            s = _unparse(sub.args[0])
            if "*0.5" in s or "0.5*" in s or "/2" in s:
                return True
    return False


def _is_literal_numeric(node: ast.AST) -> bool:
    if _is_num_const(node):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_literal_numeric(node.operand)
    if isinstance(node, (ast.List, ast.Tuple)):
        return all(_is_literal_numeric(el) for el in node.elts)
    if isinstance(node, ast.Call) and _call_attr(node) in _LITERAL_TENSOR_CTORS and node.args:
        return _is_literal_numeric(node.args[0])
    return False


def _parse_imports(
    tree: ast.AST,
) -> tuple[set[str], set[str], set[str], set[str], set[str], set[str]]:
    normal_aliases: set[str] = set()
    dist_mod_aliases: set[str] = set()
    stats_aliases: set[str] = set()
    norm_aliases: set[str] = set()
    np_aliases: set[str] = set()
    torch_aliases: set[str] = set()

    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                al = a.asname or a.name
                if a.name == "torch":
                    torch_aliases.add(al)
                if a.name == "numpy":
                    np_aliases.add(al)
                if a.name == "scipy.stats":
                    stats_aliases.add(al)
                if any(a.name == km or a.name.startswith(km + ".") for km in _KNOWN_DIST_MODS):
                    dist_mod_aliases.add(al)
        elif isinstance(n, ast.ImportFrom) and n.module:
            m = n.module
            for a in n.names:
                al = a.asname or a.name
                if any(m == km or m.startswith(km + ".") for km in _KNOWN_DIST_MODS):
                    if a.name == "Normal":
                        normal_aliases.add(al)
                if m == "torch" and a.name == "distributions":
                    dist_mod_aliases.add(al)
                if m == "scipy" and a.name == "stats":
                    stats_aliases.add(al)
                if m == "scipy.stats" and a.name == "norm":
                    norm_aliases.add(al)
                if m in ("tensorflow_probability", "pyro", "numpyro") and a.name == "distributions":
                    dist_mod_aliases.add(al)
    return normal_aliases, dist_mod_aliases, stats_aliases, norm_aliases, np_aliases, torch_aliases


def _norm_scale_arg(
    call: ast.Call,
    imps: tuple[set[str], set[str], set[str], set[str], set[str], set[str]],
) -> ast.expr | None:
    normal_aliases, dist_mod_aliases, stats_aliases, norm_aliases, np_aliases, torch_aliases = imps
    fn = call.func
    cn = _call_attr(call)
    kw = {k.arg: k.value for k in call.keywords if k.arg}
    if any(
        k in kw for k in ("covariance_matrix", "precision_matrix", "scale_tril", "cov", "variance")
    ):
        return None

    if isinstance(fn, ast.Name):
        if cn in normal_aliases or cn in norm_aliases:
            return kw["scale"] if "scale" in kw else (call.args[1] if len(call.args) >= 2 else None)
    elif isinstance(fn, ast.Attribute):
        owner = _unparse(fn.value)
        if cn == "Normal" and (
            owner in dist_mod_aliases
            or any(owner == f"{t}.distributions" for t in torch_aliases)
            or any(
                owner.startswith(p)
                for p in (
                    "torch.distributions",
                    "pyro.distributions",
                    "numpyro.distributions",
                    "tfp.distributions",
                    "tfd.",
                    "distrax.",
                )
            )
        ):
            return kw["scale"] if "scale" in kw else (call.args[1] if len(call.args) >= 2 else None)
        if cn == "normal" and (
            owner in torch_aliases or any(owner == f"{p}.random" for p in np_aliases)
        ):
            if "scale" in kw:
                return kw["scale"]
            if "std" in kw:
                return kw["std"]
            if len(call.args) >= 2 and not isinstance(call.args[1], (ast.Tuple, ast.List)):
                return call.args[1]
        if cn == "norm" and (owner in stats_aliases or owner == "scipy.stats"):
            return kw["scale"] if "scale" in kw else (call.args[1] if len(call.args) >= 2 else None)
        if cn in {"pdf", "logpdf", "cdf", "logcdf", "sf", "logsf", "ppf", "isf"} and (
            owner in norm_aliases
            or any(owner == f"{s}.norm" for s in stats_aliases)
            or owner == "scipy.stats.norm"
        ):
            return kw["scale"] if "scale" in kw else (call.args[2] if len(call.args) >= 3 else None)
        if cn == "rvs" and (
            owner in norm_aliases
            or any(owner == f"{s}.norm" for s in stats_aliases)
            or owner == "scipy.stats.norm"
        ):
            return kw["scale"] if "scale" in kw else (call.args[1] if len(call.args) >= 2 else None)
    return None


def _sym_key(node: ast.AST) -> tuple[str | None, str | None]:
    if isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Name):
        return node.id, node.id
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ):
        return f"self.{node.attr}", node.attr
    return None, None


def _expr_has_square(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow):
            if _is_num_const(sub.right) and float(cast(int | float, sub.right.value)) == 2.0:
                return True
        if isinstance(sub, ast.Call) and _call_attr(sub) in ("square", "pow"):
            return True
    return False


def _is_gaussian_quad_denom(node: ast.BinOp) -> ast.expr | None:
    if not isinstance(node.op, ast.Div):
        return None
    if not _expr_has_square(node.left):
        return None
    if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, ast.Mult):
        for c_side, v_side in (
            (node.right.left, node.right.right),
            (node.right.right, node.right.left),
        ):
            if _is_num_const(c_side) and float(cast(int | float, c_side.value)) == 2.0:
                return v_side
    return None


def _collect_proven_variance_symbols(scope_node: ast.AST, only_self: bool = False) -> set[str]:
    proven: set[str] = set()
    for n in ast.walk(scope_node):
        if isinstance(n, ast.Call):
            cn = _call_attr(n)
            if cn == "sqrt":
                arg = (
                    n.args[0]
                    if n.args
                    else (n.func.value if isinstance(n.func, ast.Attribute) else None)
                )
                if arg is not None:
                    k, leaf = _sym_key(arg)
                    if (
                        k
                        and (not only_self or k.startswith("self."))
                        and not _is_explicit_std_name(leaf)
                    ):
                        proven.add(k)
            elif cn in {"MultivariateNormal", "multivariate_normal"}:
                kw = {k.arg: k.value for k in n.keywords if k.arg}
                cov_arg = (
                    kw.get("covariance_matrix")
                    or kw.get("cov")
                    or (n.args[1] if len(n.args) >= 2 else None)
                )
                if cov_arg is not None:
                    k, _ = _sym_key(cov_arg)
                    if k and (not only_self or k.startswith("self.")):
                        proven.add(k)
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
            if _is_num_const(n.right) and abs(float(cast(int | float, n.right.value)) - 0.5) < 1e-6:
                k, leaf = _sym_key(n.left)
                if (
                    k
                    and (not only_self or k.startswith("self."))
                    and not _is_explicit_std_name(leaf)
                ):
                    proven.add(k)
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            v_side = _is_gaussian_quad_denom(n)
            if v_side is not None:
                k, leaf = _sym_key(v_side)
                if (
                    k
                    and (not only_self or k.startswith("self."))
                    and not _is_explicit_std_name(leaf)
                ):
                    proven.add(k)
        elif isinstance(n, ast.Assign) and len(n.targets) == 1:
            k, leaf = _sym_key(n.targets[0])
            if k and (not only_self or k.startswith("self.")):
                if isinstance(n.value, ast.Call) and _call_attr(n.value) in {"var", "cov"}:
                    proven.add(k)
                elif (
                    isinstance(n.value, ast.BinOp)
                    and isinstance(n.value.op, ast.Pow)
                    and _is_num_const(n.value.right)
                    and float(cast(int | float, n.value.right.value)) == 2.0
                    and not _is_explicit_std_name(leaf)
                ):
                    proven.add(k)
    return proven


def _header_exprs(stmt: ast.stmt) -> list[ast.AST]:
    if isinstance(stmt, (ast.If, ast.While)):
        return [stmt.test]
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return [stmt.iter]
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return [item.context_expr for item in stmt.items]
    if isinstance(stmt, ast.Try):
        return []
    if hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar):
        return []
    if hasattr(ast, "Match") and isinstance(stmt, ast.Match):
        return [stmt.subject]
    return [stmt]


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []

    imps = _parse_imports(tree)
    if not any(imps):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()

    def scan_function(
        fn: ast.FunctionDef | ast.AsyncFunctionDef, class_proven: set[str], qualname: str
    ) -> None:
        local_proven = class_proven | _collect_proven_variance_symbols(fn, only_self=False)
        rooted_vars: set[str] = set()
        literal_vars: set[str] = set()

        def check_expr_node(expr_root: ast.AST) -> None:
            for sub in ast.walk(expr_root):
                if isinstance(sub, ast.Call):
                    sc = _norm_scale_arg(sub, imps)
                    if sc is None or _has_root_transform(sc):
                        continue
                    k, leaf = _sym_key(sc)
                    if not k or not leaf or k in rooted_vars:
                        continue
                    if k in local_proven:
                        conf = "high"
                        msg = (
                            f"'{k}' is used as a variance/covariance in this scope (via sqrt/MultivariateNormal/var) "
                            f"but passed directly without sqrt() as the standard-deviation scale of univariate Normal."
                        )
                    elif leaf.lower() in _VAR_STRICT and k not in literal_vars:
                        conf = "medium"
                        msg = (
                            f"Variance/covariance symbol '{k}' is passed directly without sqrt() as the "
                            f"standard-deviation scale argument of univariate Normal."
                        )
                    else:
                        continue
                    key = (sub.lineno, sub.col_offset, qualname)
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            {
                                "line": sub.lineno,
                                "col": sub.col_offset,
                                "symbol": qualname,
                                "confidence": conf,
                                "message": msg,
                            }
                        )

        def _handle_assign(target: ast.AST, value: ast.AST) -> None:
            check_expr_node(value)
            k, _ = _sym_key(target)
            if k:
                if _has_root_transform(value):
                    rooted_vars.add(k)
                    literal_vars.discard(k)
                elif _is_literal_numeric(value):
                    literal_vars.add(k)
                    rooted_vars.discard(k)
                else:
                    rooted_vars.discard(k)
                    literal_vars.discard(k)

        def visit_stmts(stmts: list[ast.stmt]) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(st, ast.Assign) and len(st.targets) == 1:
                    _handle_assign(st.targets[0], st.value)
                    continue
                if isinstance(st, ast.AnnAssign) and st.value is not None:
                    _handle_assign(st.target, st.value)
                    continue
                for hdr in _header_exprs(st):
                    check_expr_node(hdr)
                for child_list_name in ("body", "orelse", "finalbody"):
                    child_list = getattr(st, child_list_name, None)
                    if isinstance(child_list, list):
                        visit_stmts(child_list)
                handlers = getattr(st, "handlers", None)
                if isinstance(handlers, list):
                    for h in handlers:
                        visit_stmts(h.body)
                cases = getattr(st, "cases", None)
                if isinstance(cases, list):
                    for c in cases:
                        visit_stmts(c.body)

        visit_stmts(fn.body)

    def walk_tree(stmts: list[ast.stmt], prefix: str, class_proven: set[str]) -> None:
        for st in stmts:
            if isinstance(st, ast.ClassDef):
                cp = _collect_proven_variance_symbols(st, only_self=True)
                cls_prefix = f"{prefix}.{st.name}" if prefix else st.name
                walk_tree(st.body, cls_prefix, cp)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qn = f"{prefix}.{st.name}" if prefix else st.name
                scan_function(st, class_proven, qn)
                walk_tree(st.body, qn, class_proven)

    walk_tree(tree.body, "", set())
    return findings


SELF_TEST_POSITIVES = [
    """
import torch
class DiagNormal:
    def _cache(self):
        self._s = torch.sqrt(self.covs)
    def sample(self, n):
        if self.covariance_type == "diag":
            return torch.distributions.Normal(self.means, self.covs).sample([n])
        return torch.distributions.MultivariateNormal(self.means, self.covs).sample([n])
""",
    """
import numpy as np
def draw_like(x):
    mu = np.mean(x)
    v = np.var(x)
    return np.random.normal(mu, v, size=100)
""",
    """
from scipy import stats
def gaussian_logpdf(x, mu, pred_var):
    return stats.norm.logpdf(x, loc=mu, scale=pred_var)
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch
class DiagNormalFixed:
    def _cache(self):
        self._s = torch.sqrt(self.covs)
    def sample(self, n):
        if self.covariance_type == "diag":
            return torch.distributions.Normal(self.means, torch.sqrt(self.covs)).sample([n])
        return torch.distributions.MultivariateNormal(self.means, self.covs).sample([n])
""",
    """
import torch
def test_log_prob(flag):
    if flag:
        c_torch = torch.sqrt(torch.tensor([1.3]))
        d = torch.distributions.Normal(torch.tensor([1.7]), c_torch)
    c_torch = torch.tensor([2.0])
    d2 = torch.distributions.Normal(torch.tensor([1.7]), torch.sqrt(c_torch))
    return d2
""",
    """
from custom_library.distributions import Normal
def build_custom(means, covs):
    return Normal(means, covs)
""",
    """
import jax
def sample_jax(key, shape):
    return jax.random.normal(key, shape)
""",
    """
import torch
class ScaledGaussian:
    def half_width(self, x):
        return x / (2 * self.std)
    def sample(self):
        return torch.distributions.Normal(self.mean, self.std).sample()
""",
    """
import torch
def annotated_rooted_var(mu, raw_var):
    variance: torch.Tensor = torch.sqrt(raw_var)
    return torch.distributions.Normal(mu, variance).sample()
""",
]
