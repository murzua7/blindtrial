"""Static detector for silently dropped named parameters in delegating wrappers."""

import ast
import re
from typing import Any

DETECTOR_ID: str = "d07_dropped_wrapper_parameter"
TITLE: str = "Silently Dropped Named Parameter in Delegating Wrapper Method or Function"
FAILURE_CLASS: str = "formula_or_lag"

_PROTOCOL_IGNORED_PARAMS: set[str] = {
    "self",
    "cls",
    "key",
    "rng",
    "event",
    "sender",
    "exc_type",
    "exc_val",
    "exc_tb",
    "frame",
    "signum",
    "ctx",
    "context",
    "args",
    "kwargs",
}

_SKIP_DECORATORS: tuple[str, ...] = ("abstractmethod", "overload", "deprecated")
_REFLECTION_NAMES: set[str] = {"locals", "vars", "eval", "exec", "currentframe", "_getframe"}
_IGNORED_DOC_RE = re.compile(
    r"(ignor|unused|deprecat|not\s+used|no-?op|compat|dummy|placeholder|reserved)",
    re.IGNORECASE,
)
_TRY_TYPES = (ast.Try, getattr(ast, "TryStar", ast.Try))


def _decorator_names(fnode: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    names: list[str] = []
    for dec in fnode.decorator_list:
        if isinstance(dec, ast.Name):
            names.append(dec.id)
        elif isinstance(dec, ast.Attribute):
            names.append(dec.attr)
        elif isinstance(dec, ast.Call):
            if isinstance(dec.func, ast.Name):
                names.append(dec.func.id)
            elif isinstance(dec.func, ast.Attribute):
                names.append(dec.func.attr)
    return names


def _is_staticmethod(fnode: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return "staticmethod" in _decorator_names(fnode)


def _is_overload(fnode: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any("overload" in n.lower() for n in _decorator_names(fnode))


def _get_param_lists(
    fnode: ast.FunctionDef | ast.AsyncFunctionDef,
    is_method: bool,
) -> tuple[list[str], list[str], str | None]:
    args = fnode.args
    pos = [a.arg for a in args.posonlyargs + args.args]
    receiver: str | None = None
    if is_method and not _is_staticmethod(fnode) and pos:
        receiver = pos[0]
        pos = pos[1:]
    kwonly = [a.arg for a in args.kwonlyargs]
    return pos, kwonly, receiver


def _is_stub_body(fnode: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = list(fnode.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if not body:
        return True
    if len(body) == 1:
        only = body[0]
        if isinstance(only, ast.Pass):
            return True
        if (
            isinstance(only, ast.Expr)
            and isinstance(only.value, ast.Constant)
            and only.value.value is Ellipsis
        ):
            return True
        if isinstance(only, ast.Raise):
            return True
    return False


def _loaded_names_in_body(fnode: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[set[str], bool]:
    loaded: set[str] = set()
    uses_reflection = False
    for stmt in fnode.body:
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                loaded.add(n.id)
                if n.id in _REFLECTION_NAMES:
                    uses_reflection = True
            elif isinstance(n, ast.Attribute) and n.attr in ("currentframe", "_getframe"):
                uses_reflection = True
    return loaded, uses_reflection


def _decorator_should_skip(fnode: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for name in _decorator_names(fnode):
        if any(tok in name.lower() for tok in _SKIP_DECORATORS):
            return True
    return False


def _doc_marks_param_ignored(doc: str, param: str) -> bool:
    if not doc:
        return False
    pattern = re.compile(rf"\b{re.escape(param)}\b[^\n]{{0,140}}", re.IGNORECASE)
    for m in pattern.finditer(doc):
        if _IGNORED_DOC_RE.search(m.group(0)):
            return True
    return False


def _find_delegated_calls(fnode: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Call]:
    calls: list[ast.Call] = []

    def _scan(stmts: list[ast.stmt], assigned_calls: dict[str, ast.Call]) -> None:
        local_assigned = dict(assigned_calls)
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                tgt = stmt.targets[0].id
                if isinstance(stmt.value, ast.Call):
                    local_assigned[tgt] = stmt.value
                else:
                    local_assigned.pop(tgt, None)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                tgt = stmt.target.id
                if isinstance(stmt.value, ast.Call):
                    local_assigned[tgt] = stmt.value
                else:
                    local_assigned.pop(tgt, None)
            elif isinstance(stmt, ast.Return) and stmt.value is not None:
                if isinstance(stmt.value, ast.Call):
                    calls.append(stmt.value)
                elif isinstance(stmt.value, ast.Name) and stmt.value.id in local_assigned:
                    calls.append(local_assigned[stmt.value.id])
            elif isinstance(stmt, ast.If):
                _scan(stmt.body, local_assigned)
                _scan(stmt.orelse, local_assigned)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                _scan(stmt.body, local_assigned)
                _scan(stmt.orelse, local_assigned)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                _scan(stmt.body, local_assigned)
            elif isinstance(stmt, _TRY_TYPES):
                _scan(stmt.body, local_assigned)
                for handler in stmt.handlers:
                    _scan(handler.body, local_assigned)
                _scan(stmt.orelse, local_assigned)
                _scan(stmt.finalbody, local_assigned)

    try:
        _scan(fnode.body, {})
    except RecursionError:
        pass
    return calls


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    """Detect named wrapper parameters that are unread and omitted when delegating to a sibling."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()

    def _audit_scope(
        funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        is_method: bool,
        owner_prefix: str,
    ) -> None:
        callee_loaded_cache: dict[str, set[str]] = {}

        def _callee_loads(name: str) -> set[str]:
            if name not in callee_loaded_cache:
                loaded, _ = _loaded_names_in_body(funcs[name])
                callee_loaded_cache[name] = loaded
            return callee_loaded_cache[name]

        for fname, fnode in funcs.items():
            if _is_stub_body(fnode) or _decorator_should_skip(fnode):
                continue
            pos, kwonly, receiver = _get_param_lists(fnode, is_method)
            candidate_params = [
                p
                for p in pos + kwonly
                if not p.startswith("_") and p not in _PROTOCOL_IGNORED_PARAMS
            ]
            if not candidate_params:
                continue

            loaded, uses_reflection = _loaded_names_in_body(fnode)
            if uses_reflection:
                continue
            unused_params = [p for p in candidate_params if p not in loaded]
            if not unused_params:
                continue

            doc = ast.get_docstring(fnode) or ""
            for call in _find_delegated_calls(fnode):
                callee_name: str | None = None
                if (
                    is_method
                    and receiver is not None
                    and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == receiver
                ):
                    callee_name = call.func.attr
                elif not is_method and isinstance(call.func, ast.Name):
                    callee_name = call.func.id

                if not callee_name or callee_name == fname or callee_name not in funcs:
                    continue

                target_fn = funcs[callee_name]
                t_pos, t_kwonly, _ = _get_param_lists(target_fn, is_method)
                t_all = set(t_pos) | set(t_kwonly)
                passed_kw = {kw.arg for kw in call.keywords if kw.arg is not None}
                has_starargs = any(isinstance(a, ast.Starred) for a in call.args)
                target_loaded = _callee_loads(callee_name)

                for param in unused_params:
                    if param not in t_all or param in passed_kw:
                        continue
                    if param not in target_loaded:
                        continue
                    if param in t_pos:
                        p_idx = t_pos.index(param)
                        if has_starargs or len(call.args) > p_idx:
                            continue
                    if _doc_marks_param_ignored(doc, param):
                        continue
                    key = (call.lineno, call.col_offset, param)
                    if key in seen:
                        continue
                    seen.add(key)
                    sym = f"{owner_prefix}.{fname}" if owner_prefix else fname
                    findings.append(
                        {
                            "line": call.lineno,
                            "col": call.col_offset,
                            "symbol": sym,
                            "confidence": "high",
                            "message": (
                                f"Parameter `{param}` declared in `{sym}` is never read and is not "
                                f"forwarded to `{callee_name}(...)`, which actively consumes `{param}`."
                            ),
                        }
                    )

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            methods = {
                item.name: item
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not _is_overload(item)
            }
            _audit_scope(methods, is_method=True, owner_prefix=node.name)

    top_funcs = {
        item.name: item
        for item in tree.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _is_overload(item)
    }
    _audit_scope(top_funcs, is_method=False, owner_prefix="")
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """class SobolevLoss:
    def rel(self, x, y, quadrature=None, take_root=True):
        diff = ((x - y) ** 2).sum()
        return diff ** 0.5 if take_root else diff

    def __call__(self, y_pred, y, quadrature=None, take_root=True):
        return self.rel(y_pred, y, quadrature=quadrature)
""",
    """def solve_core(a, b, tol=1e-6, max_iter=100):
    err = abs(a - b)
    for _ in range(max_iter):
        if err < tol:
            break
    return err

def solve(a, b, tol=1e-6, max_iter=100):
    res = solve_core(a, b, tol=tol)
    return res
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """class SobolevLossFixed:
    def rel(self, x, y, quadrature=None, take_root=True):
        diff = ((x - y) ** 2).sum()
        return diff ** 0.5 if take_root else diff

    def __call__(self, y_pred, y, quadrature=None, take_root=True):
        return self.rel(y_pred, y, quadrature=quadrature, take_root=take_root)
""",
    """class ExplicitOverrideWrapper:
    def compute(self, x, normalize=True):
        return x / x.sum() if normalize else x

    def raw_call(self, x, normalize=False):
        return self.compute(x, normalize=False)
""",
    """class ProtocolIgnoredParam:
    def forward(self, x, flag=True):
        return x if flag else -x

    def __call__(self, x, flag=True):
        "flag: ignored for API compatibility."
        return self.forward(x)
""",
    """class UnimplementedCalleePlaceholder:
    def forward(self, x, diag=True):
        return x * 2

    def __call__(self, x, diag=True):
        return self.forward(x)
""",
    """class StaticHelperPositional:
    @staticmethod
    def core(x, y):
        return x + y

    def run(self, a, b, x=0):
        return self.core(a, b)
""",
]
