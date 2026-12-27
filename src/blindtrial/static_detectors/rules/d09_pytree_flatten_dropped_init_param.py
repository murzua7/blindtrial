import ast
import re
from typing import Any

DETECTOR_ID = "d09_pytree_flatten_dropped_init_param"
TITLE = "JAX PyTree node drops stored __init__ attribute during tree_flatten"
FAILURE_CLASS = "identity_violation"

_SKIP_DECORATOR_TOKENS = ("dataclass", "struct.dataclass")
_TRANSIENT_NAME_RE = re.compile(
    r"(^|_)(cache|cached|logger|log|verbose|debug|profiler|timer|lock)$",
    re.IGNORECASE,
)
_STD_BASES = {"object", "ABC", "Generic", "Protocol"}


def _iter_local_nodes(root: ast.AST) -> Any:
    stack = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _decorator_names(node: ast.ClassDef | ast.FunctionDef) -> list[str]:
    out = []
    for d in node.decorator_list:
        try:
            out.append(ast.unparse(d))
        except Exception:
            pass
    return out


def _is_abstract_method(fn: ast.FunctionDef) -> bool:
    for d in _decorator_names(fn):
        if "abstractmethod" in d:
            return True
    stmts = fn.body
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    if not stmts:
        return True
    if len(stmts) == 1:
        s = stmts[0]
        if isinstance(s, (ast.Pass, ast.Raise)):
            return True
        if (
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Constant)
            and s.value.value is Ellipsis
        ):
            return True
    return False


def _is_abstract_class(cls: ast.ClassDef) -> bool:
    for b in cls.bases:
        bname = (
            b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else "")
        )
        if bname == "ABC":
            return True
    for kw in cls.keywords:
        if kw.arg == "metaclass":
            mname = (
                kw.value.id
                if isinstance(kw.value, ast.Name)
                else (kw.value.attr if isinstance(kw.value, ast.Attribute) else "")
            )
            if "ABC" in mname:
                return True
    for item in cls.body:
        if isinstance(item, ast.FunctionDef):
            if any("abstractmethod" in d for d in _decorator_names(item)):
                return True
    return False


def _is_pytree_node_class(cls: ast.ClassDef) -> bool:
    decs = _decorator_names(cls)
    if any(tok in d for d in decs for tok in _SKIP_DECORATOR_TOKENS):
        methods = {m.name for m in cls.body if isinstance(m, ast.FunctionDef)}
        return "tree_flatten" in methods
    if any("register_pytree_node_class" in d for d in decs):
        return True
    methods = {m.name for m in cls.body if isinstance(m, ast.FunctionDef)}
    return "tree_flatten" in methods and "tree_unflatten" in methods


def _base_names(cls: ast.ClassDef) -> list[str]:
    names = []
    for b in cls.bases:
        if isinstance(b, ast.Name):
            names.append(b.id)
        elif isinstance(b, ast.Attribute):
            names.append(b.attr)
    return names


def _mro_in_module(
    cls_name: str, class_map: dict[str, ast.ClassDef]
) -> tuple[list[ast.ClassDef], bool]:
    order: list[ast.ClassDef] = []
    visited: set[str] = set()
    has_external_base = False

    def dfs(name: str) -> None:
        nonlocal has_external_base
        if name in visited:
            return
        if name not in class_map:
            if name and name not in _STD_BASES:
                has_external_base = True
            return
        visited.add(name)
        c = class_map[name]
        order.append(c)
        for b in _base_names(c):
            dfs(b)

    dfs(cls_name)
    return order, has_external_base


def _resolve_method(
    mro: list[ast.ClassDef], method_name: str
) -> tuple[ast.ClassDef, ast.FunctionDef] | None:
    for c in mro:
        for item in c.body:
            if isinstance(item, ast.FunctionDef) and item.name == method_name:
                return c, item
    return None


def _is_dynamic_introspection(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Attribute) and node.attr in ("__dict__", "__getstate__"):
            return True
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in (
                "vars",
                "getattr",
                "fields",
                "asdict",
                "astuple",
            ):
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr in (
                "fields",
                "asdict",
                "astuple",
                "__getstate__",
            ):
                return True
    return False


def _collect_reachable_self_attrs(
    mro: list[ast.ClassDef], start_fn: ast.FunctionDef, has_external_base: bool
) -> tuple[set[str], bool]:
    accessed: set[str] = set()
    visited_methods: set[tuple[str, str]] = set()
    is_closed = True

    def visit_fn(owner_cls: ast.ClassDef, fn: ast.FunctionDef) -> None:
        nonlocal is_closed
        key = (owner_cls.name, fn.name)
        if key in visited_methods:
            return
        visited_methods.add(key)
        if _is_dynamic_introspection(fn) or _is_abstract_method(fn):
            is_closed = False
            return
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                is_super_call = isinstance(node.func, ast.Name) and node.func.id == "super"
                if not is_super_call:
                    for a in node.args:
                        if isinstance(a, ast.Name) and a.id == "self":
                            is_closed = False
                    for kw in node.keywords:
                        if isinstance(kw.value, ast.Name) and kw.value.id == "self":
                            is_closed = False
                if isinstance(node.func, ast.Attribute):
                    if (
                        isinstance(node.func.value, ast.Call)
                        and isinstance(node.func.value.func, ast.Name)
                        and node.func.value.func.id == "super"
                    ):
                        sname = node.func.attr
                        owner_idx = next((i for i, c in enumerate(mro) if c is owner_cls), -1)
                        resolved = (
                            _resolve_method(mro[owner_idx + 1 :], sname) if owner_idx >= 0 else None
                        )
                        if resolved is None:
                            is_closed = False
                        else:
                            visit_fn(resolved[0], resolved[1])
                        continue
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "self":
                        resolved = _resolve_method(mro, node.func.attr)
                        if resolved is None and has_external_base:
                            is_closed = False
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
            ):
                attr = node.attr
                accessed.add(attr)
                resolved = _resolve_method(mro, attr)
                if resolved is not None:
                    visit_fn(resolved[0], resolved[1])

    owner = mro[0]
    for c in mro:
        if start_fn in c.body:
            owner = c
            break
    visit_fn(owner, start_fn)
    return accessed, is_closed


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    if "tree_flatten" not in source and "register_pytree_node_class" not in source:
        return []

    class_map: dict[str, ast.ClassDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            class_map[node.name] = node

    findings: list[dict[str, Any]] = []

    for cls in class_map.values():
        if not _is_pytree_node_class(cls) or _is_abstract_class(cls):
            continue
        methods = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}
        init_fn = methods.get("__init__")
        if init_fn is None:
            continue

        mro, has_external_base = _mro_in_module(cls.name, class_map)
        flatten_res = _resolve_method(mro, "tree_flatten")
        if flatten_res is None:
            continue
        _, flatten_fn = flatten_res

        if not any(isinstance(n, ast.Return) for n in ast.walk(flatten_fn)):
            continue

        accessed_in_flatten, is_closed = _collect_reachable_self_attrs(
            mro, flatten_fn, has_external_base
        )
        if not is_closed:
            continue

        init_params = [
            a.arg
            for a in (init_fn.args.posonlyargs + init_fn.args.args + init_fn.args.kwonlyargs)
            if a.arg != "self"
        ]
        param_set = set(init_params)

        forwarded_to_super: set[str] = set()
        for sub in _iter_local_nodes(init_fn):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "__init__"
            ):
                if (
                    isinstance(sub.func.value, ast.Call)
                    and isinstance(sub.func.value.func, ast.Name)
                    and sub.func.value.func.id == "super"
                ):
                    for a in sub.args:
                        for n in ast.walk(a):
                            if isinstance(n, ast.Name) and n.id in param_set:
                                forwarded_to_super.add(n.id)
                    for kw in sub.keywords:
                        for n in ast.walk(kw.value):
                            if isinstance(n, ast.Name) and n.id in param_set:
                                forwarded_to_super.add(n.id)

        stored_params: dict[str, list[tuple[str, int, int]]] = {}
        param_all_attrs: dict[str, set[str]] = {}
        for sub in _iter_local_nodes(init_fn):
            pairs: list[tuple[ast.AST, ast.AST, int, int]] = []
            if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    pairs.append((tgt, sub.value, sub.lineno, sub.col_offset))
            elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                pairs.append((sub.target, sub.value, sub.lineno, sub.col_offset))
            for tgt_item, val_item, lineno, col in pairs:
                tgt, val = tgt_item, val_item  # type: ignore[assignment]
                if (
                    isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "self"
                ):
                    rhs_names = {
                        n.id
                        for n in ast.walk(val)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                    }
                    matched = rhs_names & param_set
                    for p in matched:
                        param_all_attrs.setdefault(p, set()).add(tgt.attr)
                    if len(matched) == 1:
                        p = next(iter(matched))
                        if p not in forwarded_to_super and not _TRANSIENT_NAME_RE.search(p):
                            stored_params.setdefault(p, []).append((tgt.attr, lineno, col))

        if not stored_params:
            continue

        attr_to_props: dict[str, set[str]] = {}
        trivial_prop_methods: set[str] = set()
        for mname, mfn in methods.items():
            is_prop = any(
                (isinstance(d, ast.Name) and d.id == "property")
                or (isinstance(d, ast.Attribute) and d.attr == "property")
                for d in mfn.decorator_list
            )
            if is_prop:
                rets = [
                    n.value
                    for n in ast.walk(mfn)
                    if isinstance(n, ast.Return) and n.value is not None
                ]
                if (
                    len(rets) == 1
                    and isinstance(rets[0], ast.Attribute)
                    and isinstance(rets[0].value, ast.Name)
                    and rets[0].value.id == "self"
                ):
                    attr_to_props.setdefault(rets[0].attr, set()).add(mname)
                    trivial_prop_methods.add(mname)

        used_in_methods: set[str] = set()
        for mname, mfn in methods.items():
            if (
                mname in ("__init__", "__repr__", "__str__", "tree_flatten", "tree_unflatten")
                or mname in trivial_prop_methods
            ):
                continue
            for n in ast.walk(mfn):
                if (
                    isinstance(n, ast.Attribute)
                    and isinstance(n.value, ast.Name)
                    and n.value.id == "self"
                ):
                    used_in_methods.add(n.attr)

        for param, attr_entries in stored_params.items():
            all_aliases: set[str] = set()
            for attr_name in param_all_attrs.get(param, set()):
                all_aliases.add(attr_name)
                all_aliases |= attr_to_props.get(attr_name, set())
            if all_aliases & accessed_in_flatten:
                continue
            hit = None
            for attr, lineno, col in attr_entries:
                aliases = {attr} | attr_to_props.get(attr, set())
                if aliases & used_in_methods:
                    hit = (attr, lineno, col)
                    break
            if hit is None:
                continue
            attr, lineno, col = hit
            findings.append(
                {
                    "line": lineno,
                    "col": col,
                    "symbol": f"{cls.name}.__init__",
                    "confidence": "high",
                    "message": (
                        f"PyTree node '{cls.name}' stores __init__ parameter '{param}' on "
                        f"'self.{attr}' and uses it in methods, but '{flatten_res[0].name}.tree_flatten' "
                        f"never serializes it in children or aux_data, silently resetting it on "
                        f"jax.jit / tree_unflatten round-trips."
                    ),
                }
            )

    return findings


SELF_TEST_POSITIVES = [
    """
import abc
import jax

class BaseLoss(abc.ABC):
    def __init__(self, weight=1.0):
        self._weight = weight

    @property
    @abc.abstractmethod
    def children_tuple(self):
        pass

    def tree_flatten(self):
        return self.children_tuple, None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, **(aux or {}))

@jax.tree_util.register_pytree_node_class
class GaussianLoss(BaseLoss):
    def __init__(self, mean, targets, normalize=True, weight=1.0):
        self._mean = mean
        self._targets = targets
        self._normalize = normalize
        super().__init__(weight=weight)

    @property
    def children_tuple(self):
        return (self._mean, self._targets, self._weight)

    def evaluate(self):
        err = (self._mean - self._targets) ** 2
        return err + (0.5 if self._normalize else 0.0)
""",
    """
import jax

@jax.tree_util.register_pytree_node_class
class ScaledTransform:
    def __init__(self, weights, use_bias=True):
        self.weights = weights
        self.use_bias = use_bias

    def tree_flatten(self):
        return (self.weights,), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)

    def apply(self, x):
        return x @ self.weights + (1.0 if self.use_bias else 0.0)
""",
]

SELF_TEST_NEGATIVES = [
    """
import jax

@jax.tree_util.register_pytree_node_class
class FixedScaledTransform:
    def __init__(self, weights, use_bias=True):
        self.weights = weights
        self.use_bias = use_bias

    def tree_flatten(self):
        return (self.weights,), {"use_bias": self.use_bias}

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, **aux)

    def apply(self, x):
        return x @ self.weights + (1.0 if self.use_bias else 0.0)
""",
    """
import abc
import jax

class AbstractLoss(abc.ABC):
    def __init__(self, weight=1.0):
        self._weight = weight

    @property
    @abc.abstractmethod
    def parts(self):
        raise NotImplementedError

    def tree_flatten(self):
        return self.parts, None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)

    def scaled(self, x):
        return self._weight * x
""",
    """
import jax

@jax.tree_util.register_pytree_node_class
class DynamicPyTree:
    def __init__(self, x, mode="fast"):
        self.x = x
        self.mode = mode

    def tree_flatten(self):
        d = vars(self)
        return (d["x"],), {"mode": d["mode"]}

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, **aux)

    def run(self):
        return self.x if self.mode == "fast" else self.x * 2
""",
    """
import jax

@jax.tree_util.register_pytree_node_class
class DerivedAttrPyTree:
    def __init__(self, matrix):
        self.matrix = matrix
        self.norm = (matrix ** 2).sum()

    def tree_flatten(self):
        return (self.matrix,), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)

    def apply(self, x):
        return (self.matrix @ x) / self.norm
""",
    """
import jax

@jax.tree_util.register_pytree_node_class
class PackedAuxPyTree:
    def __init__(self, x, alpha=1.0, beta=0.0):
        self.x = x
        self.alpha = alpha
        self.beta = beta
        self._aux = (alpha, beta)

    def tree_flatten(self):
        return (self.x,), self._aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, *aux)

    def eval(self):
        return self.alpha * self.x + self.beta
""",
]
