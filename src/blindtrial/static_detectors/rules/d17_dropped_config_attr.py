"""Static detector for silently ignored configuration attributes in classes and subclasses."""

from __future__ import annotations

import ast
import re
from typing import Any

DETECTOR_ID = "d17_dropped_config_attr"
TITLE = "Silently Ignored Configuration Attribute Across Class Methods or Subclass Overrides"
FAILURE_CLASS = "symmetry_violation"

_CLAMP_OPS = {"clamp", "clamp_", "clip", "clip_"}
_EXTERNAL_CLIP_ATTR_RE = re.compile(
    r"^clip_(?:grad|gradient|norm|reward|action|obs|param|weight)",
    re.IGNORECASE,
)
_BUILTIN_SKIP = {
    "len",
    "range",
    "int",
    "float",
    "bool",
    "str",
    "list",
    "tuple",
    "dict",
    "set",
    "max",
    "min",
    "sum",
    "abs",
    "round",
    "isinstance",
    "issubclass",
    "getattr",
    "setattr",
    "hasattr",
    "print",
    "super",
    "zip",
    "enumerate",
    "map",
    "filter",
    "any",
    "all",
    "sorted",
    "reversed",
    "type",
    "object",
}


def _func_leaf(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _is_two_sided_clamp(call: ast.Call) -> bool:
    """Return True when clamp/clip specifies both lower and upper bounds (not a 1-sided eps floor)."""
    kw_names = {kw.arg for kw in call.keywords if kw.arg is not None}
    has_min_kw = bool(kw_names & {"min", "a_min"})
    has_max_kw = bool(kw_names & {"max", "a_max"})
    if has_min_kw and has_max_kw:
        return True
    is_method = isinstance(call.func, ast.Attribute) and not (
        isinstance(call.func.value, ast.Name)
        and call.func.value.id in ("torch", "np", "numpy", "jnp", "jax", "tf", "cp", "cupy", "F")
    )
    if is_method:
        if len(call.args) >= 2:
            return True
        if len(call.args) == 1 and has_max_kw:
            return True
    else:
        if len(call.args) >= 3:
            return True
        if len(call.args) == 2 and has_max_kw:
            return True
    return False


def _bool_clip_params(init_fn: ast.FunctionDef) -> set[str]:
    out: set[str] = set()
    args = init_fn.args
    pos = args.posonlyargs + args.args
    defaults = [None] * (len(pos) - len(args.defaults)) + list(args.defaults)
    for a, d in zip(pos, defaults, strict=False):
        lname = a.arg.lower()
        if "clip" in lname or "clamp" in lname:
            is_bool_def = isinstance(d, ast.Constant) and isinstance(d.value, bool)
            is_bool_ann = isinstance(a.annotation, ast.Name) and a.annotation.id == "bool"
            if is_bool_def or is_bool_ann:
                out.add(a.arg)
    for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=False):
        lname = a.arg.lower()
        if "clip" in lname or "clamp" in lname:
            is_bool_def = isinstance(d, ast.Constant) and isinstance(d.value, bool)
            is_bool_ann = isinstance(a.annotation, ast.Name) and a.annotation.id == "bool"
            if is_bool_def or is_bool_ann:
                out.add(a.arg)
    return out


def _self_attr_loads(node: ast.AST) -> set[str]:
    attrs: set[str] = set()
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Attribute)
            and isinstance(sub.value, ast.Name)
            and sub.value.id == "self"
            and isinstance(sub.ctx, ast.Load)
        ):
            attrs.add(sub.attr)
    return attrs


def _uses_dynamic_self_lookup(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and sub.func.id == "getattr"
        ):
            if sub.args and isinstance(sub.args[0], ast.Name) and sub.args[0].id == "self":
                return True
        if (
            isinstance(sub, ast.Attribute)
            and isinstance(sub.value, ast.Name)
            and sub.value.id == "self"
            and sub.attr == "__dict__"
        ):
            return True
    return False


def _collect_nulled_attrs(cls: ast.ClassDef) -> set[str]:
    nulled: set[str] = set()
    for item in cls.body:
        if (
            isinstance(item, ast.Assign)
            and isinstance(item.value, ast.Constant)
            and item.value.value is None
        ):
            for tgt in item.targets:
                if isinstance(tgt, ast.Name):
                    nulled.add(tgt.id)
        elif (
            isinstance(item, ast.AnnAssign)
            and isinstance(item.target, ast.Name)
            and isinstance(item.value, ast.Constant)
            and item.value.value is None
        ):
            nulled.add(item.target.id)
        elif isinstance(item, ast.FunctionDef) and item.name == "__init__":
            for sub in ast.walk(item):
                if (
                    isinstance(sub, ast.Assign)
                    and isinstance(sub.value, ast.Constant)
                    and sub.value.value is None
                ):
                    for tgt in sub.targets:
                        if (
                            isinstance(tgt, ast.Attribute)
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id == "self"
                        ):
                            nulled.add(tgt.attr)
                elif (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "self"
                    and sub.func.attr in ("register_parameter", "register_buffer")
                    and len(sub.args) >= 2
                    and isinstance(sub.args[0], ast.Constant)
                    and isinstance(sub.args[0].value, str)
                    and isinstance(sub.args[1], ast.Constant)
                    and sub.args[1].value is None
                ):
                    nulled.add(sub.args[0].value)
    return nulled


def _collect_helper_calls(
    fn: ast.FunctionDef, class_names: set[str]
) -> dict[str, list[tuple[ast.Call, dict[str, tuple[int | None, str | None]]]]]:
    out: dict[str, list[tuple[ast.Call, dict[str, tuple[int | None, str | None]]]]] = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if (
                fname in _BUILTIN_SKIP
                or fname.startswith("_")
                or not fname[0].islower()
                or fname in class_names
            ):
                continue
            attr_slots: dict[str, tuple[int | None, str | None]] = {}
            for idx, arg in enumerate(node.args):
                if (
                    isinstance(arg, ast.Attribute)
                    and isinstance(arg.value, ast.Name)
                    and arg.value.id == "self"
                ):
                    attr_slots[arg.attr] = (idx, None)
            for kw in node.keywords:
                if (
                    kw.arg is not None
                    and isinstance(kw.value, ast.Attribute)
                    and isinstance(kw.value.value, ast.Name)
                    and kw.value.value.id == "self"
                ):
                    attr_slots[kw.value.attr] = (None, kw.arg)
            out.setdefault(fname, []).append((node, attr_slots))
    return out


def _call_fills_slot(
    call: ast.Call, pos_idx: int | None, kw_name: str | None, fn_def_params: list[str] | None
) -> bool:
    if any(isinstance(a, ast.Starred) for a in call.args):
        return True
    if any(kw.arg is None for kw in call.keywords):
        return True
    kw_names = {kw.arg for kw in call.keywords if kw.arg is not None}
    if kw_name is not None:
        if kw_name in kw_names:
            return True
        if fn_def_params and kw_name in fn_def_params:
            idx = fn_def_params.index(kw_name)
            if len(call.args) > idx:
                return True
        return False
    if pos_idx is not None:
        if len(call.args) > pos_idx:
            return True
        if fn_def_params and pos_idx < len(fn_def_params):
            if fn_def_params[pos_idx] in kw_names:
                return True
        return False
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    findings: list[dict[str, Any]] = []

    classes: dict[str, ast.ClassDef] = {}
    helper_params: dict[str, list[str]] = {}
    all_class_names: set[str] = set()
    module_attr_loads: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            all_class_names.add(node.name)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            if not (isinstance(node.value, ast.Name) and node.value.id == "self"):
                module_attr_loads.add(node.attr)

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes[node.name] = node
        elif isinstance(node, ast.FunctionDef):
            helper_params[node.name] = [a.arg for a in node.args.posonlyargs + node.args.args]

    subclasses_by_base: dict[str, list[ast.ClassDef]] = {}
    for cls in classes.values():
        for base in cls.bases:
            if isinstance(base, ast.Name) and base.id in classes:
                subclasses_by_base.setdefault(base.id, []).append(cls)

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        init_fn = next(
            (m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == "__init__"), None
        )
        if init_fn is None:
            continue
        bool_params = _bool_clip_params(init_fn)
        if not bool_params:
            continue

        assigned_flags: dict[str, int] = {}
        for st in ast.walk(init_fn):
            rhs: ast.expr | None = None
            targets: list[ast.expr] = []
            if isinstance(st, ast.Assign):
                rhs = st.value
                targets = list(st.targets)
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                rhs = st.value
                targets = [st.target]
            if rhs is None:
                continue
            rhs_ok = False
            if isinstance(rhs, ast.Name) and rhs.id in bool_params:
                rhs_ok = True
            elif (
                isinstance(rhs, ast.Call)
                and isinstance(rhs.func, ast.Name)
                and rhs.func.id == "bool"
                and len(rhs.args) == 1
                and isinstance(rhs.args[0], ast.Name)
                and rhs.args[0].id in bool_params
            ):
                rhs_ok = True
            if rhs_ok:
                for tgt in targets:
                    if (
                        isinstance(tgt, ast.Attribute)
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == "self"
                    ):
                        if not _EXTERNAL_CLIP_ATTR_RE.match(tgt.attr):
                            assigned_flags[tgt.attr] = int(getattr(st, "lineno", 0))
        if not assigned_flags:
            continue

        other_methods = [
            m
            for m in node.body
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name != "__init__"
        ]
        if not other_methods:
            continue

        read_attrs: set[str] = set(_self_attr_loads(init_fn)) | module_attr_loads
        dyn_lookup = _uses_dynamic_self_lookup(init_fn)
        clamp_lines: list[tuple[int, int, str]] = []
        for m in other_methods:
            read_attrs.update(_self_attr_loads(m))
            if _uses_dynamic_self_lookup(m):
                dyn_lookup = True
            for sub in ast.walk(m):
                if (
                    isinstance(sub, ast.Call)
                    and _func_leaf(sub) in _CLAMP_OPS
                    and _is_two_sided_clamp(sub)
                ):
                    clamp_lines.append((sub.lineno, sub.col_offset, f"{node.name}.{m.name}"))
        for sub_cls in subclasses_by_base.get(node.name, []):
            read_attrs.update(_self_attr_loads(sub_cls))
            if _uses_dynamic_self_lookup(sub_cls):
                dyn_lookup = True

        if dyn_lookup or not clamp_lines:
            continue

        for attr, init_ln in assigned_flags.items():
            if attr not in read_attrs:
                cln, ccol, mqual = clamp_lines[0]
                findings.append(
                    {
                        "line": cln,
                        "col": ccol,
                        "symbol": mqual,
                        "confidence": "high",
                        "message": (
                            f"Class '{node.name}' stores boolean flag 'self.{attr}' at line {init_ln} "
                            f"but never reads it, while '{mqual}' unconditionally calls two-sided clamp/clip; "
                            f"setting {attr}=False silently has no effect."
                        ),
                    }
                )

    for cname, cnode in classes.items():
        sub_fwd = next(
            (m for m in cnode.body if isinstance(m, ast.FunctionDef) and m.name == "forward"), None
        )
        if sub_fwd is None:
            continue
        sub_all_loads = _self_attr_loads(sub_fwd)
        if _uses_dynamic_self_lookup(sub_fwd):
            continue
        sub_helpers = _collect_helper_calls(sub_fwd, all_class_names)
        if not sub_helpers:
            continue
        sub_nulled = _collect_nulled_attrs(cnode)

        for base in cnode.bases:
            if not (isinstance(base, ast.Name) and base.id in classes):
                continue
            base_cls = classes[base.id]
            base_fwd = next(
                (
                    m
                    for m in base_cls.body
                    if isinstance(m, ast.FunctionDef) and m.name == "forward"
                ),
                None,
            )
            if base_fwd is None:
                continue
            base_helpers = _collect_helper_calls(base_fwd, all_class_names)

            for fn_name in sorted(set(base_helpers) & set(sub_helpers)):
                call_slot_dicts = [slots for _, slots in base_helpers[fn_name]]
                common_attrs = (
                    set.intersection(*(set(d.keys()) for d in call_slot_dicts))
                    if call_slot_dicts
                    else set()
                )
                base_slots: dict[str, tuple[int | None, str | None]] = {
                    k: call_slot_dicts[0][k] for k in common_attrs
                }
                fn_params = helper_params.get(fn_name)

                for sub_call, sub_slots in sub_helpers[fn_name]:
                    dropped_attrs: list[str] = []
                    for attr, (pos_idx, kw_name) in base_slots.items():
                        if attr in sub_slots or attr in sub_all_loads or attr in sub_nulled:
                            continue
                        if _call_fills_slot(sub_call, pos_idx, kw_name, fn_params):
                            continue
                        dropped_attrs.append(attr)

                    if dropped_attrs:
                        findings.append(
                            {
                                "line": sub_call.lineno,
                                "col": sub_call.col_offset,
                                "symbol": f"{cname}.forward",
                                "confidence": "high",
                                "message": (
                                    f"Subclass '{cname}.forward' calls '{fn_name}(...)' without forwarding "
                                    f"inherited attribute(s) {sorted(set(dropped_attrs))} passed by "
                                    f"base class '{base_cls.name}.forward', breaking base/subclass parity."
                                ),
                            }
                        )

    return findings


SELF_TEST_POSITIVES = [
    """
class DiffusionModel:
    def __init__(self, model, clip_sample_denoised=True):
        self.model = model
        self.clip_sample_denoised = clip_sample_denoised

    def p_mean_variance(self, x, t):
        x_start = self.model(x, t)
        x_start.clamp_(-1.0, 1.0)
        return x_start
""",
    """
def linear(x, weight, bias=None, scale_fmt=None):
    return x

class Linear:
    scale_fmt = None
    def __init__(self, w, b=None):
        self.weight = w
        self.bias = b
    def forward(self, x):
        return linear(x, self.weight, self.bias, self.scale_fmt)

class ParallelLinear(Linear):
    def forward(self, x):
        return linear(x, self.weight, self.bias)
""",
    """
def linear(x, weight, bias=None, scale_fmt=None):
    return x

class BaseLinear:
    scale_fmt = "ue8m0"
    def forward(self, x):
        return linear(x, self.weight, self.bias, scale_fmt=self.scale_fmt)

class RowLinear(BaseLinear):
    def forward(self, x):
        y = linear(x, self.weight)
        if self.bias is not None:
            y = y + self.bias
        return y
""",
]

SELF_TEST_NEGATIVES = [
    """
class DiffusionModelSafe:
    def __init__(self, model, clip_sample_denoised=True):
        self.model = model
        self.clip_sample_denoised = clip_sample_denoised

    def p_mean_variance(self, x, t):
        x_start = self.model(x, t)
        if self.clip_sample_denoised:
            x_start.clamp_(-1.0, 1.0)
        return x_start
""",
    """
def linear(x, weight, bias=None, scale_fmt=None):
    return x

class BaseLinear:
    scale_fmt = None
    def forward(self, x):
        return linear(x, self.weight, self.bias, self.scale_fmt)

class ParallelLinearSafe(BaseLinear):
    def forward(self, x):
        y = linear(x, self.weight, scale_fmt=self.scale_fmt)
        if self.bias is not None:
            y = y + self.bias
        return y
""",
    """
def linear(x, weight, bias=None, scale_fmt=None):
    return x

class BaseLinear:
    scale_fmt = None
    def forward(self, x):
        return linear(x, self.weight, self.bias, self.scale_fmt)

class CustomFmtLinear(BaseLinear):
    def forward(self, x):
        fmt = "fp8"
        return linear(x, self.weight, self.bias, fmt)
""",
    """
class ConfigOnly:
    def __init__(self, clip_grad=True):
        self.clip_grad = clip_grad
""",
    """
class TrainerFlagWithEpsFloor:
    def __init__(self, clip_grad=True):
        self.clip_grad = clip_grad

    def forward(self, x):
        return x.clamp(min=1e-7).log()
""",
    """
class ModelOutput:
    def __init__(self, x, aux=None):
        self.x = x
        self.aux = aux

class BaseModel:
    def forward(self, x):
        return ModelOutput(x, self.aux)

class SlimModel(BaseModel):
    def forward(self, x):
        return ModelOutput(x)
""",
    """
def linear(x, weight, bias=None):
    return x

class BaseLin:
    def forward(self, x):
        return linear(x, self.weight, self.bias)

class NoBiasLin(BaseLin):
    def __init__(self):
        self.bias = None
    def forward(self, x):
        return linear(x, self.weight)
""",
]
