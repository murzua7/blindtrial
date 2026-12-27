import ast
from typing import Any

DETECTOR_ID = "d09_digitize_right_endpoint_overflow"
TITLE = "np.digitize(right=False) paired with upper-endpoint-inclusive [1:] bin edges"
FAILURE_CLASS = "identity_violation"


def _is_int_one(node: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
        and node.value == 1
    )


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _is_right_inclusive_bin_edges(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Subscript):
        return None
    sl = node.slice
    if not isinstance(sl, ast.Slice):
        return None
    if not _is_int_one(sl.lower):
        return None
    if sl.upper is not None:
        return None
    if sl.step is not None and not _is_int_one(sl.step):
        return None

    call = node.value
    if not isinstance(call, ast.Call):
        return None
    cname = _call_name(call)
    if cname == "histogram_bin_edges":
        return "histogram_bin_edges(...)[1:]"
    if cname == "linspace":
        for kw in call.keywords:
            if (
                kw.arg == "endpoint"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is False
            ):
                return None
        return "linspace(...)[1:]"
    return None


def _is_digitize_right_false(call: ast.Call) -> tuple[bool, ast.AST | None]:
    if _call_name(call) != "digitize":
        return False, None
    for kw in call.keywords:
        if kw.arg == "right":
            if isinstance(kw.value, ast.Constant) and kw.value.value is False:
                continue
            return False, None
    if len(call.args) >= 3:
        r = call.args[2]
        if not (isinstance(r, ast.Constant) and r.value is False):
            return False, None
    bins_arg = None
    if len(call.args) >= 2:
        bins_arg = call.args[1]
    else:
        for kw in call.keywords:
            if kw.arg == "bins":
                bins_arg = kw.value
                break
    return True, bins_arg


def _build_parent_map(root: ast.AST) -> dict[ast.AST, ast.AST]:
    pmap: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(root):
        for child in ast.iter_child_nodes(node):
            pmap[child] = node
    return pmap


def _is_inline_clipped(call: ast.Call, parent_map: dict[ast.AST, ast.AST]) -> bool:
    cur: ast.AST | None = call
    for _ in range(3):
        parent = parent_map.get(cur) if cur is not None else None
        if parent is None:
            break
        if isinstance(parent, ast.Call) and _call_name(parent) in (
            "clip",
            "clamp",
            "minimum",
            "where",
        ):
            return True
        if isinstance(parent, ast.Attribute) and parent.attr in ("clip", "clamp"):
            return True
        cur = parent
    return False


def _has_clip_or_clamp_on_var(scope: ast.AST, var_name: str) -> bool:
    for node in ast.walk(scope):
        if isinstance(node, ast.Call):
            if _call_name(node) in ("clip", "clamp", "minimum", "where"):
                for n in ast.walk(node):
                    if isinstance(n, ast.Name) and n.id == var_name:
                        return True
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == var_name
        ):
            if isinstance(node.ctx, ast.Store):
                return True
    return False


def _mutates_or_reassigns_edge_var(
    scope: ast.AST, var_name: str, allow_one_assign: bool = False
) -> bool:
    assign_count = 0
    for node in ast.walk(scope):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == var_name
        ):
            if isinstance(node.ctx, ast.Store):
                return True
        if isinstance(node, ast.Name) and node.id == var_name and isinstance(node.ctx, ast.Store):
            assign_count += 1
    return assign_count > (1 if allow_one_assign else 0)


def _digitize_param_positions(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> dict[int, tuple[int, int, str]]:
    args = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    offset = 1 if args and args[0] in ("self", "cls") else 0
    param_idx = {name: i for i, name in enumerate(args[offset:])}
    parent_map = _build_parent_map(fn)
    hits: dict[int, tuple[int, int, str]] = {}
    clipped_calls: set[int] = set()
    for st in ast.walk(fn):
        if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call):
            ok, bins_arg = _is_digitize_right_false(st.value)
            if ok and isinstance(bins_arg, ast.Name) and bins_arg.id in param_idx:
                if _mutates_or_reassigns_edge_var(
                    fn, bins_arg.id, allow_one_assign=False
                ) or _is_inline_clipped(st.value, parent_map):
                    clipped_calls.add(id(st.value))
                    continue
                out_var = (
                    st.targets[0].id
                    if len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                    else None
                )
                if out_var and _has_clip_or_clamp_on_var(fn, out_var):
                    clipped_calls.add(id(st.value))
                    continue
                hits[param_idx[bins_arg.id]] = (st.value.lineno, st.value.col_offset, bins_arg.id)
    for st in ast.walk(fn):
        if isinstance(st, ast.Call) and id(st) not in clipped_calls:
            ok, bins_arg = _is_digitize_right_false(st)
            if ok and isinstance(bins_arg, ast.Name) and bins_arg.id in param_idx:
                if _mutates_or_reassigns_edge_var(
                    fn, bins_arg.id, allow_one_assign=False
                ) or _is_inline_clipped(st, parent_map):
                    continue
                if param_idx[bins_arg.id] not in hits:
                    hits[param_idx[bins_arg.id]] = (st.lineno, st.col_offset, bins_arg.id)
    return hits


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    if "digitize" not in source:
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def report(lineno: int, col: int, symbol: str, edge_desc: str, detail: str) -> None:
        if (lineno, col) in seen:
            return
        seen.add((lineno, col))
        findings.append(
            {
                "line": lineno,
                "col": col,
                "symbol": symbol,
                "confidence": "high",
                "message": (
                    f"Bin edges built via '{edge_desc}' retain the closed upper endpoint, "
                    f"which under np.digitize(..., right=False) maps values equal to the upper "
                    f"bound into an extra out-of-range bin index ({detail}); slice '[1:-1]' "
                    f"for interior cutpoints or pass 'right=True'."
                ),
            }
        )

    def scan_fn(
        fn: ast.AST,
        symbol: str,
        sibling_methods: dict[str, dict[int, tuple[int, int, str]]],
        module_funcs: dict[str, dict[int, tuple[int, int, str]]],
    ) -> None:
        parent_map = _build_parent_map(fn)
        bad_edge_vars: dict[str, str] = {}
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign):
                desc = _is_right_inclusive_bin_edges(node.value)
                if desc is not None:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and not _mutates_or_reassigns_edge_var(
                            fn, tgt.id, allow_one_assign=True
                        ):
                            bad_edge_vars[tgt.id] = desc
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                desc = _is_right_inclusive_bin_edges(node.value)
                if (
                    desc is not None
                    and isinstance(node.target, ast.Name)
                    and not _mutates_or_reassigns_edge_var(
                        fn, node.target.id, allow_one_assign=True
                    )
                ):
                    bad_edge_vars[node.target.id] = desc

        clipped_calls: set[int] = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                ok, bins_arg = _is_digitize_right_false(node.value)
                if ok and bins_arg is not None:
                    out_var = (
                        node.targets[0].id
                        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                        else None
                    )
                    if (out_var and _has_clip_or_clamp_on_var(fn, out_var)) or _is_inline_clipped(
                        node.value, parent_map
                    ):
                        clipped_calls.add(id(node.value))
                        continue
                    inline_desc = _is_right_inclusive_bin_edges(bins_arg)
                    if inline_desc is not None:
                        report(
                            node.value.lineno,
                            node.value.col_offset,
                            symbol,
                            inline_desc,
                            "direct call",
                        )
                    elif isinstance(bins_arg, ast.Name) and bins_arg.id in bad_edge_vars:
                        report(
                            node.value.lineno,
                            node.value.col_offset,
                            symbol,
                            bad_edge_vars[bins_arg.id],
                            f"variable '{bins_arg.id}'",
                        )

        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and id(node) not in clipped_calls:
                ok, bins_arg = _is_digitize_right_false(node)
                if ok and bins_arg is not None:
                    if _is_inline_clipped(node, parent_map):
                        continue
                    inline_desc = _is_right_inclusive_bin_edges(bins_arg)
                    if inline_desc is not None:
                        report(node.lineno, node.col_offset, symbol, inline_desc, "direct call")
                    elif isinstance(bins_arg, ast.Name) and bins_arg.id in bad_edge_vars:
                        report(
                            node.lineno,
                            node.col_offset,
                            symbol,
                            bad_edge_vars[bins_arg.id],
                            f"variable '{bins_arg.id}'",
                        )

        if bad_edge_vars:
            for node in ast.walk(fn):
                if not isinstance(node, ast.Call):
                    continue
                target_map = None
                target_sym = ""
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "self"
                    and node.func.attr in sibling_methods
                ):
                    target_map = sibling_methods[node.func.attr]
                    target_sym = f"{symbol.split('.')[0]}.{node.func.attr}"
                elif isinstance(node.func, ast.Name) and node.func.id in module_funcs:
                    target_map = module_funcs[node.func.id]
                    target_sym = node.func.id
                if target_map is None:
                    continue
                for pos, arg in enumerate(node.args):
                    if pos in target_map and isinstance(arg, ast.Name) and arg.id in bad_edge_vars:
                        dline, dcol, pname = target_map[pos]
                        report(
                            dline,
                            dcol,
                            target_sym,
                            bad_edge_vars[arg.id],
                            f"passed from {symbol} via '{arg.id}' -> '{pname}'",
                        )
                for kw in node.keywords:
                    if kw.arg and isinstance(kw.value, ast.Name) and kw.value.id in bad_edge_vars:
                        for dline, dcol, pname in target_map.values():
                            if pname == kw.arg:
                                report(
                                    dline,
                                    dcol,
                                    target_sym,
                                    bad_edge_vars[kw.value.id],
                                    f"passed from {symbol} via '{kw.value.id}' -> '{pname}'",
                                )

    module_funcs: dict[str, dict[int, tuple[int, int, str]]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pmap = _digitize_param_positions(node)
            if pmap:
                module_funcs[node.name] = pmap

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scan_fn(node, node.name, {}, module_funcs)
        elif isinstance(node, ast.ClassDef):
            methods = [
                m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            sib = {}
            for m in methods:
                pmap = _digitize_param_positions(m)
                if pmap:
                    sib[m.name] = pmap
            for m in methods:
                scan_fn(m, f"{node.name}.{m.name}", sib, module_funcs)

    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np

class CalibrationMetric:
    def compute_ece(self, probs, labels, bin_upper_bounds, num_bins):
        bin_indices = np.digitize(probs, bin_upper_bounds)
        counts = np.bincount(bin_indices, minlength=num_bins)
        return counts

    def update(self, probs, labels, num_bins=15):
        bin_upper_bounds = np.histogram_bin_edges([], bins=num_bins, range=(0.0, 1.0))[1:]
        return self.compute_ece(probs, labels, bin_upper_bounds, num_bins)
""",
    """
import numpy as np

def bin_probabilities(probs, num_bins=10):
    edges = np.linspace(0.0, 1.0, num_bins + 1)[1:]
    idx = np.digitize(probs, edges)
    return np.bincount(idx, minlength=num_bins)
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np

def bin_probabilities_interior(probs, num_bins=10):
    edges = np.histogram_bin_edges([], bins=num_bins, range=(0.0, 1.0))[1:-1]
    idx = np.digitize(probs, edges)
    return np.bincount(idx, minlength=num_bins)
""",
    """
import numpy as np

def bin_probabilities_right_true(probs, num_bins=10):
    edges = np.linspace(0.0, 1.0, num_bins + 1)[1:]
    idx = np.digitize(probs, edges, right=True)
    return np.bincount(idx, minlength=num_bins)
""",
    """
import numpy as np

def bin_probabilities_clipped(probs, num_bins=10):
    edges = np.linspace(0.0, 1.0, num_bins + 1)[1:]
    idx = np.digitize(probs, edges)
    idx = np.clip(idx, 0, num_bins - 1)
    return np.bincount(idx, minlength=num_bins)
""",
    """
import numpy as np

def bin_probabilities_patched_upper(probs, num_bins=10):
    edges = np.histogram_bin_edges([], bins=num_bins, range=(0.0, 1.0))[1:]
    edges[-1] = np.inf
    idx = np.digitize(probs, edges)
    return np.bincount(idx, minlength=num_bins)
""",
    """
import numpy as np

def bin_probabilities_inline_clip(probs, num_bins=10):
    edges = np.linspace(0.0, 1.0, num_bins + 1)[1:]
    idx = np.clip(np.digitize(probs, edges), 0, num_bins - 1)
    return np.bincount(idx, minlength=num_bins)
""",
    """
import numpy as np

def bin_probabilities_reassigned_edges(probs, num_bins=10):
    edges = np.linspace(0.0, 1.0, num_bins + 1)[1:]
    edges = edges[:-1]
    idx = np.digitize(probs, edges)
    return np.bincount(idx, minlength=num_bins)
""",
]
