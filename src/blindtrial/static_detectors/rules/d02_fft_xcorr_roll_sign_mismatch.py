import ast
from typing import Any

DETECTOR_ID = "d02_fft_xcorr_roll_sign_mismatch"
TITLE = "FFT Cross-Correlation Lag Sign Inverted Relative to Circular Shift / Gather Alignment"
FAILURE_CLASS = "formula_or_lag"

_FFT_FUNCS = {"fft", "rfft", "fftn", "rfftn"}
_IFFT_FUNCS = {"ifft", "irfft", "ifftn", "irfftn"}
_CONJ_FUNCS = {"conj", "conjugate"}
_ARRAY_NS = {"torch", "np", "numpy", "jnp", "jax", "tf"}
_REDUCTION_FUNCS = {
    "mean",
    "sum",
    "squeeze",
    "unsqueeze",
    "permute",
    "transpose",
    "contiguous",
    "reshape",
    "view",
    "float",
    "double",
}


def _callee_tail(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<expr>"


def _is_module_call(call: ast.Call) -> bool:
    if isinstance(call.func, ast.Name):
        return True
    if isinstance(call.func, ast.Attribute):
        cur: ast.AST = call.func.value
        while isinstance(cur, ast.Attribute):
            cur = cur.value
        if isinstance(cur, ast.Name) and cur.id in _ARRAY_NS:
            return True
    return False


def _root_ident(node: ast.AST) -> str | None:
    cur = node
    while True:
        if isinstance(cur, ast.Name):
            return cur.id
        if isinstance(cur, ast.Attribute):
            cur = cur.value
            continue
        if isinstance(cur, ast.Subscript):
            cur = cur.value
            continue
        if isinstance(cur, ast.Call):
            if isinstance(cur.func, ast.Attribute) and cur.func.attr in (
                _REDUCTION_FUNCS | {"repeat", "expand", "clone", "detach", "to", "copy"}
            ):
                cur = cur.func.value
                continue
            if cur.args and _callee_tail(cur.func) in _REDUCTION_FUNCS:
                cur = cur.args[0]
                continue
        break
    return None


def _names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _extract_conj_arg(node: ast.AST) -> ast.AST | None:
    if isinstance(node, ast.Call):
        tail = _callee_tail(node.func)
        if tail in _CONJ_FUNCS:
            if node.args:
                return node.args[0]
            if isinstance(node.func, ast.Attribute):
                return node.func.value
    return None


def _shift_sign(expr: ast.AST, lag_vars: set[str]) -> int | None:
    if isinstance(expr, ast.Name):
        return +1 if expr.id in lag_vars else None
    if isinstance(expr, ast.Subscript):
        return _shift_sign(expr.value, lag_vars)
    if isinstance(expr, ast.UnaryOp):
        inner = _shift_sign(expr.operand, lag_vars)
        if inner is None:
            return None
        if isinstance(expr.op, ast.UAdd):
            return inner
        if isinstance(expr.op, ast.USub):
            return -inner
        return None
    if isinstance(expr, ast.Call):
        tail = _callee_tail(expr.func)
        if tail in {"int", "float", "long"} and expr.args:
            return _shift_sign(expr.args[0], lag_vars)
        if (
            tail in {"item", "int", "long"}
            and isinstance(expr.func, ast.Attribute)
            and not expr.args
        ):
            return _shift_sign(expr.func.value, lag_vars)
        return None
    if isinstance(expr, ast.BinOp):
        if isinstance(expr.op, ast.Mod):
            return _shift_sign(expr.left, lag_vars)
        l_has = bool(_names_in(expr.left) & lag_vars)
        r_has = bool(_names_in(expr.right) & lag_vars)
        if isinstance(expr.op, ast.Sub) and r_has and not l_has:
            rs = _shift_sign(expr.right, lag_vars)
            return -rs if rs is not None else None
        if isinstance(expr.op, ast.Sub) and l_has and not r_has:
            return _shift_sign(expr.left, lag_vars)
        if isinstance(expr.op, ast.Add):
            if l_has and not r_has:
                return _shift_sign(expr.left, lag_vars)
            if r_has and not l_has:
                return _shift_sign(expr.right, lag_vars)
    return None


def _is_flipped_expr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _callee_tail(sub.func) in {
            "flip",
            "fliplr",
            "flipud",
            "reversed",
        }:
            return True
        if (
            isinstance(sub, ast.Slice)
            and isinstance(sub.step, ast.UnaryOp)
            and isinstance(sub.step.op, ast.USub)
        ):
            return True
    return False


def _analyze_fft_xcorr_in_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[dict[str, Any]]:
    fft_source: dict[str, str] = {}
    xcorr_prod: dict[str, tuple[str, str]] = {}
    corr_vars: dict[str, tuple[str, str]] = {}

    def _resolve_fft_arg(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Name) and expr.id in fft_source:
            return fft_source[expr.id]
        if isinstance(expr, ast.Call) and _callee_tail(expr.func) in _FFT_FUNCS and expr.args:
            return _root_ident(expr.args[0])
        return None

    def _match_conj_prod(expr: ast.AST) -> tuple[str, str] | None:
        if not (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult)):
            return None
        c_right = _extract_conj_arg(expr.right)
        if c_right is not None:
            ref_s = _resolve_fft_arg(expr.left)
            lag_s = _resolve_fft_arg(c_right)
            if ref_s and lag_s and ref_s != lag_s:
                return (ref_s, lag_s)
        c_left = _extract_conj_arg(expr.left)
        if c_left is not None:
            ref_s = _resolve_fft_arg(expr.right)
            lag_s = _resolve_fft_arg(c_left)
            if ref_s and lag_s and ref_s != lag_s:
                return (ref_s, lag_s)
        return None


    for sub_n in ast.walk(fn):
        if (
            isinstance(sub_n, ast.Assign)
            and len(sub_n.targets) == 1
            and isinstance(sub_n.targets[0], ast.Name)
        ):
            tgt = sub_n.targets[0].id
            val = sub_n.value
            if isinstance(val, ast.Call) and _callee_tail(val.func) in _FFT_FUNCS and val.args:
                root = _root_ident(val.args[0])
                if root:
                    fft_source[tgt] = root
            prod = _match_conj_prod(val)
            if prod is not None:
                xcorr_prod[tgt] = prod
            if isinstance(val, ast.Call) and _callee_tail(val.func) in _IFFT_FUNCS and val.args:
                arg0 = val.args[0]
                pair = (
                    xcorr_prod[arg0.id]
                    if isinstance(arg0, ast.Name) and arg0.id in xcorr_prod
                    else _match_conj_prod(arg0)
                )
                if pair is not None:
                    corr_vars[tgt] = pair

    return [{"corr_var": k, "ref_sig": v[0], "lag_sig": v[1]} for k, v in corr_vars.items()]


def _extract_gather_sign(node: ast.AST, arange_vars: set[str], lag_vars: set[str]) -> int | None:
    cur = node
    if isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Mod):
        cur = cur.left
    if isinstance(cur, ast.BinOp) and isinstance(cur.op, (ast.Add, ast.Sub)):
        lnames = _names_in(cur.left)
        rnames = _names_in(cur.right)
        if (lnames & arange_vars) and (rnames & lag_vars):
            return +1 if isinstance(cur.op, ast.Add) else -1
        if isinstance(cur.op, ast.Add) and (rnames & arange_vars) and (lnames & lag_vars):
            return +1
    return None


def _check_shift_alignment(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    corr_var: str,
    ref_sig: str | None,
    aligned_vars: set[str],
    findings: list[dict[str, Any]],
    seen: set[tuple[int, int]],
) -> None:
    corr_derived: set[str] = {corr_var}
    lag_vars: set[str] = set()
    negated_lag_vars: set[str] = set()
    arange_vars: set[str] = set()
    gather_idx_sign: dict[str, int] = {}
    alias_to_aligned: set[str] = set(aligned_vars)

    assigns = [sub for sub in ast.walk(fn) if isinstance(sub, ast.Assign)]
    for sub in assigns:
        if len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
            if (_names_in(sub.value) & corr_derived) and _is_flipped_expr(sub.value):
                return

    for _ in range(2):
        for sub in assigns:
            val = sub.value
            if len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                tname = sub.targets[0].id
                r = _root_ident(val)
                if r in alias_to_aligned:
                    alias_to_aligned.add(tname)
                if any(
                    isinstance(c, ast.Call) and _callee_tail(c.func) in {"arange", "range"}
                    for c in ast.walk(val)
                ):
                    arange_vars.add(tname)
                if _names_in(val) & corr_derived:
                    if isinstance(val, ast.Call) and _callee_tail(val.func) in _REDUCTION_FUNCS:
                        corr_derived.add(tname)
                if isinstance(val, ast.Subscript) and isinstance(val.value, ast.Call):
                    if _callee_tail(val.value.func) == "topk" and (
                        _names_in(val.value) & corr_derived
                    ):
                        if isinstance(val.slice, ast.Constant) and val.slice.value == 1:
                            lag_vars.add(tname)
                if isinstance(val, ast.Call) and _callee_tail(val.func) in {"argmax", "argsort"}:
                    if _names_in(val) & corr_derived:
                        lag_vars.add(tname)
                if tname in lag_vars and _shift_sign(val, {tname}) == -1:
                    negated_lag_vars.add(tname)
                gs = _extract_gather_sign(val, arange_vars, lag_vars - negated_lag_vars)
                if gs is not None:
                    gather_idx_sign[tname] = gs
            elif len(sub.targets) == 1 and isinstance(sub.targets[0], (ast.Tuple, ast.List)):
                elts = sub.targets[0].elts
                if len(elts) == 2 and isinstance(elts[1], ast.Name):
                    if isinstance(val, ast.Call) and _callee_tail(val.func) == "topk":
                        if _names_in(val) & corr_derived:
                            lag_vars.add(elts[1].id)

    active_lags = lag_vars - negated_lag_vars
    if not active_lags:
        return


    for sub_n in ast.walk(fn):
        if not isinstance(sub_n, ast.Call):
            continue
        tail = _callee_tail(sub_n.func)

        if tail == "roll":
            if _is_module_call(sub_n):
                if not sub_n.args:
                    continue
                target_arg = sub_n.args[0]
                shift_arg = sub_n.args[1] if len(sub_n.args) >= 2 else None
            elif isinstance(sub_n.func, ast.Attribute):
                target_arg = sub_n.func.value
                shift_arg = sub_n.args[0] if len(sub_n.args) >= 1 else None
            else:
                continue
            if shift_arg is None:
                for kw in sub_n.keywords:
                    if kw.arg in {"shift", "shifts"}:
                        shift_arg = kw.value
                        break
            if shift_arg is None:
                continue
            sign = _shift_sign(shift_arg, active_lags)
            if sign is None:
                continue
            target_root = _root_ident(target_arg)
            if target_root is None:
                continue
            is_ref = ref_sig is not None and target_root == ref_sig
            is_aligned = (target_root in alias_to_aligned) or (
                ref_sig is not None and target_root != ref_sig
            )
            if not is_ref and not is_aligned:
                continue
            if is_aligned and not is_ref and sign == -1:
                key = (sub_n.lineno, sub_n.col_offset)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        {
                            "line": sub_n.lineno,
                            "col": sub_n.col_offset,
                            "symbol": fn.name,
                            "confidence": "high",
                            "message": (
                                f"`roll(..., {_safe_unparse(shift_arg)})` shifts negatively against lag "
                                f"from `irfft(fft(ref) * conj(fft(lag)))`, computing V[(t + tau) mod L] instead "
                                f"of V[(t - tau) mod L]. Use positive shift or conjugate the first FFT operand."
                            ),
                        }
                    )
            elif is_ref and sign == +1:
                key = (sub_n.lineno, sub_n.col_offset)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        {
                            "line": sub_n.lineno,
                            "col": sub_n.col_offset,
                            "symbol": fn.name,
                            "confidence": "high",
                            "message": (
                                f"`roll({target_root}, +{_safe_unparse(shift_arg)})` shifts the unconjugated "
                                f"reference signal positively against lag from `irfft(fft({ref_sig}) * conj(fft(lag)))`; "
                                f"use negative shift to align `{ref_sig}` to the conjugated signal."
                            ),
                        }
                    )

        if tail == "gather":
            if _is_module_call(sub_n):
                if not sub_n.args:
                    continue
                target_arg = sub_n.args[0]
                idx_arg = sub_n.args[2] if len(sub_n.args) >= 3 else None
            elif isinstance(sub_n.func, ast.Attribute):
                target_arg = sub_n.func.value
                idx_arg = sub_n.args[1] if len(sub_n.args) >= 2 else None
            else:
                continue
            for kw in sub_n.keywords:
                if kw.arg == "index":
                    idx_arg = kw.value
            if idx_arg is None:
                continue
            g_sign = None
            if isinstance(idx_arg, ast.Name) and idx_arg.id in gather_idx_sign:
                g_sign = gather_idx_sign[idx_arg.id]
            else:
                g_sign = _extract_gather_sign(idx_arg, arange_vars, active_lags)
            if g_sign is None:
                continue
            target_root = _root_ident(target_arg)
            if target_root is None:
                continue
            is_ref = ref_sig is not None and target_root == ref_sig
            is_aligned = (target_root in alias_to_aligned) or (
                ref_sig is not None and target_root != ref_sig
            )
            if is_aligned and not is_ref and g_sign == +1:
                key = (sub_n.lineno, sub_n.col_offset)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        {
                            "line": sub_n.lineno,
                            "col": sub_n.col_offset,
                            "symbol": fn.name,
                            "confidence": "high",
                            "message": (
                                "`gather(..., index=init_index + lag)` gathers V[t + tau] against lag from "
                                "`irfft(fft(ref) * conj(fft(lag)))`, which peaks at V[t - tau]. "
                                "Gather at `(init_index - lag) % L` or conjugate the first FFT operand."
                            ),
                        }
                    )


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    call_tails = {_callee_tail(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    if not ((call_tails & _IFFT_FUNCS) and (call_tails & _CONJ_FUNCS)):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for rec in _analyze_fft_xcorr_in_fn(stmt):
                _check_shift_alignment(
                    stmt, rec["corr_var"], rec["ref_sig"], {rec["lag_sig"]}, findings, seen
                )

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {
            m.name: m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for m in methods.values():
            recs = _analyze_fft_xcorr_in_fn(m)
            for rec in recs:
                cvar = rec["corr_var"]
                ref_s = rec["ref_sig"]
                lag_s = rec["lag_sig"]
                _check_shift_alignment(m, cvar, ref_s, {lag_s}, findings, seen)
                for call in ast.walk(m):
                    if not isinstance(call, ast.Call):
                        continue
                    if not (
                        isinstance(call.func, ast.Attribute)
                        and isinstance(call.func.value, ast.Name)
                        and call.func.value.id == "self"
                        and call.func.attr in methods
                    ):
                        continue
                    helper = methods[call.func.attr]
                    h_params = [a.arg for a in helper.args.args]
                    if h_params and h_params[0] == "self":
                        h_params = h_params[1:]
                    corr_param = None
                    aligned_params: set[str] = set()
                    ref_param = None
                    for idx, arg in enumerate(call.args):
                        if idx >= len(h_params):
                            break
                        if isinstance(arg, ast.Name) and arg.id == cvar:
                            corr_param = h_params[idx]
                        else:
                            r = _root_ident(arg)
                            if r == ref_s:
                                ref_param = h_params[idx]
                            elif r is not None:
                                aligned_params.add(h_params[idx])
                    for kw in call.keywords:
                        if kw.arg is None:
                            continue
                        if isinstance(kw.value, ast.Name) and kw.value.id == cvar:
                            corr_param = kw.arg
                        else:
                            r = _root_ident(kw.value)
                            if r == ref_s:
                                ref_param = kw.arg
                            elif r is not None:
                                aligned_params.add(kw.arg)
                    if corr_param is not None:
                        _check_shift_alignment(
                            helper, corr_param, ref_param, aligned_params, findings, seen
                        )

    return findings


SELF_TEST_POSITIVES = [
    """import torch

def align_signal(ref, sig):
    L = ref.shape[-1]
    r_fft = torch.fft.rfft(ref, dim=-1)
    s_fft = torch.fft.rfft(sig, dim=-1)
    corr = torch.fft.irfft(r_fft * torch.conj(s_fft), n=L, dim=-1)
    lag = torch.argmax(corr, dim=-1)
    return torch.roll(sig, -int(lag), dims=-1)
""",
    """import torch

class DelayAttention:
    def aggregate(self, values, corr):
        L = values.shape[-1]
        init_index = torch.arange(L)
        weights, delay = torch.topk(corr, 2, dim=-1)
        tmp_values = values.repeat(1, 2)
        tmp_delay = init_index + delay[:, 0]
        return torch.gather(tmp_values, dim=-1, index=tmp_delay)

    def forward(self, queries, keys, values):
        L = queries.shape[-1]
        q_fft = torch.fft.rfft(queries, dim=-1)
        k_fft = torch.fft.rfft(keys, dim=-1)
        corr = torch.fft.irfft(q_fft * torch.conj(k_fft), n=L, dim=-1)
        return self.aggregate(values, corr)
""",
]

SELF_TEST_NEGATIVES = [
    """import torch

def align_signal_fixed(ref, sig):
    L = ref.shape[-1]
    r_fft = torch.fft.rfft(ref, dim=-1)
    s_fft = torch.fft.rfft(sig, dim=-1)
    corr = torch.fft.irfft(r_fft * torch.conj(s_fft), n=L, dim=-1)
    lag = torch.argmax(corr, dim=-1)
    return torch.roll(sig, int(lag), dims=-1)
""",
    """import torch

def align_signal_conj_first(ref, sig):
    L = ref.shape[-1]
    r_fft = torch.fft.rfft(ref, dim=-1)
    s_fft = torch.fft.rfft(sig, dim=-1)
    corr = torch.fft.irfft(torch.conj(r_fft) * s_fft, n=L, dim=-1)
    lag = torch.argmax(corr, dim=-1)
    return torch.roll(sig, -int(lag), dims=-1)
""",
    """import torch

def align_ref_to_sig(ref, sig):
    L = ref.shape[-1]
    r_fft = torch.fft.rfft(ref, dim=-1)
    s_fft = torch.fft.rfft(sig, dim=-1)
    corr = torch.fft.irfft(r_fft * torch.conj(s_fft), n=L, dim=-1)
    lag = torch.argmax(corr, dim=-1)
    return torch.roll(ref, -int(lag), dims=-1)
""",
    """import torch

def align_ref_to_sig_wrapped_neg(ref, sig):
    L = ref.shape[-1]
    r_fft = torch.fft.rfft(ref, dim=-1)
    s_fft = torch.fft.rfft(sig, dim=-1)
    corr = torch.fft.irfft(r_fft * torch.conj(s_fft), n=L, dim=-1)
    lag = torch.argmax(corr, dim=-1)
    return torch.roll(ref, int(-lag), dims=-1)
""",
]
