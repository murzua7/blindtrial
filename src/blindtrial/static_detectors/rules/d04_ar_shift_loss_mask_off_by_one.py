from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID: str = "d04_ar_shift_loss_mask_off_by_one"
TITLE: str = "Autoregressive next-token loss/log-prob mask sliced with [:-1] instead of [1:]"
FAILURE_CLASS: str = "formula_or_lag"

_INPUT_TENSOR_NAMES = frozenset(
    {
        "inp",
        "input",
        "inputs",
        "src",
        "source",
        "q",
        "k",
        "v",
        "query",
        "queries",
        "key",
        "keys",
        "value",
        "values",
        "attn",
        "embed",
        "embeds",
        "embedding",
        "embeddings",
        "hidden",
        "state",
        "states",
        "feat",
        "feats",
        "features",
        "tokens",
        "ids",
        "input_ids",
        "x",
    }
)
_TARGET_TENSOR_TOKENS = (
    "log_prob",
    "logprob",
    "logp",
    "loss",
    "nll",
    "ce",
    "target",
    "tgt",
    "reward",
    "adv",
)
_LOSS_FN_TOKENS = (
    "loss",
    "mean",
    "sum",
    "log",
    "nll",
    "dpo",
    "ppo",
    "rl",
    "reward",
    "kl",
    "prob",
    "masked",
)


def _strip_ctx(node: ast.AST) -> str:
    return (
        ast.dump(node, include_attributes=False)
        .replace(", ctx=Load()", "")
        .replace(", ctx=Store()", "")
        .replace("ctx=Load()", "")
        .replace("ctx=Store()", "")
    )


def _const_num(node: ast.AST) -> float | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _const_num(node.operand)
        return -v if v is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_num(node.operand)
    return None


def _expr_uses_name(node: ast.AST, name: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(node))


def _walk_without_nested(node: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return out


def _parse_seq_slice(node: ast.AST) -> tuple[str, str, int] | None:
    if not isinstance(node, ast.Subscript):
        return None
    sl = node.slice
    dims = sl.elts if isinstance(sl, ast.Tuple) else [sl]
    found: tuple[str, int] | None = None
    for idx, d in enumerate(dims):
        if isinstance(d, ast.Slice):
            lo = _const_num(d.lower) if d.lower is not None else None
            hi = _const_num(d.upper) if d.upper is not None else None
            st = _const_num(d.step) if d.step is not None else None
            if st is not None and st != 1:
                continue
            if d.lower is None and hi == -1:
                found = ("drop_last", idx)
            elif lo == 1 and d.upper is None:
                found = ("drop_first", idx)
    if found is None:
        return None
    return _strip_ctx(node.value), found[0], found[1]


def _is_mask_applied_to(node: ast.AST, target_vars: set[str], mask_var: str) -> bool:
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in target_vars
    ):
        if _expr_uses_name(node.slice, mask_var):
            return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if (
            isinstance(node.left, ast.Name)
            and node.left.id in target_vars
            and _expr_uses_name(node.right, mask_var)
        ) or (
            isinstance(node.right, ast.Name)
            and node.right.id in target_vars
            and _expr_uses_name(node.left, mask_var)
        ):
            return True
    if isinstance(node, ast.Call):
        fn = node.func
        fname = (
            fn.id
            if isinstance(fn, ast.Name)
            else (fn.attr if isinstance(fn, ast.Attribute) else "")
        )
        if isinstance(fn, ast.Attribute) and fname in {
            "masked_fill",
            "masked_fill_",
            "masked_select",
        }:
            if (
                isinstance(fn.value, ast.Name)
                and fn.value.id in target_vars
                and any(_expr_uses_name(a, mask_var) for a in node.args)
            ):
                return True
        if fname in {"where", "masked_mean", "masked_loss", "masked_sum", "masked_select"} or (
            "masked" in fname.lower() and "mask" in mask_var.lower()
        ):
            all_args = list(node.args) + [kw.value for kw in node.keywords]
            has_tgt = any(isinstance(a, ast.Name) and a.id in target_vars for a in all_args)
            has_msk = any(_expr_uses_name(a, mask_var) for a in all_args)
            if has_tgt and has_msk:
                return True
    return False


def _module_has_ar_split(tree: ast.AST) -> bool:
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        dl: set[tuple[str, int]] = set()
        df: set[tuple[str, int]] = set()
        for n in _walk_without_nested(fn):
            ps = _parse_seq_slice(n)
            if ps:
                (dl if ps[1] == "drop_last" else df).add((ps[0], ps[2]))
        if dl & df:
            return True
    return False


def _is_len_plus_one_check(test: ast.AST, mask_name: str, tensor_name: str) -> bool:
    def is_shape_sub(n: ast.AST, varname: str) -> bool:
        return (
            isinstance(n, ast.Subscript)
            and isinstance(n.value, ast.Attribute)
            and n.value.attr == "shape"
            and isinstance(n.value.value, ast.Name)
            and n.value.value.id == varname
        )

    for cmp_node in ast.walk(test):
        if (
            not isinstance(cmp_node, ast.Compare)
            or len(cmp_node.ops) != 1
            or not isinstance(cmp_node.ops[0], ast.Eq)
        ):
            continue
        left, right = cmp_node.left, cmp_node.comparators[0]
        for a, b in [(left, right), (right, left)]:
            if (
                is_shape_sub(a, mask_name)
                and isinstance(b, ast.BinOp)
                and isinstance(b.op, ast.Add)
            ):
                if (is_shape_sub(b.left, tensor_name) and _const_num(b.right) == 1) or (
                    is_shape_sub(b.right, tensor_name) and _const_num(b.left) == 1
                ):
                    return True
            if (
                is_shape_sub(b, tensor_name)
                and isinstance(a, ast.BinOp)
                and isinstance(a.op, ast.Sub)
            ):
                if is_shape_sub(a.left, mask_name) and _const_num(a.right) == 1:
                    return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    seen_locs: set[tuple[int, int]] = set()
    mod_has_ar = _module_has_ar_split(tree)

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        fn_nodes = _walk_without_nested(fn)

        inp_vars: dict[str, tuple[str, int]] = {}
        tgt_vars: dict[str, tuple[str, int]] = {}
        for stmt in fn_nodes:
            if isinstance(stmt, ast.Assign):
                pairs: list[tuple[ast.AST, ast.AST]] = []
                if (
                    len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Tuple)
                    and isinstance(stmt.value, ast.Tuple)
                    and len(stmt.targets[0].elts) == len(stmt.value.elts)
                ):
                    pairs = list(zip(stmt.targets[0].elts, stmt.value.elts, strict=False))
                elif len(stmt.targets) == 1:
                    pairs = [(stmt.targets[0], stmt.value)]
                for t, v in pairs:
                    if isinstance(t, ast.Name):
                        ps = _parse_seq_slice(v)
                        if ps:
                            (inp_vars if ps[1] == "drop_last" else tgt_vars)[t.id] = (ps[0], ps[2])

        ar_targets: set[str] = set()
        ar_bases: set[str] = set()
        for iv, (ib, iax) in inp_vars.items():
            for tv, (tb, tax) in tgt_vars.items():
                if ib == tb and iax == tax and iv != tv:
                    ar_targets.add(tv)
                    ar_bases.add(ib)

        if ar_targets:
            loss_vars: set[str] = set()
            mask_drop_last: dict[str, ast.stmt] = {}
            mask_has_drop_first: set[str] = set()
            for stmt in fn_nodes:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                ):
                    vname = stmt.targets[0].id
                    if any(_expr_uses_name(stmt.value, tv) for tv in ar_targets):
                        fn_str = ""
                        if isinstance(stmt.value, ast.Call):
                            f = stmt.value.func
                            fn_str = (
                                f.attr
                                if isinstance(f, ast.Attribute)
                                else (f.id if isinstance(f, ast.Name) else "")
                            ).lower()
                        if any(
                            k in vname.lower()
                            for k in (
                                "loss",
                                "err",
                                "nll",
                                "log_prob",
                                "logp",
                                "ce",
                                "mse",
                                "mae",
                                "kl",
                            )
                        ) or any(
                            k in fn_str
                            for k in ("loss", "mse", "cross_entropy", "nll", "l1", "huber")
                        ):
                            loss_vars.add(vname)
                    ps = _parse_seq_slice(stmt.value)
                    if (
                        ps
                        and ps[1] == "drop_last"
                        and ("mask" in vname.lower() or "mask" in ps[0].lower())
                        and ps[0] not in ar_bases
                    ):
                        mask_drop_last[vname] = stmt
                    if "mask" in vname.lower() and any(
                        (_ps := _parse_seq_slice(n)) is not None and _ps[1] == "drop_first"
                        for n in ast.walk(stmt.value)
                    ):
                        mask_has_drop_first.add(vname)

            for mvar, mstmt in mask_drop_last.items():
                if mvar in mask_has_drop_first:
                    continue
                for node in fn_nodes:
                    if getattr(node, "lineno", 0) > mstmt.lineno and _is_mask_applied_to(
                        node, loss_vars, mvar
                    ):
                        loc = (mstmt.lineno, mstmt.col_offset)
                        if loc not in seen_locs:
                            seen_locs.add(loc)
                            findings.append(
                                {
                                    "line": mstmt.lineno,
                                    "col": mstmt.col_offset,
                                    "symbol": fn.name,
                                    "confidence": "high",
                                    "message": (
                                        f"Autoregressive loss mask '{mvar}' is sliced with [:-1] (input-aligned) "
                                        f"instead of [1:] (target-aligned) and applied to target loss at line {int(getattr(node, "lineno", 0))}, "
                                        f"leaking trailing padding targets or shifting masked positions by one token."
                                    ),
                                }
                            )
                        break

        params = [a.arg for a in fn.args.args + fn.args.posonlyargs + fn.args.kwonlyargs]
        fn_lower = fn.name.lower()
        for stmt in fn_nodes:
            if not isinstance(stmt, ast.If):
                continue
            for p_m in params:
                if "mask" not in p_m.lower():
                    continue
                for p_t in params:
                    if p_t == p_m or not _is_len_plus_one_check(stmt.test, p_m, p_t):
                        continue
                    pt_lower = p_t.lower()
                    is_explicit_target = any(k in pt_lower for k in _TARGET_TENSOR_TOKENS)
                    is_ar_loss_helper = (
                        mod_has_ar
                        and pt_lower not in _INPUT_TENSOR_NAMES
                        and any(k in fn_lower for k in _LOSS_FN_TOKENS)
                    )
                    if not (is_explicit_target or is_ar_loss_helper):
                        continue
                    has_dl: ast.stmt | None = None
                    has_df = False
                    for b in stmt.body:
                        if (
                            isinstance(b, ast.Assign)
                            and len(b.targets) == 1
                            and isinstance(b.targets[0], ast.Name)
                            and b.targets[0].id == p_m
                        ):
                            ps = _parse_seq_slice(b.value)
                            if (
                                ps
                                and ps[0] == _strip_ctx(ast.Name(id=p_m))
                                and ps[1] == "drop_last"
                            ):
                                has_dl = b
                            if any(
                                (_ps := _parse_seq_slice(n)) is not None and _ps[1] == "drop_first"
                                for n in ast.walk(b.value)
                            ):
                                has_df = True
                    if has_dl is not None and not has_df:
                        if any(
                            getattr(n, "lineno", 0) > has_dl.lineno
                            and _is_mask_applied_to(n, {p_t}, p_m)
                            for n in fn_nodes
                        ):
                            loc = (has_dl.lineno, has_dl.col_offset)
                            if loc not in seen_locs:
                                seen_locs.add(loc)
                                findings.append(
                                    {
                                        "line": has_dl.lineno,
                                        "col": has_dl.col_offset,
                                        "symbol": fn.name,
                                        "confidence": "high",
                                        "message": (
                                            f"Length-(N+1) sequence mask '{p_m}' is sliced with [:-1] instead of [1:] "
                                            f"before masking next-token tensor '{p_t}', shifting the mask left by one token."
                                        ),
                                    }
                                )

    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
def ar_loss(net, loss_fn, x, mask):
    inp, target = x[:, :-1], x[:, 1:]
    if mask.shape[1] == x.shape[1]:
        mask = mask[:, :-1]
    out = net(inp, mask=mask)
    loss = loss_fn(out, target)
    return loss[mask].mean()
""",
    """
def masked_mean(log_probs, mask):
    if mask.shape[-1] == log_probs.shape[-1] + 1:
        mask = mask[:, :-1]
    log_probs = log_probs.masked_fill(~mask, 0.0)
    return log_probs.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1e-5)
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
def ar_loss_fixed(net, loss_fn, x, mask):
    inp, target = x[:, :-1], x[:, 1:]
    inp_mask = mask[:, :-1]
    loss_mask = mask[:, 1:]
    out = net(inp, mask=inp_mask)
    loss = loss_fn(out, target)
    return loss[loss_mask].mean()
""",
    """
def masked_mean_fixed(log_probs, mask):
    if mask.shape[-1] == log_probs.shape[-1] + 1:
        mask = mask[:, 1:]
    log_probs = log_probs.masked_fill(~mask, 0.0)
    return log_probs.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1e-5)
""",
    """
def ar_loss_both_valid_mask(net, loss_fn, x, mask):
    inp, target = x[:, :-1], x[:, 1:]
    loss_mask = mask[:, :-1] & mask[:, 1:]
    out = net(inp, mask=mask[:, :-1])
    loss = loss_fn(out, target)
    return loss[loss_mask].mean()
""",
    """
def ar_attention_mask_only(net, loss_fn, x, mask):
    inp, target = x[:, :-1], x[:, 1:]
    mask = mask[:, :-1]
    out = net(inp, mask=mask)
    loss = loss_fn(out, target)
    return loss.mean()
""",
    """
def ar_split_elsewhere(x):
    return x[:, :-1], x[:, 1:]

def mask_encoder_inputs(inp, mask):
    if mask.shape[1] == inp.shape[1] + 1:
        mask = mask[:, :-1]
    return inp.masked_fill(~mask, 0.0)
""",
]
