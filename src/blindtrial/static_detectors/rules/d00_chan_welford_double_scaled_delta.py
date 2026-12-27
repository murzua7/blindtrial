"""Detect Chan/Welford streaming variance updates that double-scale delta by the batch fraction."""

import ast
from typing import Any

DETECTOR_ID = "d00_chan_welford_double_scaled_delta"
TITLE = "Double-Scaled Mean Delta in Chan/Welford Streaming Variance Update"
FAILURE_CLASS = "formula_or_lag"


def _is_division_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in ("div", "div_", "true_divide", "divide"):
            return True
    return False


def _expr_contains_var(node: ast.AST, var: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == var for n in ast.walk(node))


def _expr_has_diff(node: ast.AST) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub):
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr in ("sub", "sub_", "subtract"):
                return True
    return False


def _expr_multiplies_by(node: ast.AST, frac_var: str) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            if _expr_contains_var(n.left, frac_var) or _expr_contains_var(n.right, frac_var):
                return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr in ("mul", "mul_", "multiply"):
                if any(_expr_contains_var(a, frac_var) for a in n.args):
                    return True
    return False


def _is_neg_number(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
        and node.operand.value > 0
    ):
        return True
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value < 0
    ):
        return True
    return False


def _var_in_numerator_only(node: ast.AST, var: str) -> bool:
    found_num = False
    found_den = False

    def visit(n: ast.AST, in_den: bool) -> None:
        nonlocal found_num, found_den
        if isinstance(n, ast.Name) and n.id == var:
            if in_den:
                found_den = True
            else:
                found_num = True
            return
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            visit(n.left, in_den)
            visit(n.right, not in_den)
            return
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) and _is_neg_number(n.right):
            visit(n.left, not in_den)
            return
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr in ("div", "div_", "true_divide", "divide"):
                visit(n.func.value, in_den)
                for a in n.args:
                    visit(a, not in_den)
                return
            if n.func.attr in ("reciprocal", "reciprocal_", "inv"):
                if n.args:
                    for a in n.args:
                        visit(a, not in_den)
                else:
                    visit(n.func.value, not in_den)
                return
            if n.func.attr in ("pow", "pow_") and n.args and _is_neg_number(n.args[0]):
                visit(n.func.value, not in_den)
                return
        for child in ast.iter_child_nodes(n):
            visit(child, in_den)

    visit(node, False)
    return found_num and not found_den


def _is_two_const(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value == 2
    )


def _is_squared_var(node: ast.AST, var: str) -> bool:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        if isinstance(node.left, ast.Name) and node.left.id == var and _is_two_const(node.right):
            return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if (
            isinstance(node.left, ast.Name)
            and isinstance(node.right, ast.Name)
            and node.left.id == var
            and node.right.id == var
        ):
            return True
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("pow", "pow_"):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == var:
                if node.args and _is_two_const(node.args[0]):
                    return True
            if (
                len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == var
                and _is_two_const(node.args[1])
            ):
                return True
        if isinstance(node.func, ast.Attribute) and node.func.attr == "square":
            if node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == var:
                return True
            if (
                not node.args
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == var
            ):
                return True
        if isinstance(node.func, ast.Name) and node.func.id == "square":
            if node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == var:
                return True
    return False


def _find_double_scaled_square(node: ast.AST, delta_var: str, frac_var: str) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
            if any(
                _is_squared_var(c, delta_var) for c in ast.walk(sub.left)
            ) and _var_in_numerator_only(sub.right, frac_var):
                return True
            if any(
                _is_squared_var(c, delta_var) for c in ast.walk(sub.right)
            ) and _var_in_numerator_only(sub.left, frac_var):
                return True
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr in ("mul", "mul_", "multiply")
        ):
            if any(_is_squared_var(c, delta_var) for c in ast.walk(sub.func.value)):
                if any(_var_in_numerator_only(a, frac_var) for a in sub.args):
                    return True
            if any(
                any(_is_squared_var(c, delta_var) for c in ast.walk(a)) for a in sub.args
            ) and _var_in_numerator_only(sub.func.value, frac_var):
                return True
            if len(sub.args) >= 2:
                a0, a1 = sub.args[0], sub.args[1]
                if any(
                    _is_squared_var(c, delta_var) for c in ast.walk(a0)
                ) and _var_in_numerator_only(a1, frac_var):
                    return True
                if any(
                    _is_squared_var(c, delta_var) for c in ast.walk(a1)
                ) and _var_in_numerator_only(a0, frac_var):
                    return True
    return False


def _simple_target_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return None


def _extract_accumulation(stmt: ast.stmt) -> tuple[str | None, ast.AST] | None:
    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add):
        return _simple_target_key(stmt.target), stmt.value
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value
        if isinstance(call.func, ast.Attribute) and call.func.attr in ("add_", "add"):
            if call.args:
                return _simple_target_key(call.func.value), call.args[0]
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        if isinstance(stmt.value, ast.BinOp) and isinstance(stmt.value.op, ast.Add):
            tkey = _simple_target_key(stmt.targets[0])
            if tkey is not None:
                if _simple_target_key(stmt.value.left) == tkey:
                    return tkey, stmt.value.right
                if _simple_target_key(stmt.value.right) == tkey:
                    return tkey, stmt.value.left
    return None


def _is_bare_or_signed_var(node: ast.AST, var: str) -> bool:
    while isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        node = node.operand
    return isinstance(node, ast.Name) and node.id == var


def _invalidate_var(
    name: str,
    frac_vars: set[str],
    diff_vars: set[str],
    scaled_deltas: dict[str, str],
    linear_updated_targets: dict[str, set[str]],
) -> None:
    scaled_deltas.pop(name, None)
    linear_updated_targets.pop(name, None)
    for k in [dk for dk, fv in scaled_deltas.items() if fv == name]:
        scaled_deltas.pop(k, None)
        linear_updated_targets.pop(k, None)
    diff_vars.discard(name)
    frac_vars.discard(name)


def _analyze_block(
    stmts: list[ast.stmt],
    fn_name: str,
    frac_vars: set[str],
    diff_vars: set[str],
    scaled_deltas: dict[str, str],
    linear_updated_targets: dict[str, set[str]],
    findings: list[dict[str, Any]],
) -> None:
    for stmt in stmts:
        acc = _extract_accumulation(stmt)
        if scaled_deltas and acc is not None:
            acc_target, acc_rhs = acc
            for d_var, f_var in list(scaled_deltas.items()):
                if _is_bare_or_signed_var(acc_rhs, d_var):
                    linear_updated_targets.setdefault(d_var, set()).add(acc_target or "<unknown>")
                elif _find_double_scaled_square(acc_rhs, d_var, f_var):
                    prev_targets = linear_updated_targets.get(d_var, set())
                    if prev_targets and (
                        acc_target is None or any(t != acc_target for t in prev_targets)
                    ):
                        findings.append(
                            {
                                "line": stmt.lineno,
                                "col": stmt.col_offset,
                                "symbol": fn_name,
                                "confidence": "high",
                                "message": (
                                    f"Streaming second-moment update squares '{d_var}' (already pre-scaled by "
                                    f"fraction '{f_var}') and multiplies by '{f_var}' again, introducing an "
                                    f"extraneous '{f_var}**2' factor in Chan/Welford variance accumulation."
                                ),
                            }
                        )

        assign_target: str | None = None
        assign_val: ast.AST | None = None
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            assign_target = stmt.targets[0].id
            assign_val = stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.value is not None
        ):
            assign_target = stmt.target.id
            assign_val = stmt.value

        if assign_target is not None and assign_val is not None:
            name = assign_target
            val = assign_val
            for k in [dk for dk, fv in scaled_deltas.items() if fv == name]:
                scaled_deltas.pop(k, None)
                linear_updated_targets.pop(k, None)
            if _is_division_expr(val):
                frac_vars.add(name)
                scaled_deltas.pop(name, None)
                linear_updated_targets.pop(name, None)
                diff_vars.discard(name)
            else:
                matched_f = None
                if frac_vars and _expr_has_diff(val):
                    for f in frac_vars:
                        if _expr_multiplies_by(val, f) and _var_in_numerator_only(val, f):
                            matched_f = f
                            break
                elif (
                    frac_vars and diff_vars and any(_expr_contains_var(val, dv) for dv in diff_vars)
                ):
                    for f in frac_vars:
                        if _expr_multiplies_by(val, f) and _var_in_numerator_only(val, f):
                            matched_f = f
                            break
                if matched_f is not None:
                    scaled_deltas[name] = matched_f
                    linear_updated_targets.pop(name, None)
                    diff_vars.discard(name)
                elif _expr_has_diff(val):
                    diff_vars.add(name)
                    scaled_deltas.pop(name, None)
                    linear_updated_targets.pop(name, None)
                else:
                    _invalidate_var(
                        name, frac_vars, diff_vars, scaled_deltas, linear_updated_targets
                    )
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            if isinstance(stmt.op, ast.Mult) and name in diff_vars:
                for f in frac_vars:
                    if _var_in_numerator_only(stmt.value, f):
                        scaled_deltas[name] = f
                        linear_updated_targets.pop(name, None)
                        diff_vars.discard(name)
                        break
            else:
                for k in [dk for dk, fv in scaled_deltas.items() if fv == name]:
                    scaled_deltas.pop(k, None)
                    linear_updated_targets.pop(k, None)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "mul_"
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id in diff_vars
            ):
                for f in frac_vars:
                    if any(_var_in_numerator_only(a, f) for a in call.args):
                        scaled_deltas[call.func.value.id] = f
                        linear_updated_targets.pop(call.func.value.id, None)
                        diff_vars.discard(call.func.value.id)
                        break

        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if isinstance(sub, list) and sub:
                    _analyze_block(
                        sub,
                        fn_name,
                        set(frac_vars),
                        set(diff_vars),
                        dict(scaled_deltas),
                        {k: set(v) for k, v in linear_updated_targets.items()},
                        findings,
                    )


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []

    findings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                continue
            _analyze_block(node.body, node.name, set(), set(), {}, {}, findings)
    return findings


SELF_TEST_POSITIVES = [
    """
def add_batch(self, a):
    batch_count = a.shape[0]
    batch_mean = a.sum(0) / batch_count
    centered = a - batch_mean
    oldcount = self.count
    self.count += batch_count
    new_frac = float(batch_count) / self.count
    delta = batch_mean.sub_(self._mean).mul_(new_frac)
    self._mean.add_(delta)
    self.v_cmom2.add_(centered.pow(2).sum(0))
    self.v_cmom2.add_(delta.pow_(2).mul_(new_frac * oldcount))
""",
    """
def merge_stats(self, batch_mean, batch_m2, batch_n):
    old_n = self.n
    self.n += batch_n
    frac = batch_n / self.n
    delta = (batch_mean - self.mean) * frac
    self.mean += delta
    self.m2 += batch_m2 + (delta ** 2) * (frac * old_n)
""",
    """
def update_np(self, batch_mean, batch_n):
    old_n = self.n
    self.n += batch_n
    w = batch_n / self.n
    delta = batch_mean - self.mean
    delta *= w
    self.mean = self.mean + delta
    self.m2 = self.m2 + np.square(delta) * w * old_n
""",
]

SELF_TEST_NEGATIVES = [
    """
def add_batch_fixed(self, a):
    batch_count = a.shape[0]
    batch_mean = a.sum(0) / batch_count
    centered = a - batch_mean
    oldcount = self.count
    self.count += batch_count
    new_frac = float(batch_count) / self.count
    raw_delta = batch_mean - self._mean
    self._mean.add_(raw_delta * new_frac)
    self.v_cmom2.add_(centered.pow(2).sum(0))
    self.v_cmom2.add_(raw_delta.pow(2).mul_(new_frac * oldcount))
""",
    """
def add_batch_fixed_product(self, batch_mean, batch_m2, batch_n):
    old_n = self.n
    self.n += batch_n
    frac = batch_n / self.n
    raw_delta = batch_mean - self.mean
    delta = raw_delta * frac
    self.mean += delta
    self.m2 += batch_m2 + raw_delta * delta * old_n
""",
    """
def add_batch_fixed_divide(self, batch_mean, batch_m2, batch_n):
    old_n = self.n
    self.n += batch_n
    frac = batch_n / self.n
    delta = (batch_mean - self.mean) * frac
    self.mean += delta
    self.m2 += batch_m2 + (delta ** 2) * (old_n / frac)
""",
    """
def welford_single(self, x):
    self.n += 1
    delta = x - self.mean
    self.mean += delta / self.n
    delta2 = x - self.mean
    self.m2 += delta * delta2
""",
    """
def finite_diff_energy(self, y1, y0, a, b, n):
    h = (b - a) / n
    slope = (y1 - y0) * h
    self.energy += slope ** 2 * h
""",
    """
def inverted_frac_reassigned(self, batch_mean, batch_m2, batch_n):
    old_n = self.n
    self.n += batch_n
    frac = batch_n / self.n
    delta = (batch_mean - self.mean) * frac
    self.mean += delta
    frac = 1.0 / frac
    self.m2 += batch_m2 + (delta ** 2) * (old_n * frac)
""",
]
