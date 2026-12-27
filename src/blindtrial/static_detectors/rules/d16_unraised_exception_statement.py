"""Static detector for unraised exception instantiations used as bare statements."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID: str = "d16_unraised_exception_statement"
TITLE: str = "Unraised Exception Instantiation Silently Bypassing Validation"
FAILURE_CLASS: str = "silent_validation_bypass"

_BUILTIN_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "ArithmeticError",
        "AssertionError",
        "AttributeError",
        "AxisError",
        "BaseException",
        "BaseExceptionGroup",
        "BlockingIOError",
        "BrokenPipeError",
        "BufferError",
        "ChildProcessError",
        "ConnectionAbortedError",
        "ConnectionError",
        "ConnectionRefusedError",
        "ConnectionResetError",
        "EOFError",
        "EnvironmentError",
        "Exception",
        "ExceptionGroup",
        "FileExistsError",
        "FileNotFoundError",
        "FloatingPointError",
        "ImportError",
        "IndentationError",
        "IndexError",
        "InterruptedError",
        "IOError",
        "IsADirectoryError",
        "KeyError",
        "LinAlgError",
        "LookupError",
        "MemoryError",
        "ModuleNotFoundError",
        "NameError",
        "NotADirectoryError",
        "NotImplementedError",
        "OSError",
        "OverflowError",
        "PermissionError",
        "ProcessLookupError",
        "RecursionError",
        "ReferenceError",
        "RuntimeError",
        "StopAsyncIteration",
        "StopIteration",
        "SyntaxError",
        "SystemError",
        "TabError",
        "TimeoutError",
        "TypeError",
        "UnboundLocalError",
        "UnicodeDecodeError",
        "UnicodeEncodeError",
        "UnicodeError",
        "UnicodeTranslateError",
        "ValueError",
        "ZeroDivisionError",
    }
)

_RAISES_CTX_NAMES: frozenset[str] = frozenset(
    {
        "raises",
        "raises_match",
        "assertRaises",
        "assertRaisesRegex",
        "assertRaisesRegexp",
        "assert_raises",
        "assert_raises_regex",
        "assert_raises_regexp",
    }
)

_VERB_PREFIXES: tuple[str, ...] = (
    "Assert",
    "Calc",
    "Catch",
    "Check",
    "Clear",
    "Compute",
    "Display",
    "Emit",
    "Estimate",
    "Eval",
    "Format",
    "Get",
    "Handle",
    "Ignore",
    "Log",
    "Measure",
    "Plot",
    "Print",
    "Raise",
    "Record",
    "Render",
    "Report",
    "Reset",
    "Send",
    "Set",
    "Show",
    "Test",
    "Warn",
    "Write",
)

_METRIC_SUFFIXES: tuple[str, ...] = (
    "AbsoluteError",
    "ApproximationError",
    "CalibrationError",
    "EstimationError",
    "ForecastError",
    "GeneralizationError",
    "LogError",
    "MeanError",
    "PercentageError",
    "PredictionError",
    "QuantizationError",
    "ReconstructionError",
    "RelativeError",
    "ResidualError",
    "RootError",
    "RoundingError",
    "SamplingError",
    "SquaredError",
    "StandardError",
    "ToleranceError",
    "TruncationError",
)


def _is_raises_context(with_node: ast.With | ast.AsyncWith) -> bool:
    for item in with_node.items:
        ctx = item.context_expr
        if isinstance(ctx, ast.Call):
            fn = ctx.func
            name = (
                fn.attr
                if isinstance(fn, ast.Attribute)
                else (fn.id if isinstance(fn, ast.Name) else "")
            )
            if name in _RAISES_CTX_NAMES:
                return True
    return False


def _collect_local_symbols(
    tree: ast.AST,
) -> tuple[set[str], set[str], set[str]]:
    class_bases: dict[str, list[str]] = {}
    local_funcs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            bases: list[str] = []
            for base in node.bases:
                bname = (
                    base.id
                    if isinstance(base, ast.Name)
                    else (base.attr if isinstance(base, ast.Attribute) else "")
                )
                if bname:
                    bases.append(bname)
            class_bases[node.name] = bases
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            local_funcs.add(node.name)

    local_exc_classes: set[str] = set()
    changed = True
    while changed:
        changed = False
        for cname, bases in class_bases.items():
            if cname in local_exc_classes:
                continue
            if any(
                b in _BUILTIN_EXCEPTIONS
                or b in local_exc_classes
                or b.endswith(("Error", "Exception"))
                for b in bases
            ):
                local_exc_classes.add(cname)
                changed = True

    local_non_exc_classes = set(class_bases.keys()) - local_exc_classes
    return local_exc_classes, local_non_exc_classes, local_funcs


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    local_exc_classes, local_non_exc_classes, local_funcs = _collect_local_symbols(tree)
    findings: list[dict[str, Any]] = []

    def _visit(node: ast.AST, scope: str, in_raises_ctx: bool) -> None:
        if isinstance(node, ast.ClassDef):
            next_scope = f"{scope}.{node.name}" if scope != "<module>" else node.name
            for child in node.body:
                _visit(child, next_scope, in_raises_ctx)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            next_scope = f"{scope}.{node.name}" if scope != "<module>" else node.name
            for child in node.body:
                _visit(child, next_scope, False)
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            raises_here = in_raises_ctx or _is_raises_context(node)
            for child in node.body:
                _visit(child, scope, raises_here)
            return

        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            if in_raises_ctx:
                return
            func = node.value.func
            if isinstance(func, ast.Name):
                name = func.id
                is_attr = False
            elif isinstance(func, ast.Attribute):
                if isinstance(func.value, ast.Name) and func.value.id in (
                    "self",
                    "cls",
                ):
                    return
                name = func.attr
                is_attr = True
            else:
                return

            if name in _BUILTIN_EXCEPTIONS or (not is_attr and name in local_exc_classes):
                findings.append(
                    {
                        "line": node.lineno,
                        "col": node.col_offset,
                        "symbol": scope,
                        "confidence": "high",
                        "message": (
                            f"Exception `{name}(...)` is instantiated as a bare "
                            "statement without `raise`, silently discarding the "
                            "error and bypassing validation."
                        ),
                    }
                )
                return

            if (
                len(name) > 5
                and name[0].isupper()
                and name.endswith(("Error", "Exception"))
                and not name.startswith(_VERB_PREFIXES)
                and not name.endswith(_METRIC_SUFFIXES)
                and name not in local_funcs
                and (is_attr or name not in local_non_exc_classes)
            ):
                findings.append(
                    {
                        "line": node.lineno,
                        "col": node.col_offset,
                        "symbol": scope,
                        "confidence": "medium",
                        "message": (
                            f"Likely exception `{name}(...)` is instantiated as a "
                            "bare statement without `raise`, silently discarding it."
                        ),
                    }
                )
                return

        for ch_node in ast.iter_child_nodes(node):
            _visit(ch_node, scope, in_raises_ctx)

    _visit(tree, "<module>", False)
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
def fit(x, exclude_edges=None):
    if exclude_edges is not None:
        if isinstance(exclude_edges, tuple):
            edges = exclude_edges
        else:
            ValueError("exclude_edges must be a tuple of pairs")
    return x
""",
    """
class ConvergenceError(RuntimeError):
    pass

def solve(tol):
    if tol <= 0:
        ConvergenceError("tol must be positive")
    return tol
""",
    """
def check_schedule(steps):
    if not isinstance(steps, (list, float, int)):
        TypeError("invalid schedule type")
    return steps
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
def fit(x, exclude_edges=None):
    if exclude_edges is not None and not isinstance(exclude_edges, tuple):
        raise ValueError("exclude_edges must be a tuple of pairs")
    return x
""",
    """
def make_error(msg):
    err = ValueError(msg)
    return err
""",
    """
def test_bad_metric_config(self):
    with self.assertRaisesRegex(ValueError, "invalid"):
        WindowedMeanSquaredError(multioutput="bad")
""",
    """
def log_problem(logger, msg):
    logger.error(msg)
    return ValueError(msg)
""",
    """
class ConvergenceError(RuntimeError):
    pass

def test_exc_ctor():
    with assert_raises(TypeError):
        ConvergenceError(unexpected_kw=1)
""",
]
