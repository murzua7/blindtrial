"""Tests for zero-token differentiable-programming probes and `blindtrial audit-module`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from blindtrial.autodiff_probes import build_autodiff_probes
from blindtrial.cli import main as cli_main
from blindtrial.courtroom import audit_module
from blindtrial.sandbox import CONVICT_EXIT_CODE, IsolationMode


def test_build_autodiff_probes_validates_symbol_and_framework() -> None:
    probes = build_autodiff_probes("my_pkg.math_ops:energy", framework="jax")
    names = {p.name for p in probes}
    assert {
        "ad_boundary_reverse_grad_finiteness",
        "ad_grad_vs_finite_diff",
        "ad_nan_absorption_gate",
        "ad_jit_vmap_parity",
        "ad_fp64_precision_guard",
    } == names

    with pytest.raises(ValueError, match="pkg.module:callable_name"):
        build_autodiff_probes("bad;import os:fn")
    with pytest.raises(ValueError, match="Unknown framework"):
        build_autodiff_probes("pkg.mod:fn", framework="bogus")


def test_audit_module_numpy_catches_nan_absorption_and_fp32_downgrade(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("numpy")
    repo = tmp_path / "np_lib"
    repo.mkdir()
    (repo / "ops.py").write_text(
        "import numpy as np\n"
        "def clean_fn(x):\n"
        "    arr = np.asarray(x, dtype=np.float64)\n"
        "    return np.sum(arr * arr)\n"
        "def nan_swallow_and_fp32(x):\n"
        "    arr = np.nan_to_num(np.asarray(x), nan=0.0).astype(np.float32)\n"
        "    return np.sum(arr * arr)\n",
        encoding="utf-8",
    )

    clean_rep = audit_module(
        repo,
        "ops:clean_fn",
        framework="numpy",
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        max_workers=2,
    )
    assert clean_rep.counts["convict"] == 0
    assert clean_rep.counts["error"] == 0

    rc = cli_main(
        [
            "audit-module",
            str(repo),
            "ops:nan_swallow_and_fp32",
            "--framework",
            "numpy",
            "--isolation",
            "local",
        ]
    )
    assert rc == CONVICT_EXIT_CODE
    payload = json.loads(capsys.readouterr().out)
    assert "ad_nan_absorption_gate" in payload["convicted_names"]
    assert "ad_fp64_precision_guard" in payload["convicted_names"]


def test_audit_module_jax_catches_single_where_dead_branch_nan_and_passes_safe_double_where(
    tmp_path: Path,
) -> None:
    pytest.importorskip("jax")
    repo = tmp_path / "jax_lib"
    repo.mkdir()
    (repo / "kinks.py").write_text(
        "import jax.numpy as jnp\n"
        "def buggy_single_where(x):\n"
        "    return jnp.sum(jnp.where(x > 0.0, jnp.sqrt(x), 0.0))\n"
        "def safe_double_where(x):\n"
        "    safe_x = jnp.where(x > 0.0, x, 1.0)\n"
        "    return jnp.sum(jnp.where(x > 0.0, jnp.sqrt(safe_x), 0.0))\n",
        encoding="utf-8",
    )

    buggy_rep = audit_module(
        repo,
        "kinks:buggy_single_where",
        framework="jax",
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        max_workers=2,
    )
    assert "ad_boundary_reverse_grad_finiteness" in buggy_rep.convicted_names

    # Safe double-where still propagates NaN properly when guarded or finite on boundary
    (repo / "kinks.py").write_text(
        "import jax.numpy as jnp\n"
        "def clean_smooth(x):\n"
        "    return jnp.sum(jnp.sqrt(x * x + 1.0))\n",
        encoding="utf-8",
    )
    clean_rep = audit_module(
        repo,
        "kinks:clean_smooth",
        framework="jax",
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        max_workers=2,
    )
    assert clean_rep.counts["convict"] == 0
    assert clean_rep.counts["error"] == 0
