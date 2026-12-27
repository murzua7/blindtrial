"""Zero-token pure-Python-stdlib static scientific bug detectors for BlindTrial.

Synthesized from Wild-200 confirmed silent scientific bugs, hardened by cold adversarial
auditors, and verified across 200 public repositories with zero third-party dependencies.
Default tier is ``"gold"`` (18 detectors, 100% Stage-4 novel precision);
``"clean"`` enables all 80 zero-Stage-4-false-positive detectors.
"""

from __future__ import annotations

import importlib
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GOLD_DETECTOR_IDS: tuple[str, ...] = (
    "d01_pearson_corr_sum_of_product_of_squares",
    "d01_variance_passed_as_normal_scale",
    "d02_fft_xcorr_roll_sign_mismatch",
    "d02_lag_corr_slice_mismatch",
    "d04_lp_norm_missing_abs",
    "d06_slice_bound_normalization",
    "d07_dropped_wrapper_parameter",
    "d07_unshifted_fft_onesided_tail_zero",
    "d08_causal_shift_global_fill_or_roll",
    "d09_pandas_pivot_unaligned_add",
    "d11_branch_mean_vs_unnormalized_cumsum",
    "d12_optimizer_inplace_grad_mutation",
    "d12_optimizer_none_grad_contract",
    "d13_unscoped_set_grad_enabled",
    "d16_sampled_sum_population_denom_mismatch",
    "d16_unraised_exception_statement",
    "d18_list_mutate_during_iteration",
    "d18_unique_count_as_value_range",
)

CLEAN_DETECTOR_IDS: tuple[str, ...] = (
    "d00_autograd_forward_relu_unmasked_backward",
    "d00_chan_welford_double_scaled_delta",
    "d00_complex_bilinear_component_mismatch",
    "d00_pytorch_layernorm_bessel_std",
    "d01_fft_enumerate_scatter_aliasing",
    "d01_pearson_corr_sum_of_product_of_squares",
    "d01_quantile_weight_inside_nonlinear_loss",
    "d01_smape_mape_denominator_invariant",
    "d01_variance_passed_as_normal_scale",
    "d02_fft_xcorr_roll_sign_mismatch",
    "d02_lag_corr_slice_mismatch",
    "d02_linalg_fallback_wrong_matrix",
    "d02_pandas_2d_slice_reduction_first_elem",
    "d03_discarded_arithmetic_expr",
    "d03_loop_dead_overwrite",
    "d03_scalar_sum_mean_noop",
    "d03_swapped_mean_sqrt_rmse",
    "d04_ar_shift_loss_mask_off_by_one",
    "d04_lp_norm_missing_abs",
    "d04_quantile_residual_sign_inversion",
    "d04_sliding_window_slice_before_append",
    "d04_unmasked_max_before_masked_exp_lse",
    "d06_dropped_arithmetic_continuation",
    "d06_preincrement_skips_index_zero",
    "d06_real_provenance_imag_access",
    "d06_slice_bound_normalization",
    "d06_weighted_variance_unweighted_bessel",
    "d07_cov_var_ddof_mismatch",
    "d07_double_identical_vmap",
    "d07_dropped_wrapper_parameter",
    "d07_unshifted_fft_onesided_tail_zero",
    "d08_boolean_argmin_guard_inversion",
    "d08_causal_shift_global_fill_or_roll",
    "d08_inplace_collective_wrong_target_or_unawaited",
    "d09_autograd_dropped_output_grad",
    "d09_digitize_right_endpoint_overflow",
    "d09_not_none_cross_attribute_assign",
    "d09_pandas_pivot_unaligned_add",
    "d09_pytree_flatten_dropped_init_param",
    "d10_batched_spectral_missing_unsqueeze",
    "d10_fft_roundtrip_uninverted_permute",
    "d10_set_len_multiset_equality",
    "d10_unclipped_bce_log_zero_nan",
    "d11_1d_transpose_outer_product",
    "d11_aliased_input_inplace_mutation",
    "d11_branch_mean_vs_unnormalized_cumsum",
    "d11_pandas_resample_sum_dead_ffill",
    "d11_unclamped_mom_variance_shrinkage",
    "d12_compact_kernel_untruncated",
    "d12_matrix_scalar_ridge_broadcast",
    "d12_optimizer_inplace_grad_mutation",
    "d12_optimizer_none_grad_contract",
    "d12_zero_denom_complement_mask",
    "d13_eigh_row_indexing",
    "d13_inplace_eps_on_state_tensor",
    "d13_masked_softmax_logsumexp_underflow",
    "d13_unit_sum_weights_mean",
    "d13_unscoped_set_grad_enabled",
    "d14_non_strict_nonneg_divisor",
    "d14_rankdata_int_truncation",
    "d14_sign_zero_guard_vanishes",
    "d14_single_if_cursor_advance",
    "d15_cov_var_ddof_mismatch",
    "d15_explicit_nan_comparison_swallow",
    "d15_so3_skew_axis_pi_singularity",
    "d15_split_view_inplace_mutation",
    "d16_inplace_div_before_float_cast",
    "d16_sampled_sum_population_denom_mismatch",
    "d16_unguarded_inverse_norm_weights",
    "d16_unraised_exception_statement",
    "d17_dropped_config_attr",
    "d17_rng_context_manager_leak",
    "d18_block_matrix_symbolic_asymmetry",
    "d18_hadamard_transpose_diag_trace",
    "d18_list_mutate_during_iteration",
    "d18_sparse_distance_setdiag_eliminate_zeros",
    "d18_unique_count_as_value_range",
    "d19_meshgrid_xy_interpn_mismatch",
    "d19_recursive_symmetry_kwarg_drop",
    "d19_signed_max_epsilon_guard",
)

_DETECTOR_MODULES: dict[str, str] = {did: did for did in CLEAN_DETECTOR_IDS}

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "build",
        "dist",
        "node_modules",
        ".eggs",
        ".mypy_cache",
    }
)
_TEST_PATH_RE = re.compile(
    r"(^|/)(tests?|testing|test_[^/]+|[^/]+_test\.py|benchmarks?|examples?|docs?|tutorials?)(/|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class StaticFinding:
    """Single static alert emitted by a zero-token scientific AST detector."""

    detector_id: str
    tier: str
    rel_path: str
    line: int
    col: int
    symbol: str
    confidence: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector_id": self.detector_id,
            "tier": self.tier,
            "rel_path": self.rel_path,
            "line": self.line,
            "col": self.col,
            "symbol": self.symbol,
            "confidence": self.confidence,
            "message": self.message,
        }


def list_detectors(tier: str = "gold") -> tuple[str, ...]:
    """Return detector identifiers for ``"gold"`` (18) or ``"clean"`` (80)."""
    if tier == "gold":
        return GOLD_DETECTOR_IDS
    if tier == "clean":
        return CLEAN_DETECTOR_IDS
    raise ValueError(f"Unknown static detector tier: {tier!r} (expected 'gold' or 'clean')")


def load_detector_module(detector_id: str) -> Any:
    """Import a detector rule module by canonical identifier."""
    mod_name = _DETECTOR_MODULES.get(detector_id)
    if mod_name is None:
        raise KeyError(f"Unknown detector_id: {detector_id!r}")
    return importlib.import_module(f"{__name__}.rules.{mod_name}")


def scan_source(
    source: str,
    rel_path: str = "<string>",
    *,
    tier: str = "gold",
    detector_ids: tuple[str, ...] | None = None,
) -> list[StaticFinding]:
    """Run zero-token static detectors on a single Python source string."""
    ids = detector_ids if detector_ids is not None else list_detectors(tier)
    gold_set = set(GOLD_DETECTOR_IDS)
    out: list[StaticFinding] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for did in ids:
            mod = load_detector_module(did)
            raw_hits = mod.detect(source, rel_path)
            tlabel = "gold" if did in gold_set else "clean"
            for item in raw_hits:
                out.append(
                    StaticFinding(
                        detector_id=did,
                        tier=tlabel,
                        rel_path=rel_path,
                        line=int(item.get("line", 0)),
                        col=int(item.get("col", 0)),
                        symbol=str(item.get("symbol", "")),
                        confidence=str(item.get("confidence", "medium")),
                        message=str(item.get("message", "")),
                    )
                )
    return out


def scan_repository(
    repo_dir: str | Path,
    *,
    tier: str = "gold",
    include_tests: bool = False,
    max_file_bytes: int = 512_000,
) -> list[StaticFinding]:
    """Scan all Python files in ``repo_dir`` at zero LLM token cost."""
    root = Path(repo_dir).resolve()
    ids = list_detectors(tier)
    mods = [(did, load_detector_module(did)) for did in ids]
    gold_set = set(GOLD_DETECTOR_IDS)
    findings: list[StaticFinding] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")
            )
            for fname in sorted(filenames):
                if not fname.endswith(".py"):
                    continue
                fpath = Path(dirpath) / fname
                if not fpath.is_file() or fpath.stat().st_size > max_file_bytes:
                    continue
                src = fpath.read_text(encoding="utf-8", errors="replace")
                rel = fpath.relative_to(root).as_posix()
                if not include_tests and _TEST_PATH_RE.search(rel):
                    continue
                for did, mod in mods:
                    tlabel = "gold" if did in gold_set else "clean"
                    for item in mod.detect(src, rel):
                        findings.append(
                            StaticFinding(
                                detector_id=did,
                                tier=tlabel,
                                rel_path=rel,
                                line=int(item.get("line", 0)),
                                col=int(item.get("col", 0)),
                                symbol=str(item.get("symbol", "")),
                                confidence=str(item.get("confidence", "medium")),
                                message=str(item.get("message", "")),
                            )
                        )
    return findings


__all__ = [
    "CLEAN_DETECTOR_IDS",
    "GOLD_DETECTOR_IDS",
    "StaticFinding",
    "list_detectors",
    "load_detector_module",
    "scan_repository",
    "scan_source",
]
