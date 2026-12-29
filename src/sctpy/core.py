from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from typing import Literal

import numpy as np
from scipy import sparse

from ._corrected import (
    _compact_buffers,
    _row_model,
    corrected_csr_block,
    corrected_depth_bins,
    zero_preserving_rows,
)
from ._fit import (
    FitMethod,
    GeneFit,
    ThetaPostprocess,
    fit_cox_reid_offset,
    fit_cox_reid_offset_batch,
    fit_nb_offset,
    local_median_dispersion_trend,
    offset_intercept,
    theta_moment_ratio_mask,
)
from ._matrix import (
    CountMatrix,
    MatrixOrientation,
    _matrix_statistics_with_sums,
    _try_jit_input,
    _validate_names,
    dense_gene_block,
    dense_gene_row,
    global_nonzero_median,
    prepare_counts_with_depths,
)
from ._regularize import (
    DispersionRegularization,
    RegularizationMethod,
    RegularizationSupport,
    regularize_parameters,
)
from .selection import (
    SelectionManifest,
    _select_fit_counts,
    validate_selection_manifest,
)

StatisticalMode = Literal["native", "r_v2", "experimental"]
ResidualOutput = Literal["full", "summary"]
ResidualDType = Literal["float64", "float32"]
CoxReidBackend = Literal["numpy", "cupy"]


@dataclass(frozen=True)
class SCTConfig:
    min_cells: int = 5
    n_genes: int | None = 2000
    n_cells: int | None = 2000
    seed: int = 1448145
    clip_range: tuple[float, float] | None = None
    fit_method: FitMethod = "nb_mle"
    bandwidth_adjust: float = 3.0
    outlier_mad_threshold: float = 10.0
    dispersion_regularization: DispersionRegularization = "native"
    regularization_method: RegularizationMethod = "native"
    regularization_support: RegularizationSupport = "extrapolate"
    theta_postprocess: ThetaPostprocess = "none"
    theta_moment_ratio_threshold: float = 1.0e-3
    theta_min: float = 1e-4
    theta_max: float = 1e8
    optimizer_maxiter: int = 200
    optimizer_ftol: float = 1e-10
    optimizer_gtol: float = 1e-6
    residual_block_size: int = 256
    residual_output: ResidualOutput = "full"
    residual_dtype: ResidualDType = "float64"
    cox_reid_gene_bin_size: int | None = None
    cox_reid_batch_size: int | None = None
    cox_reid_backend: CoxReidBackend = "numpy"

    @classmethod
    def r_v2(
        cls,
        *,
        min_cells: int = 5,
        n_genes: int | None = 2000,
        n_cells: int | None = 2000,
        seed: int = 1448145,
        residual_block_size: int = 256,
        residual_output: ResidualOutput = "full",
        residual_dtype: ResidualDType = "float64",
        cox_reid_batch_size: int | None = 64,
        cox_reid_backend: CoxReidBackend = "numpy",
    ) -> SCTConfig:
        """Build the validated R-v2 compatibility configuration."""
        return cls(
            min_cells=min_cells,
            n_genes=n_genes,
            n_cells=n_cells,
            seed=seed,
            fit_method="cox_reid",
            cox_reid_gene_bin_size=500,
            cox_reid_batch_size=cox_reid_batch_size,
            dispersion_regularization="sct_v2",
            regularization_method="r_stats",
            regularization_support="clamp",
            theta_postprocess="moment_ratio",
            residual_block_size=residual_block_size,
            residual_output=residual_output,
            residual_dtype=residual_dtype,
            cox_reid_backend=cox_reid_backend,
        )

    @property
    def statistical_mode(self) -> StatisticalMode:
        """Classify the selected statistical path without changing its behavior."""
        signature = (
            self.fit_method,
            self.cox_reid_gene_bin_size,
            self.dispersion_regularization,
            self.regularization_method,
            self.regularization_support,
            self.theta_postprocess,
        )
        if signature == (
            "nb_mle",
            None,
            "native",
            "native",
            "extrapolate",
            "none",
        ):
            return "native"
        if (
            signature == ("cox_reid", 500, "sct_v2", "r_stats", "clamp", "moment_ratio")
            and self.clip_range is None
            and self.bandwidth_adjust == 3.0
            and self.outlier_mad_threshold == 10.0
            and self.theta_moment_ratio_threshold == 1.0e-3
            and self.theta_min == 1.0e-4
            and self.theta_max == 1.0e8
        ):
            return "r_v2"
        return "experimental"

    def __post_init__(self) -> None:
        if self.min_cells < 1:
            raise ValueError("min_cells must be at least 1")
        if self.n_genes is not None and self.n_genes < 1:
            raise ValueError("n_genes must be positive or None")
        if self.n_cells is not None and self.n_cells < 2:
            raise ValueError("n_cells must be at least 2 or None")
        if self.fit_method not in {"nb_mle", "cox_reid"}:
            raise ValueError("fit_method must be 'nb_mle' or 'cox_reid'")
        if self.cox_reid_gene_bin_size is not None and self.cox_reid_gene_bin_size < 1:
            raise ValueError("cox_reid_gene_bin_size must be positive or None")
        if self.cox_reid_batch_size is not None and self.cox_reid_batch_size < 1:
            raise ValueError("cox_reid_batch_size must be positive or None")
        if self.cox_reid_backend not in {"numpy", "cupy"}:
            raise ValueError("cox_reid_backend must be 'numpy' or 'cupy'")
        if self.cox_reid_backend == "cupy" and (
            self.fit_method != "cox_reid" or self.cox_reid_batch_size is None
        ):
            raise ValueError("the CuPy backend requires batched Cox-Reid fitting")
        if self.bandwidth_adjust <= 0:
            raise ValueError("bandwidth_adjust must be positive")
        if self.outlier_mad_threshold <= 0:
            raise ValueError("outlier_mad_threshold must be positive")
        if self.dispersion_regularization not in {"native", "sct_v2"}:
            raise ValueError("dispersion_regularization must be 'native' or 'sct_v2'")
        if self.regularization_method not in {"native", "r_stats"}:
            raise ValueError("regularization_method must be 'native' or 'r_stats'")
        if self.regularization_support not in {"extrapolate", "clamp"}:
            raise ValueError("regularization_support must be 'extrapolate' or 'clamp'")
        if self.theta_postprocess not in {"none", "moment_ratio"}:
            raise ValueError("theta_postprocess must be 'none' or 'moment_ratio'")
        if (
            not np.isfinite(self.theta_moment_ratio_threshold)
            or self.theta_moment_ratio_threshold <= 0.0
        ):
            raise ValueError("theta_moment_ratio_threshold must be finite and positive")
        if not 0 < self.theta_min < self.theta_max:
            raise ValueError("theta bounds must satisfy 0 < theta_min < theta_max")
        if self.optimizer_maxiter < 1 or self.residual_block_size < 1:
            raise ValueError("iteration and block sizes must be positive")
        if self.residual_output not in {"full", "summary"}:
            raise ValueError("residual_output must be 'full' or 'summary'")
        if self.residual_dtype not in {"float64", "float32"}:
            raise ValueError("residual_dtype must be 'float64' or 'float32'")
        if self.clip_range is not None:
            low, high = self.clip_range
            if not np.isfinite(low) or not np.isfinite(high) or low >= high:
                raise ValueError("clip_range must contain two finite increasing values")


@dataclass(frozen=True)
class SCTResult:
    gene_names: tuple[str, ...]
    cell_names: tuple[str, ...]
    selection: SelectionManifest
    config: SCTConfig
    library_size: np.ndarray
    gene_mean: np.ndarray
    gene_variance: np.ndarray
    detection_count: np.ndarray
    geometric_mean: np.ndarray
    raw_intercept: np.ndarray
    raw_theta: np.ndarray
    regularized_intercept: np.ndarray
    regularized_theta: np.ndarray
    slope: np.ndarray
    poisson_gene: np.ndarray
    eligible_gene: np.ndarray
    selected_gene: np.ndarray
    converged: np.ndarray
    theta_postprocessed: np.ndarray
    parameter_outlier: np.ndarray
    fit_objective: np.ndarray
    fit_iterations: np.ndarray
    fit_message: tuple[str, ...]
    fit_status: tuple[str, ...]
    residuals: np.ndarray | None
    corrected_umi: sparse.csr_matrix | None
    corrected_umi_depth: float | None
    residual_mean: np.ndarray
    residual_variance: np.ndarray
    hvg_order: np.ndarray
    hvg_rank: np.ndarray
    clip_range: tuple[float, float]
    nonzero_median: float
    regularization_bandwidth: float | None
    timing: dict[str, float]

    def highly_variable_genes(self, n_top_genes: int) -> tuple[str, ...]:
        if n_top_genes < 1:
            raise ValueError("n_top_genes must be positive")
        indices = self.hvg_order[:n_top_genes]
        return tuple(self.gene_names[index] for index in indices)

    def parameter_dict(self) -> dict[str, np.ndarray]:
        return {
            "intercept": self.raw_intercept.copy(),
            "slope": self.slope.copy(),
            "theta": self.raw_theta.copy(),
            "regularized_intercept": self.regularized_intercept.copy(),
            "regularized_theta": self.regularized_theta.copy(),
        }


_JIT_MIN_POSITIONS = 1 << 26


def _residuals_and_summary(
    counts_gxc: CountMatrix,
    *,
    library_size: np.ndarray,
    eligible: np.ndarray,
    intercept: np.ndarray,
    theta: np.ndarray,
    clip_range: tuple[float, float],
    standard_deviation_floor: float,
    block_size: int,
    store_residuals: bool,
    residual_dtype: ResidualDType,
    corrected_umi_depth: float | None,
    use_cupy: bool = False,
    jit_correction: bool = False,
) -> tuple[
    np.ndarray | None,
    sparse.csr_matrix | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    genes, cells = counts_gxc.shape
    working_dtype = np.dtype(residual_dtype)
    keep_unclipped = corrected_umi_depth is not None and working_dtype == np.dtype(
        np.float64
    )
    working_library_size = library_size.astype(working_dtype, copy=False)
    residuals = (
        np.full((genes, cells), np.nan, dtype=working_dtype)
        if store_residuals
        else None
    )
    residual_mean = np.full(genes, np.nan, dtype=np.float64)
    residual_variance = np.full(genes, np.nan, dtype=np.float64)
    corrected_columns: list[np.ndarray] = []
    corrected_values: list[np.ndarray] = []
    corrected_row_nnz = (
        np.zeros(genes, dtype=np.int64) if corrected_umi_depth is not None else None
    )
    modeled_indices = np.flatnonzero(
        eligible & np.isfinite(intercept) & ~np.isnan(theta) & (theta > 0)
    )

    def append_corrected(rows: np.ndarray, matrix: sparse.csr_matrix) -> None:
        assert corrected_row_nnz is not None
        corrected_row_nnz[rows] = np.diff(matrix.indptr)
        corrected_columns.append(matrix.indices)
        corrected_values.append(matrix.data)

    corrected_umi: sparse.csr_matrix | None = None
    host_indices = modeled_indices
    if use_cupy and working_dtype == np.dtype(np.float64):
        from ._gpu_residuals import (
            ResidualBlocks,
            _HostCorrection,
            ambiguous_rows,
            device_block_size,
        )

        size = device_block_size(
            modeled_indices,
            library_size,
            intercept,
            theta,
            block_size,
            corrected_umi_depth,
        )
        if size:
            device = ResidualBlocks(library_size)
            if (
                not store_residuals
                and corrected_row_nnz is not None
                and modeled_indices.size > size
                and isinstance(counts_gxc, sparse.csr_matrix)
                and max(genes, cells, counts_gxc.nnz) <= np.iinfo(np.int32).max
            ):
                # Input nnz is only a hint. If reservation fails, keep the
                # per-block CSR path and allocate after counting the output.
                with contextlib.suppress(MemoryError):
                    device.writer = _HostCorrection(
                        (genes, cells), modeled_indices, counts_gxc.nnz
                    )
            for start in range(0, modeled_indices.size, size):
                indices = modeled_indices[start : start + size]
                values, means, variances, counts = device.compute(
                    counts_gxc,
                    indices,
                    intercept,
                    theta,
                    standard_deviation_floor,
                    clip_range,
                    corrected_umi_depth,
                    store_residuals,
                )
                residual_mean[indices] = means
                residual_variance[indices] = variances
                if residuals is not None:
                    residuals[indices] = values
                if counts is not None:
                    append_corrected(indices, counts)
                del values, counts
            if device.writer is not None:
                corrected_umi = device.writer.finish()
                corrected_row_nnz = None
            del device
            # Repeat only ambiguous reductions in the original host order.
            # The corrected CSR already includes every modeled gene.
            host_indices = ambiguous_rows(
                modeled_indices, residual_mean, residual_variance, cells
            )
            corrected_umi_depth = None
            block_size = size

    depth_bins = (
        corrected_depth_bins(
            counts_gxc,
            library_size,
            intercept,
            theta,
            corrected_umi_depth,
            standard_deviation_floor,
        )
        if corrected_umi_depth is not None
        else None
    )
    # Bound each dense host buffer to 1 MiB or one complete gene. Keeping
    # cells contiguous preserves the reduction order at every block size.
    bounded_host = (
        not use_cupy
        and cells > 0
        and working_dtype == np.float64
        and not np.any(np.abs(intercept[host_indices]) > 128)
        and not np.any(theta[host_indices] < 2.0**-64)
        and 0 <= library_size.min() <= library_size.max() <= 2.0**64
        and 2.0**-64 <= standard_deviation_floor <= 2.0**64
        and (corrected_umi_depth is None or 2.0**-64 <= corrected_umi_depth <= 2.0**64)
        and np.geterrcall() is None
        and np.geterr()
        == {"over": "warn", "under": "ignore", "invalid": "warn", "divide": "warn"}
    )
    # Also bound host tie checks when the completed GPU output stays live.
    if bounded_host or corrected_umi is not None:
        block_size = min(block_size, max(1, (1 << 17) // cells))
    use_pack = (
        jit_correction is True
        and not store_residuals
        and bounded_host
        and depth_bins is not None
        and library_size.shape == (cells,)
        and type(eligible) is np.ndarray
        and eligible.shape == theta.shape == intercept.shape == (genes,)
        and host_indices.size * cells >= _JIT_MIN_POSITIONS
        and type(counts_gxc) is sparse.csr_matrix
        and type(counts_gxc.indices) is type(counts_gxc.indptr) is np.ndarray
        and counts_gxc.indices.flags.aligned
        and counts_gxc.indptr.flags.aligned
        and type(counts_gxc.data) is np.ndarray
        and counts_gxc.data.ndim == 1
        and counts_gxc.data.dtype == np.float64
        and counts_gxc.data.min(initial=0.0) >= 0.0
        and counts_gxc.data.max(initial=0.0) <= 2.0**64
    )
    use_standardization = (
        use_pack
        and working_library_size.flags.c_contiguous
        and working_library_size.flags.aligned
        and type(clip_range) is tuple
        and len(clip_range) == 2
        and type(clip_range[0]) is type(clip_range[1]) is float
        and -np.inf < clip_range[0] < 0.0 < clip_range[1] < np.inf
    )
    model_depth = working_library_size
    if use_standardization:
        from ._pack import standardize

        assert depth_bins is not None
        # Only the support check needs model arrays. Remap each bin to its
        # two endpoints while the kernel visits every original cell.
        lo, hi = depth_bins
        model_depth = working_library_size[np.concatenate((lo, hi))]
        depth_bins = np.arange(lo.size), np.arange(lo.size, lo.size + hi.size)
    model = None
    direct: tuple[np.ndarray, np.ndarray] | None = None
    cursor = 0
    zero_block = None
    if use_pack:
        from ._pack import pack

        capacity = min(block_size, host_indices.size)
        if use_standardization:
            assert isinstance(counts_gxc, sparse.csr_matrix)
            data = counts_gxc.data
            if data.flags.c_contiguous and data.flags.aligned:
                ptr = counts_gxc.indptr
                stored = ptr[host_indices + 1] - ptr[host_indices]
                reserve = int(stored.sum(dtype=np.int64))
                del stored
                # The modeled rows must cost less to patch than a full Pearson scan.
                traffic = (4 * data.itemsize + counts_gxc.indices.itemsize) * reserve
                if traffic < data.itemsize * int(host_indices.size) * cells:
                    from ._pack import update_observed

                    zero_block = np.zeros((capacity, cells), dtype=np.float64)
        lengths = np.empty(capacity, dtype=np.int64)
        out_col = np.empty(capacity * cells, dtype=np.int32)
        out_val = np.empty(capacity * cells, dtype=np.int64)
        if zero_block is not None:
            assert corrected_umi_depth is not None and depth_bins is not None
            # Keep the block path available if either optional allocation fails.
            with contextlib.suppress(MemoryError):
                model = _row_model(
                    host_indices,
                    block_size,
                    intercept,
                    theta,
                    model_depth,
                    depth_bins,
                    corrected_umi_depth,
                    standard_deviation_floor,
                )
                direct = (
                    np.empty(reserve, dtype=np.int32),
                    np.empty(reserve, dtype=np.int64),
                )

    for start in range(0, host_indices.size, block_size):
        indices = host_indices[start : start + block_size]
        observed_float64 = (
            dense_gene_block(counts_gxc, indices)
            if zero_block is None
            else zero_block[: indices.size]
        )
        observed = observed_float64.astype(working_dtype, copy=False)
        if model is not None:
            sl = slice(start, start + indices.size)
            model_rate, inverse_theta = model.rate[sl, None], model.inverse_theta[sl]
        else:
            block_intercept = intercept[indices].astype(working_dtype, copy=False)
            model_rate = np.exp(block_intercept[:, None])
            mu = model_rate * model_depth[None, :]
            inverse_theta = np.zeros(indices.size, dtype=working_dtype)
            finite_theta = np.isfinite(theta[indices])
            inverse_theta[finite_theta] = 1.0 / theta[indices[finite_theta]].astype(
                working_dtype, copy=False
            )
            variance = mu**2
            variance *= inverse_theta[:, None]
            np.add(mu, variance, out=variance)
            model_standard_deviation = np.sqrt(variance, out=variance)
        if use_standardization:
            pearson, block = standardize(
                observed,
                model_rate.ravel(),
                working_library_size,
                inverse_theta,
                standard_deviation_floor,
                clip_range[0],
                clip_range[1],
            )
            if zero_block is not None:
                assert isinstance(counts_gxc, sparse.csr_matrix)
                update_observed(
                    indices,
                    counts_gxc.indptr,
                    counts_gxc.indices,
                    counts_gxc.data,
                    model_rate.ravel(),
                    working_library_size,
                    inverse_theta,
                    standard_deviation_floor,
                    clip_range[0],
                    clip_range[1],
                    pearson,
                    block,
                )
            # Keep the original variance reduction and its full-width scratch.
            denominator = np.empty_like(observed)
        else:
            if (
                corrected_umi_depth is None
                and type(standard_deviation_floor) is float
                and type(model_standard_deviation) is np.ndarray
                and model_standard_deviation.dtype == np.float64
                and model_standard_deviation.flags.owndata
                and model_standard_deviation.flags.c_contiguous
                and model_standard_deviation.flags.aligned
            ):
                denominator = np.maximum(
                    model_standard_deviation,
                    standard_deviation_floor,
                    out=model_standard_deviation,
                )
            else:
                denominator = np.maximum(
                    model_standard_deviation, standard_deviation_floor
                )
            if (
                (corrected_umi_depth is None or bounded_host)
                and not hasattr(np, "set_numeric_ops")
                and type(observed) is type(mu) is type(denominator) is np.ndarray
                and observed.dtype == mu.dtype == denominator.dtype == np.float64
                and observed.shape == mu.shape == denominator.shape
                and observed.flags.c_contiguous
                and mu.flags.c_contiguous
                and denominator.flags.c_contiguous
                and observed.flags.aligned
                and mu.flags.aligned
                and denominator.flags.aligned
                and denominator.flags.owndata
            ):
                numerator = observed - mu
                block = np.divide(numerator, denominator, out=numerator)
                del numerator
            else:
                block = (observed - mu) / denominator
            pearson = block if keep_unclipped else None
            if (
                corrected_umi_depth is None
                and type(block) is np.ndarray
                and block.dtype == np.float64
                and block.flags.owndata
                and block.flags.c_contiguous
                and block.flags.aligned
                and block.flags.writeable
                and type(clip_range) is tuple
                and type(clip_range[0]) is float
                and type(clip_range[1]) is float
                and -np.inf < clip_range[0] < clip_range[1] < np.inf
            ):
                np.clip(block, clip_range[0], clip_range[1], out=block)
            else:
                block = np.clip(block, clip_range[0], clip_range[1])
        residual_mean[indices] = np.mean(block, axis=1, dtype=np.float64)
        if cells > 1:
            if (
                (corrected_umi_depth is None or bounded_host)
                and type(block) is np.ndarray
                and type(denominator) is np.ndarray
                and block.dtype == denominator.dtype == np.float64
                and block.flags.c_contiguous
                and block.flags.aligned
                and denominator.shape == block.shape
                and denominator.flags.owndata
                and denominator.flags.c_contiguous
                and denominator.flags.aligned
                and denominator.flags.writeable
                and denominator is not block
            ):
                try:
                    with np.errstate(all="raise"):
                        block_mean = residual_mean[indices, None]
                        np.subtract(block, block_mean, out=denominator)
                        np.multiply(denominator, denominator, out=denominator)
                        block_variance = np.sum(denominator, axis=1, dtype=np.float64)
                        block_variance /= cells - 1
                except FloatingPointError:
                    block_variance = np.var(block, axis=1, ddof=1, dtype=np.float64)
                residual_variance[indices] = block_variance
            else:
                residual_variance[indices] = np.var(
                    block, axis=1, ddof=1, dtype=np.float64
                )
        if residuals is not None:
            residuals[indices] = block

        if model is not None:
            target_mu = model.target_mu[sl]
            target_variance = model.target_variance[sl]
            keep_support: np.ndarray | None = model.keep_support[sl]
        elif corrected_umi_depth is not None:
            if working_dtype == np.dtype(np.float64):
                corrected_mu = mu
                corrected_standard_deviation = model_standard_deviation
                corrected_inverse_theta = inverse_theta
            else:
                corrected_mu = np.exp(intercept[indices, None]) * library_size[None, :]
                corrected_inverse_theta = np.zeros(indices.size, dtype=np.float64)
                corrected_inverse_theta[finite_theta] = (
                    1.0 / theta[indices[finite_theta]]
                )
                if (
                    type(corrected_mu) is np.ndarray
                    and corrected_mu.dtype == np.float64
                    and not hasattr(np, "set_numeric_ops")
                    and np.geterrcall() is None
                ):
                    corrected_standard_deviation = corrected_mu**2
                    corrected_standard_deviation *= corrected_inverse_theta[:, None]
                    np.add(
                        corrected_mu,
                        corrected_standard_deviation,
                        out=corrected_standard_deviation,
                    )
                    np.sqrt(
                        corrected_standard_deviation, out=corrected_standard_deviation
                    )
                else:
                    corrected_standard_deviation = np.sqrt(
                        corrected_mu
                        + corrected_mu**2 * corrected_inverse_theta[:, None]
                    )
            target_rate = np.exp(intercept[indices, None])
            target_mu = target_rate * corrected_umi_depth
            target_variance = (
                target_mu + target_mu**2 * corrected_inverse_theta[:, None]
            )
            keep_support = (
                zero_preserving_rows(
                    depth_bins,
                    target_rate,
                    corrected_inverse_theta,
                    corrected_mu,
                    corrected_standard_deviation,
                    target_mu,
                    target_variance,
                    standard_deviation_floor,
                )
                if depth_bins is not None
                else None
            )
            # Recompute when the original quotient can raise or warn again.
            if (
                pearson is None
                or np.geterr()["under"] != "ignore"
                # With bounded_host and use_pack, mu < 2**249 and the
                # denominator is at least 2**-64. Both residual paths are finite.
                or (zero_block is None and not np.all(np.isfinite(pearson)))
            ):
                if use_standardization:
                    # A nonfinite result violates the kernel's bounded-input contract.
                    raise OverflowError(
                        "corrected UMI calculation produced non-finite values"
                    )
                pearson = (observed_float64 - corrected_mu) / np.maximum(
                    corrected_standard_deviation, standard_deviation_floor
                )
            elif (
                not hasattr(np, "set_numeric_ops")
                and np.geterrcall() is None
                and type(standard_deviation_floor) is type(corrected_umi_depth) is float
                and type(clip_range) is tuple
                and type(clip_range[0]) is type(clip_range[1]) is float
                and type(intercept) is type(library_size) is type(theta) is np.ndarray
                and type(observed_float64) is np.ndarray
                and type(mu)
                is type(model_standard_deviation)
                is type(denominator)
                is type(pearson)
                is np.ndarray
                and mu.flags.owndata
                and model_standard_deviation.flags.owndata
                and denominator.flags.owndata
            ):
                del mu, corrected_mu, variance, model_standard_deviation
                del denominator, corrected_standard_deviation

        if corrected_umi_depth is not None:
            assert pearson is not None
            if use_pack and keep_support is not None:
                assert isinstance(counts_gxc, sparse.csr_matrix)
                assert corrected_row_nnz is not None
                # The depth-bin check verified CSR order and uniqueness. Even an
                # uncertified row emits at most one entry per original column.
                # Stored counts are a capacity hint. Only write directly if even a
                # completely dense block fits in the remaining output space.
                room = direct[0].size - cursor if direct is not None else 0
                if direct is not None and room >= pearson.size:
                    cols, vals = direct[0][cursor:], direct[1][cursor:]
                else:
                    cols, vals = out_col, out_val
                used, issue = pack(
                    pearson,
                    target_mu.ravel(),
                    np.sqrt(target_variance).ravel(),
                    indices,
                    keep_support,
                    counts_gxc.indptr,
                    counts_gxc.indices,
                    lengths,
                    cols,
                    vals,
                )
                del cols, vals
                if issue == 2:
                    raise OverflowError(
                        "corrected UMI calculation produced non-finite values"
                    )
                if issue:
                    raise OverflowError("corrected UMI values exceed int64 range")
                corrected_row_nnz[indices] = lengths[: indices.size]
                if direct is not None:
                    if used <= room:
                        if room < pearson.size:
                            direct[0][cursor : cursor + used] = out_col[:used]
                            direct[1][cursor : cursor + used] = out_val[:used]
                        cursor += used
                        continue
                    # A new nonzero can consume the reserve. Keep the completed
                    # prefix and let the ordinary block assembler finish.
                    if cursor:
                        corrected_columns.append(direct[0][:cursor])
                        corrected_values.append(direct[1][:cursor])
                    direct = None
                corrected_columns.append(out_col[:used].copy())
                corrected_values.append(out_val[:used].copy())
                continue
            corrected = target_mu + pearson * np.sqrt(target_variance)
            if (
                not hasattr(np, "set_numeric_ops")
                and type(target_mu) is np.ndarray
                and type(target_variance) is np.ndarray
                and type(pearson) is type(corrected) is np.ndarray
                and corrected.dtype == np.float64
                and corrected.flags.owndata
                and corrected.flags.c_contiguous
                and corrected.flags.aligned
                and corrected.flags.writeable
            ):
                np.rint(corrected, out=corrected)
                np.maximum(corrected, 0.0, out=corrected)
            else:
                corrected = np.maximum(np.rint(corrected), 0.0)
            if not np.all(np.isfinite(corrected)):
                raise OverflowError(
                    "corrected UMI calculation produced non-finite values"
                )
            if np.any(corrected >= 2.0**63):
                raise OverflowError("corrected UMI values exceed int64 range")
            if keep_support is None:
                corrected_block = sparse.csr_matrix(corrected.astype(np.int64))
            else:
                assert isinstance(counts_gxc, sparse.csr_matrix)
                corrected_block = corrected_csr_block(
                    corrected.astype(np.int64), counts_gxc, indices, keep_support
                )
            append_corrected(indices, corrected_block)

    valid_hvg = modeled_indices[np.isfinite(residual_variance[modeled_indices])]
    order_within = np.lexsort((valid_hvg, -residual_variance[valid_hvg]))
    hvg_order = valid_hvg[order_within]
    hvg_rank = np.full(genes, -1, dtype=np.int64)
    hvg_rank[hvg_order] = np.arange(hvg_order.size, dtype=np.int64)
    if corrected_row_nnz is not None:
        if corrected_values or direct is not None:
            indptr = np.empty(genes + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(corrected_row_nnz, out=indptr[1:])
            nnz = int(indptr[-1])
            if direct is not None:
                assert not corrected_values and cursor == nnz
                columns, data = _compact_buffers(direct, nnz)
            else:
                # Release each completed block as we fill the final CSR buffers.
                wide = max(genes, cells, nnz) > np.iinfo(np.int32).max
                data = np.empty(nnz, dtype=np.int64)
                columns = (
                    np.empty(nnz, dtype=np.int64)
                    if wide
                    else np.empty(nnz, dtype=np.int32)
                )
                stop = nnz
                while corrected_values:
                    start = stop - corrected_values[-1].size
                    data[start:stop] = corrected_values.pop()
                    columns[start:stop] = corrected_columns.pop()
                    stop = start
            corrected_umi = sparse.csr_matrix(
                (data, columns, indptr),
                shape=(genes, cells),
                dtype=np.int64,
            )
        else:
            corrected_umi = sparse.csr_matrix((genes, cells), dtype=np.int64)
    return (
        residuals,
        corrected_umi,
        residual_mean,
        residual_variance,
        hvg_order,
        hvg_rank,
    )


def _fit_two_batches(
    counts: CountMatrix,
    genes: np.ndarray,
    exposure: np.ndarray,
    batch_size: int,
) -> list[tuple[int, GeneFit]]:
    """Slice rows on the caller and collect at most two outstanding fits in order."""
    from collections import deque
    from concurrent.futures import Future, ThreadPoolExecutor

    depth = exposure.view()
    depth.flags.writeable = False
    pending: deque[tuple[np.ndarray, Future[list[GeneFit]]]] = deque()
    fits: list[tuple[int, GeneFit]] = []

    def collect() -> None:
        indices, future = pending.popleft()
        fits.extend(zip(map(int, indices), future.result(), strict=True))

    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, genes.size, batch_size):
            if len(pending) == 2:
                collect()
            rows = genes[start : start + batch_size]
            block = dense_gene_block(counts, rows)
            block.flags.writeable = False
            pending.append((rows, pool.submit(fit_cox_reid_offset_batch, block, depth)))
            del block
        while pending:
            collect()
    return fits


def fit_transform(
    counts: object,
    *,
    gene_names: Sequence[str],
    cell_names: Sequence[str],
    matrix_orientation: MatrixOrientation = "genes_by_cells",
    config: SCTConfig | None = None,
    selection: SelectionManifest | None = None,
    return_corrected_umi: bool = False,
    corrected_umi_depth: float | None = None,
    batch: object | None = None,
    covariates: object | None = None,
    cox_reid_workers: int = 1,
    jit_correction: bool = False,
    jit_offset: bool = False,
    jit_input: bool = False,
) -> SCTResult:
    """Fit the documented SCT v2 core and return configured Pearson residuals.

    Set ``cox_reid_workers=2`` to fit two NumPy Cox-Reid batches concurrently.
    This requires batched fitting and can increase peak memory use. The default
    is one worker. Fits with at most one batch or a custom NumPy floating-point
    error policy run on the calling thread.

    Set ``jit_correction=True`` to request single-threaded Numba residual
    standardization and corrected-count packing with ``sct-python[jit]``.
    This applies to large sparse R-v2 fits using NumPy 2, float64 summary
    output and ``return_corrected_umi=True``. With ``cox_reid_workers=2``,
    correction runs on the calling thread after fitting and uses JIT only
    if ``jit_input=True`` successfully prepared the input. Smaller inputs
    (fewer than 2**26 modeled gene-cell pairs), custom floating-point policies
    and unsupported inputs use the standard path. Compilation adds startup
    time and memory use on the first call.

    Set ``jit_input=True`` to fuse R-v2 input checks and statistics on the
    CPU with NumPy 2 and the optional ``sct-python[jit]`` extra. This targets
    contiguous genes-by-cells int32 CSR matrices with at least 65536 entries.
    Unsupported layouts and custom floating-point policies use the standard
    path. Compilation adds first-call latency. Compare the combined time for
    input validation and statistics when using this option.

    Set ``jit_offset=True`` to fuse host score calculations during CuPy
    offset fitting. This uses the optional ``sct-python[jit]`` extra with
    NumPy 2 and adds first-call compilation time and memory. NumPy fits,
    unsupported layouts and custom floating-point policies use the standard
    path.
    """
    total_start = perf_counter()
    timing: dict[str, float] = {}
    if corrected_umi_depth is not None and not return_corrected_umi:
        raise ValueError("corrected_umi_depth requires return_corrected_umi=True")
    if corrected_umi_depth is not None and (
        not np.isfinite(corrected_umi_depth) or corrected_umi_depth <= 0.0
    ):
        raise ValueError("corrected_umi_depth must be finite and positive")
    if batch is not None:
        raise NotImplementedError("batch models are not implemented")
    if covariates is not None:
        raise NotImplementedError("additional covariates are not implemented")
    resolved_config = config if config is not None else SCTConfig()
    if type(jit_correction) is not bool:
        raise TypeError("jit_correction must be a bool")
    if type(jit_offset) is not bool:
        raise TypeError("jit_offset must be a bool")
    if type(jit_input) is not bool:
        raise TypeError("jit_input must be a bool")
    use_jit_offset = jit_offset and resolved_config.cox_reid_backend == "cupy"
    if type(cox_reid_workers) is not int or cox_reid_workers not in (1, 2):
        raise ValueError("cox_reid_workers must be 1 or 2")
    if cox_reid_workers == 2 and (
        resolved_config.fit_method != "cox_reid"
        or resolved_config.cox_reid_batch_size is None
        or resolved_config.cox_reid_backend != "numpy"
    ):
        raise ValueError("two workers require batched NumPy Cox-Reid fitting")
    stage_start = perf_counter()
    prepared = (
        _try_jit_input(counts)
        if jit_input
        and matrix_orientation == "genes_by_cells"
        and resolved_config.statistical_mode == "r_v2"
        else None
    )
    if prepared is None:
        counts_gxc, checked_genes, checked_cells, library_size = (
            prepare_counts_with_depths(
                counts,
                gene_names=gene_names,
                cell_names=cell_names,
                orientation=matrix_orientation,
                borrow_csr=True,
            )
        )
    else:
        counts_gxc, library_size, _ = prepared
        checked_genes = _validate_names(
            gene_names, expected=counts_gxc.shape[0], kind="gene"
        )
        checked_cells = _validate_names(
            cell_names, expected=counts_gxc.shape[1], kind="cell"
        )
    timing["input_validation"] = perf_counter() - stage_start
    genes, cells = counts_gxc.shape
    stage_start = perf_counter()
    gene_mean, gene_variance, detection_count, geometric_mean, gene_sum = (
        _matrix_statistics_with_sums(counts_gxc, validated=True)
        if prepared is None
        else prepared[2]
    )
    eligible = detection_count >= resolved_config.min_cells
    if not np.any(eligible):
        raise ValueError("no genes satisfy min_cells")
    step1_candidate = eligible & (gene_variance > gene_mean)
    poisson_gene = eligible & ((gene_mean < 0.001) | (gene_variance <= gene_mean))
    timing["input_statistics"] = perf_counter() - stage_start

    stage_start = perf_counter()
    fit_counts = None
    if selection is None:
        selection, fit_counts = _select_fit_counts(
            counts_gxc=counts_gxc,
            gene_names=checked_genes,
            cell_names=checked_cells,
            eligible_genes=step1_candidate,
            geometric_mean=geometric_mean,
            min_cells=resolved_config.min_cells,
            requested_genes=resolved_config.n_genes,
            requested_cells=resolved_config.n_cells,
            seed=resolved_config.seed,
        )
    validate_selection_manifest(
        selection,
        gene_names=checked_genes,
        cell_names=checked_cells,
        eligible_genes=eligible,
        min_cells=resolved_config.min_cells,
    )
    timing["selection"] = perf_counter() - stage_start

    selected_genes = np.asarray(selection.selected_gene_indices, dtype=np.int64)
    selected_cells = np.asarray(selection.selected_cell_indices, dtype=np.int64)
    selected_gene_mask = np.zeros(genes, dtype=bool)
    selected_gene_mask[selected_genes] = True
    if np.any(eligible & ~poisson_gene) and not np.any(
        selected_gene_mask & ~poisson_gene
    ):
        raise ValueError("selection must include at least one non-Poisson gene")
    if fit_counts is None:
        fit_counts = counts_gxc[:, selected_cells]
    fit_library_size = library_size[selected_cells]

    raw_intercept = np.full(genes, np.nan, dtype=np.float64)
    raw_theta = np.full(genes, np.nan, dtype=np.float64)
    converged = np.zeros(genes, dtype=bool)
    fit_objective = np.full(genes, np.nan, dtype=np.float64)
    fit_iterations = np.zeros(genes, dtype=np.int64)
    fit_message = np.full(genes, "not fit", dtype=object)
    status = np.full(genes, "insufficient_cells", dtype=object)
    poisson_intercept = np.full(genes, np.nan, dtype=np.float64)

    stage_start = perf_counter()
    poisson_exposure = (
        gene_mean[eligible].sum() * cells
        if resolved_config.fit_method == "cox_reid"
        else library_size.sum()
    )
    gene_index: int | np.integer
    # Nonnegative integer counts sum exactly below 2**53, including implicit
    # zeros. Keep the dense summation order above the exact integer range.
    for gene_index in np.flatnonzero(poisson_gene):
        total = gene_sum[gene_index]
        if total >= 2**53 and sparse.issparse(counts_gxc):
            total = dense_gene_row(counts_gxc, int(gene_index)).sum()
        poisson_intercept[gene_index] = np.log(total / poisson_exposure)
    raw_intercept[poisson_gene] = poisson_intercept[poisson_gene]
    raw_theta[poisson_gene] = np.inf
    fit_message[poisson_gene] = (
        "R compatibility Poisson fraction (eligible total)"
        if resolved_config.fit_method == "cox_reid"
        else "analytic Poisson offset"
    )
    status[poisson_gene] = "poisson"

    fit_candidates = selected_genes[step1_candidate[selected_genes]]
    gene_fits: list[tuple[int, GeneFit]] = []
    if (
        cox_reid_workers == 2
        and resolved_config.cox_reid_batch_size is not None
        and fit_candidates.size > resolved_config.cox_reid_batch_size
        and np.geterrcall() is None
        and np.geterr()
        == {"over": "warn", "under": "ignore", "invalid": "warn", "divide": "warn"}
    ):
        gene_fits = _fit_two_batches(
            fit_counts,
            fit_candidates,
            fit_library_size,
            resolved_config.cox_reid_batch_size,
        )
    elif (
        resolved_config.fit_method == "cox_reid"
        and resolved_config.cox_reid_batch_size is not None
    ):
        batch_size = resolved_config.cox_reid_batch_size
        batch_fitter: Callable[[np.ndarray, np.ndarray], list[GeneFit]]
        if resolved_config.cox_reid_backend == "cupy":
            from ._gpu import fit_cox_reid_offset_batch_cupy

            batch_fitter = fit_cox_reid_offset_batch_cupy
            if use_jit_offset:
                batch_fitter = partial(fit_cox_reid_offset_batch_cupy, jit_offset=True)
        else:
            batch_fitter = fit_cox_reid_offset_batch
        for start in range(0, fit_candidates.size, batch_size):
            batch_indices = fit_candidates[start : start + batch_size]
            batch_counts = dense_gene_block(fit_counts, batch_indices)
            gene_fits.extend(
                zip(
                    (int(index) for index in batch_indices),
                    batch_fitter(batch_counts, fit_library_size),
                    strict=True,
                )
            )
            del batch_counts
    else:
        for gene_index in fit_candidates:
            y = dense_gene_row(fit_counts, int(gene_index))
            if resolved_config.fit_method == "cox_reid":
                gene_fit = fit_cox_reid_offset(y, fit_library_size)
            else:
                gene_fit = fit_nb_offset(
                    y,
                    fit_library_size,
                    theta_min=resolved_config.theta_min,
                    theta_max=resolved_config.theta_max,
                    maxiter=resolved_config.optimizer_maxiter,
                    ftol=resolved_config.optimizer_ftol,
                    gtol=resolved_config.optimizer_gtol,
                )
            gene_fits.append((int(gene_index), gene_fit))

    for gene_index, gene_fit in gene_fits:
        raw_intercept[gene_index] = gene_fit.intercept
        raw_theta[gene_index] = gene_fit.theta
        converged[gene_index] = gene_fit.converged
        fit_objective[gene_index] = gene_fit.objective
        fit_iterations[gene_index] = gene_fit.iterations
        fit_message[gene_index] = gene_fit.message
        status[gene_index] = "fit" if gene_fit.converged else "fit_failed"

    if resolved_config.fit_method == "cox_reid":
        fitted = selected_genes[
            step1_candidate[selected_genes] & converged[selected_genes]
        ]
        raw_dispersion = np.zeros(fitted.size, dtype=np.float64)
        finite_theta = np.isfinite(raw_theta[fitted])
        raw_dispersion[finite_theta] = 1.0 / raw_theta[fitted[finite_theta]]
        preliminary_abundance = np.exp(raw_intercept[fitted]) * float(
            np.mean(fit_library_size)
        )
        dispersion_trend = local_median_dispersion_trend(
            preliminary_abundance,
            raw_dispersion,
            gene_bin_size=resolved_config.cox_reid_gene_bin_size,
        )
        for gene_index, dispersion in zip(fitted, dispersion_trend, strict=True):
            y = dense_gene_row(fit_counts, int(gene_index))
            raw_intercept[gene_index], iterations = offset_intercept(
                y, fit_library_size, float(dispersion), jit_offset=use_jit_offset
            )
            fit_iterations[gene_index] += iterations
            fit_message[gene_index] = "Cox-Reid dispersion with local-median refit"
    timing["fit"] = perf_counter() - stage_start
    del fit_counts

    stage_start = perf_counter()
    theta_postprocessed = np.zeros(genes, dtype=bool)
    if resolved_config.theta_postprocess == "moment_ratio":
        candidates = np.flatnonzero(
            step1_candidate & selected_gene_mask & ~np.isnan(raw_theta)
        )
        theta_postprocessed[candidates] = theta_moment_ratio_mask(
            gene_mean[candidates],
            gene_variance[candidates],
            raw_theta[candidates],
            threshold=resolved_config.theta_moment_ratio_threshold,
        )
        raw_theta[theta_postprocessed] = np.inf
        status[theta_postprocessed] = "theta_postprocessed"
    timing["theta_postprocess"] = perf_counter() - stage_start

    non_poisson = eligible & ~poisson_gene
    nonfinite_theta = non_poisson & selected_gene_mask & ~np.isfinite(raw_theta)
    training_mask = (
        non_poisson
        & selected_gene_mask
        & converged
        & np.isfinite(raw_theta)
        & ~theta_postprocessed
    )
    regularized_intercept = np.full(genes, np.nan, dtype=np.float64)
    regularized_theta = np.full(genes, np.nan, dtype=np.float64)
    parameter_outlier = np.zeros(genes, dtype=bool)
    bandwidth: float | None = None
    stage_start = perf_counter()
    if np.any(non_poisson):
        (
            predicted_intercept,
            predicted_theta,
            smoother_outlier,
            bandwidth,
        ) = regularize_parameters(
            gene_mean=gene_mean,
            geometric_mean=geometric_mean,
            raw_intercept=raw_intercept,
            raw_theta=raw_theta,
            training_mask=training_mask,
            outlier_evaluation_mask=(non_poisson & selected_gene_mask & converged),
            prediction_mask=non_poisson,
            bandwidth_adjust=resolved_config.bandwidth_adjust,
            outlier_mad_threshold=resolved_config.outlier_mad_threshold,
            theta_min=resolved_config.theta_min,
            theta_max=resolved_config.theta_max,
            dispersion_regularization=resolved_config.dispersion_regularization,
            regularization_method=resolved_config.regularization_method,
            regularization_support=resolved_config.regularization_support,
        )
        parameter_outlier |= smoother_outlier | theta_postprocessed | nonfinite_theta
        regularized_intercept[non_poisson] = predicted_intercept[non_poisson]
        regularized_theta[non_poisson] = predicted_theta[non_poisson]
        status[non_poisson & ~selected_gene_mask] = "regularized_only"
        status[non_poisson & selected_gene_mask & ~converged] = (
            "regularized_after_fit_failure"
        )

    regularized_intercept[poisson_gene] = poisson_intercept[poisson_gene]
    regularized_theta[poisson_gene] = np.inf
    timing["regularization"] = perf_counter() - stage_start

    slope = np.full(genes, np.nan, dtype=np.float64)
    slope[eligible] = np.log(10.0)
    clip_range = (
        resolved_config.clip_range
        if resolved_config.clip_range is not None
        else (-float(np.sqrt(cells)), float(np.sqrt(cells)))
    )
    nonzero_median = global_nonzero_median(
        counts_gxc,
        eligible=eligible if resolved_config.fit_method == "cox_reid" else None,
    )
    resolved_corrected_umi_depth = (
        float(np.median(library_size))
        if return_corrected_umi and corrected_umi_depth is None
        else corrected_umi_depth
    )
    stage_start = perf_counter()
    (
        residuals,
        corrected_umi,
        residual_mean,
        residual_variance,
        hvg_order,
        hvg_rank,
    ) = _residuals_and_summary(
        counts_gxc,
        library_size=library_size,
        eligible=eligible,
        intercept=regularized_intercept,
        theta=regularized_theta,
        clip_range=clip_range,
        standard_deviation_floor=nonzero_median / 5.0,
        block_size=resolved_config.residual_block_size,
        store_residuals=resolved_config.residual_output == "full",
        residual_dtype=resolved_config.residual_dtype,
        corrected_umi_depth=resolved_corrected_umi_depth,
        use_cupy=resolved_config.cox_reid_backend == "cupy",
        jit_correction=(
            jit_correction is True
            and (cox_reid_workers == 1 or prepared is not None)
            and resolved_config.statistical_mode == "r_v2"
        ),
    )
    timing["residuals_and_hvg"] = perf_counter() - stage_start
    timing["total"] = perf_counter() - total_start

    return SCTResult(
        gene_names=checked_genes,
        cell_names=checked_cells,
        selection=selection,
        config=resolved_config,
        library_size=library_size,
        gene_mean=gene_mean,
        gene_variance=gene_variance,
        detection_count=detection_count,
        geometric_mean=geometric_mean,
        raw_intercept=raw_intercept,
        raw_theta=raw_theta,
        regularized_intercept=regularized_intercept,
        regularized_theta=regularized_theta,
        slope=slope,
        poisson_gene=poisson_gene,
        eligible_gene=eligible,
        selected_gene=selected_gene_mask,
        converged=converged,
        theta_postprocessed=theta_postprocessed,
        parameter_outlier=parameter_outlier,
        fit_objective=fit_objective,
        fit_iterations=fit_iterations,
        fit_message=tuple(str(value) for value in fit_message),
        fit_status=tuple(str(value) for value in status),
        residuals=residuals,
        corrected_umi=corrected_umi,
        corrected_umi_depth=resolved_corrected_umi_depth,
        residual_mean=residual_mean,
        residual_variance=residual_variance,
        hvg_order=hvg_order,
        hvg_rank=hvg_rank,
        clip_range=clip_range,
        nonzero_median=nonzero_median,
        regularization_bandwidth=bandwidth,
        timing=timing,
    )
