"""Build corrected-count CSR blocks when implicit zeros provably stay zero."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import sparse

from ._matrix import CountMatrix


def _in_range(values: np.ndarray) -> np.ndarray:
    # This binary64 range keeps the bound's intermediate products normal or zero.
    return (values >= 2.0**-64) & (values <= 2.0**64)


def corrected_depth_bins(
    counts: CountMatrix,
    depths: np.ndarray,
    intercept: np.ndarray,
    theta: np.ndarray,
    target: float,
    floor: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return columns at the ends of each depth bin for a supported CSR input."""
    if (
        type(counts) is not sparse.csr_matrix
        or hasattr(np, "set_numeric_ops")
        or type(target) is not float
        or type(floor) is not float
        or not (type(depths) is type(intercept) is type(theta) is np.ndarray)
        or not (depths.dtype == intercept.dtype == theta.dtype == np.float64)
        or np.geterrcall() is not None
        or np.geterr()
        != {"over": "warn", "under": "ignore", "invalid": "warn", "divide": "warn"}
        or not (2.0**-64 <= target <= 2.0**64 and 2.0**-64 <= floor <= 2.0**64)
        or not depths.size
        or not np.all(_in_range(depths) | (depths == 0))
        or max(*counts.shape, counts.data.size) > np.iinfo(np.int32).max
    ):
        return None

    # Array mutation can leave SciPy's cached canonical-format flag stale.
    ptr, col = counts.indptr, counts.indices
    if (
        any(
            x.ndim != 1
            or x.dtype not in (np.int32, np.int64)
            or not x.flags.c_contiguous
            for x in (ptr, col)
        )
        or len(ptr) != counts.shape[0] + 1
        or ptr[0] != 0
        or ptr[-1] != len(col)
        or len(col) != counts.data.size
        or np.any(ptr[1:] < ptr[:-1])
        or (col.size and (col.min() < 0 or col.max() >= counts.shape[1]))
    ):
        return None
    unordered = col[1:] <= col[:-1]
    boundaries = ptr[1:-1]
    unordered[boundaries[(boundaries > 0) & (boundaries < col.size)] - 1] = False
    if np.any(unordered):
        return None
    bins = np.array_split(np.argsort(depths), min(16, depths.size))
    return np.array([b[0] for b in bins]), np.array([b[-1] for b in bins])


def zero_preserving_rows(
    bins: tuple[np.ndarray, np.ndarray],
    rate: np.ndarray,
    phi: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    target_mu: np.ndarray,
    target_variance: np.ndarray,
    floor: float,
) -> np.ndarray:
    """Bound each row's corrected value at every implicit zero before rounding."""
    low, high = bins
    # At zero the Pearson residual is -mu / max(sd, floor). Within a bin the
    # smallest mean and largest denominator give an upper bound. Reuse the
    # evaluated model arrays so the bound follows the correction's rounding.
    with np.errstate(all="ignore"):
        upper = target_mu - (mu[:, low] / np.maximum(sd[:, high], floor)) * np.sqrt(
            target_variance
        )
    valid = _in_range(rate.ravel()) & (_in_range(phi) | (phi == 0))
    return valid & np.all(upper <= 0.5, axis=1)  # rint rounds a tie to even.


def corrected_csr_block(
    values: np.ndarray,
    counts: sparse.csr_matrix,
    rows: np.ndarray,
    keep_support: np.ndarray,
) -> sparse.csr_matrix:
    """Read only observed coordinates for rows whose implicit zeros stay zero."""
    if values.size > np.iinfo(np.int32).max or not keep_support.any():
        return sparse.csr_matrix(values)
    kept = np.flatnonzero(keep_support).astype(np.int32)
    selected = rows[kept]
    if selected[-1] - selected[0] + 1 == len(selected):
        ptr = counts.indptr[selected[0] : selected[-1] + 2]
        columns = counts.indices[ptr[0] : ptr[-1]].astype(np.int32, copy=True)
        ptr = (ptr - ptr[0]).astype(np.int32, copy=False)
    else:
        gathered = counts[selected]
        ptr, columns = gathered.indptr, gathered.indices
    data = values[np.repeat(kept, np.diff(ptr)), columns]
    observed = sparse.csr_matrix(
        (data, columns, ptr), shape=(len(kept), values.shape[1])
    )
    observed.eliminate_zeros()
    if len(kept) == len(rows):
        return observed

    remaining = np.flatnonzero(~keep_support)
    full = sparse.csr_matrix(values[remaining])
    combined = sparse.vstack((observed, full), format="csr")
    order = np.empty(len(rows), dtype=np.int32)
    order[kept] = np.arange(len(kept))
    order[remaining] = np.arange(len(kept), len(rows))
    return combined[order]


class _RowModel(NamedTuple):
    rate: np.ndarray
    inverse_theta: np.ndarray
    target_mu: np.ndarray
    target_variance: np.ndarray
    keep_support: np.ndarray


def _row_model(
    rows: np.ndarray,
    block_size: int,
    intercept: np.ndarray,
    theta: np.ndarray,
    depth: np.ndarray,
    bins: tuple[np.ndarray, np.ndarray],
    target: float,
    floor: float,
) -> _RowModel:
    """Cache the model at bin endpoints for the sparse summary kernel."""
    rate = np.empty(rows.size)
    inverse_theta = np.zeros(rows.size)
    target_mu = np.empty(rows.size)
    target_variance = np.empty(rows.size)
    keep = np.empty(rows.size, dtype=bool)
    # Preserve the original exp call sizes and bound each endpoint array to 1 MiB.
    for start in range(0, rows.size, block_size):
        part = slice(start, start + block_size)
        rate[part] = np.exp(intercept[rows[part], None]).ravel()
    limit = (1 << 17) // depth.size
    for start in range(0, rows.size, limit):
        part = slice(start, start + limit)
        phi = inverse_theta[part]
        values = theta[rows[part]]
        finite = np.isfinite(values)
        phi[finite] = 1.0 / values[finite]
        r = rate[part, None]
        mu = r * depth[None, :]
        sd = mu**2
        sd *= phi[:, None]
        np.add(mu, sd, out=sd)
        np.sqrt(sd, out=sd)
        mean = r * target
        variance = mean + mean**2 * phi[:, None]
        keep[part] = zero_preserving_rows(bins, r, phi, mu, sd, mean, variance, floor)
        target_mu[part] = mean.ravel()
        target_variance[part] = variance.ravel()
    return _RowModel(rate, inverse_theta, target_mu, target_variance, keep)


def _compact_buffers(
    buffers: tuple[np.ndarray, np.ndarray], used: int
) -> tuple[np.ndarray, np.ndarray]:
    """Release unused CSR capacity without invalidating outstanding views."""
    if not used:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)
    try:
        buffers[0].resize((used,))
        buffers[1].resize((used,))
    except (ValueError, MemoryError):
        return buffers[0][:used].copy(), buffers[1][:used].copy()
    return buffers
