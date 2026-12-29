"""Optional single-threaded residuals and corrected-count packing for large CPU summaries."""

from __future__ import annotations

import importlib

import numpy as np

try:
    numba = importlib.import_module("numba")
except ModuleNotFoundError as error:
    if error.name != "numba":
        raise
    raise ImportError("JIT correction requires the sct-python[jit] extra") from error

if numba.config.DISABLE_JIT:
    raise RuntimeError("JIT correction requires Numba JIT compilation to be enabled")

njit = numba.njit


@njit(
    boundscheck=True, fastmath=False, parallel=False, cache=False, error_model="numpy"
)
def pack(
    pearson: np.ndarray,
    target: np.ndarray,
    scale: np.ndarray,
    rows: np.ndarray,
    keep: np.ndarray,
    ptr: np.ndarray,
    cols: np.ndarray,
    lengths: np.ndarray,
    indices: np.ndarray,
    values: np.ndarray,
) -> tuple[int, int]:
    """Fill one CSR block. Status 2 (nonfinite) outranks 1 (int64 overflow)."""
    used = 0
    issue = 0
    for r in range(rows.size):
        gene = rows[r]
        left, right = 0, pearson.shape[1]
        if keep[r]:
            left, right = ptr[gene], ptr[gene + 1]
        start = used
        for i in range(left, right):
            col = cols[i] if keep[r] else i
            residual = pearson[r, col] * scale[r]
            value = np.rint(target[r] + residual)
            if value < 0.0:
                continue
            if not np.isfinite(value):
                issue = 2
            elif value >= 2.0**63:
                issue = max(issue, 1)
            elif value > 0.0:
                indices[used] = col
                values[used] = int(value)
                used += 1
        lengths[r] = used - start
    return used, issue


@njit(error_model="numpy", cache=False, parallel=False, fastmath=False)
def standardize(
    observed: np.ndarray,
    rate: np.ndarray,
    depth: np.ndarray,
    phi: np.ndarray,
    floor: float,
    lo: float,
    hi: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute both Pearson residuals for correction and clipped values for HVGs."""
    g, n = observed.shape
    if rate.size != g or phi.size != g or depth.size != n:
        raise ValueError("incompatible model dimensions")
    raw = np.empty_like(observed)
    clipped = np.empty_like(observed)
    for i in range(g):
        r = rate[i]
        q = phi[i]
        for j in range(n):
            mu = r * depth[j]
            # Preserve separate float64 multiplications and addition.
            var = mu + (mu * mu) * q
            sd = np.sqrt(var)
            den = sd if sd > floor else floor
            residual = (observed[i, j] - mu) / den
            raw[i, j] = residual
            clipped[i, j] = lo if residual < lo else hi if residual > hi else residual
    return raw, clipped


@njit(
    boundscheck=True, fastmath=False, parallel=False, cache=False, error_model="numpy"
)
def update_observed(
    rows: np.ndarray,
    ptr: np.ndarray,
    cols: np.ndarray,
    data: np.ndarray,
    rate: np.ndarray,
    depth: np.ndarray,
    phi: np.ndarray,
    floor: float,
    lo: float,
    hi: float,
    raw: np.ndarray,
    clipped: np.ndarray,
) -> None:
    """Replace zero-count residuals at stored positions of validated CSR rows."""
    for i in range(rows.size):
        row = rows[i]
        for j in range(ptr[row], ptr[row + 1]):
            col = cols[j]
            mu = rate[i] * depth[col]
            sd = np.sqrt(mu + (mu * mu) * phi[i])
            den = sd if sd > floor else floor
            residual = ((0.0 + data[j]) - mu) / den
            raw[i, col] = residual
            clipped[i, col] = lo if residual < lo else hi if residual > hi else residual
