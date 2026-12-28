"""Optional single-threaded corrected-count packing for large CPU summaries."""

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
