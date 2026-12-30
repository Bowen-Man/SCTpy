"""Optional single-threaded preparation of validated CSR row blocks."""

from __future__ import annotations

import importlib

import numpy as np

try:
    numba = importlib.import_module("numba")
except ModuleNotFoundError as error:
    if error.name != "numba":
        raise
    raise ImportError(
        "JIT input preparation requires the sct-python[jit] extra"
    ) from error

if numba.config.DISABLE_JIT:
    raise RuntimeError(
        "JIT input preparation requires Numba JIT compilation to be enabled"
    )


@numba.njit(error_model="numpy", cache=False, parallel=False, fastmath=False)
def collect(
    ptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    first: int,
    stop: int,
    target: np.ndarray,
    depth: np.ndarray,
    sums: np.ndarray,
    squares: np.ndarray,
    table: np.ndarray,
    transformed: np.ndarray,
) -> bool:
    """Check each entry before indexing. Discard all outputs on a miss."""
    origin = ptr[first]
    for row in range(first, stop):
        total = np.int64(0)
        square = np.int64(0)
        previous = -1
        for i in range(ptr[row], ptr[row + 1]):
            column = indices[i]
            count = np.int64(data[i])
            if (
                column <= previous
                or column >= depth.size
                or count < 1
                or count >= table.size
            ):
                return False
            previous = column
            target[i] = count
            depth[column] += count
            total += count
            square += count * count
            transformed[i - origin] = table[count]
        sums[row] = total
        squares[row] = square
    return True
