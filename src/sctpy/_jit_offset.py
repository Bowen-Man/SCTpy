"""Optional single-threaded host arithmetic for CuPy offset fits."""

from __future__ import annotations

import importlib

import numpy as np

try:
    numba = importlib.import_module("numba")
except ModuleNotFoundError as error:
    if error.name != "numba":
        raise
    raise ImportError(
        "JIT offset fitting requires the sct-python[jit] extra"
    ) from error

if numba.config.DISABLE_JIT:
    raise RuntimeError(
        "JIT offset fitting requires Numba JIT compilation to be enabled"
    )


@numba.njit(error_model="numpy", cache=False, parallel=False, fastmath=False)
def score_terms(
    y: np.ndarray, exposure: np.ndarray, rate: float, dispersion: float
) -> np.ndarray:
    """Return individual score terms in cell order for NumPy to sum."""
    if y.size != exposure.size:
        raise ValueError("counts and exposure must have equal lengths")
    values = np.empty_like(y)
    for i in range(y.size):
        mu = rate * exposure[i]
        values[i] = (y[i] - mu) / (1.0 + dispersion * mu)
    return values
