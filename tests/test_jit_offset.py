import sys
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse

from sctpy import SCTConfig, fit_transform
from sctpy._fit import offset_intercept


def _fit(**kwargs):
    counts = np.random.default_rng(7103).negative_binomial(1, 0.2, (12, 48))
    counts[-1] = 1
    return fit_transform(
        sparse.csr_matrix(counts),
        gene_names=tuple(f"g{i}" for i in range(12)),
        cell_names=tuple(f"c{i}" for i in range(48)),
        config=SCTConfig.r_v2(n_genes=None, n_cells=None),
        **kwargs,
    )


@pytest.mark.parametrize("value", [0, 1, None, "true"])
def test_jit_offset_requires_bool(value):
    with pytest.raises(TypeError, match="jit_offset"):
        _fit(jit_offset=value)


def test_numpy_fit_needs_no_offset_compiler(monkeypatch):
    monkeypatch.setitem(sys.modules, "sctpy._jit_offset", None)
    expected = _fit()
    actual = _fit(jit_offset=True)
    assert_array_equal(actual.raw_intercept, expected.raw_intercept)
    assert_array_equal(actual.fit_iterations, expected.fit_iterations)
    assert_array_equal(actual.residuals, expected.residuals)


def test_offset_fallbacks_do_not_load_compiler(monkeypatch):
    monkeypatch.setitem(sys.modules, "sctpy._jit_offset", None)
    y = np.array([1.0, 0.0, 4.0])
    depth = np.array([5.0, 2.0, 8.0])
    for row, phi in [(y * 0, 0.2), (y, 0.0), (y[::-1], 0.2), (y, 1e-110)]:
        expected = offset_intercept(row, depth, phi)
        assert offset_intercept(row, depth, phi, jit_offset=True) == expected
    with pytest.raises(ValueError):
        offset_intercept(y, depth[:-1], 0.2, jit_offset=True)
    with np.errstate(under="warn"):
        offset_intercept(y, depth, 0.2, jit_offset=True)
    depth.flags.writeable = False
    offset_intercept(y, depth, 0.2, jit_offset=True)


def test_offset_fallback_reports_sum_overflow_once():
    calls = []
    previous = np.seterrcall(lambda error, flag: calls.append(error))
    try:
        with (
            np.errstate(over="call", invalid="raise"),
            pytest.raises(FloatingPointError),
        ):
            y = np.full(2, np.finfo(float).max)
            offset_intercept(y, np.ones(2), 0.2, jit_offset=True)
    finally:
        np.seterrcall(previous)
    assert calls == ["overflow"]


def test_offset_compiler_missing_or_disabled(monkeypatch):
    if hasattr(np, "set_numeric_ops"):
        pytest.skip("NumPy with custom numeric operations uses the standard path")
    monkeypatch.delitem(sys.modules, "sctpy._jit_offset", raising=False)
    monkeypatch.setitem(sys.modules, "numba", None)
    with pytest.raises(ImportError, match=r"sct-python\[jit\]"):
        offset_intercept(np.ones(2), np.ones(2), 0.2, jit_offset=True)
    disabled = SimpleNamespace(config=SimpleNamespace(DISABLE_JIT=True))
    monkeypatch.setitem(sys.modules, "numba", disabled)
    with pytest.raises(RuntimeError, match="enabled"):
        offset_intercept(np.ones(2), np.ones(2), 0.2, jit_offset=True)


def test_jit_offset_preserves_terms_root_and_iterations(monkeypatch):
    pytest.importorskip("numba", reason="Numba is an optional CPU dependency")
    if hasattr(np, "set_numeric_ops"):
        pytest.skip("NumPy with custom numeric operations uses the standard path")
    from sctpy import _jit_offset

    y = np.arange(97, dtype=float) % 7
    depth = np.arange(97, dtype=float) ** 3 + 11
    for phi in (1e-14, 0.125, 1.01):
        expected = offset_intercept(y, depth, phi)
        assert offset_intercept(y, depth, phi, jit_offset=True) == expected
        assert _jit_offset.score_terms.nopython_signatures
        mu = 0.1 * depth
        terms = (y - mu) / (1.0 + phi * mu)
        assert _jit_offset.score_terms(y, depth, 0.1, phi).tobytes() == terms.tobytes()
    with pytest.raises(ValueError, match="equal lengths"):
        _jit_offset.score_terms(y, depth[:-1], 0.1, 0.2)

    def fail(*args):
        raise RuntimeError("kernel failed")

    monkeypatch.setattr(_jit_offset, "score_terms", fail)
    offset_intercept(y, depth, 0.2)
    with pytest.raises(RuntimeError, match="kernel failed"):
        offset_intercept(y, depth, 0.2, jit_offset=True)
