import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from sctpy import SCTConfig, _matrix, fit_transform


def _counts():
    data = np.ones((66, 1024), dtype=np.int32)
    data[[1, -1]] = 0
    return sparse.csr_matrix(data)


def _fit(x, **kwargs):
    return fit_transform(
        x,
        gene_names=tuple(f"g{i}" for i in range(x.shape[0])),
        cell_names=tuple(f"c{i}" for i in range(x.shape[1])),
        config=SCTConfig.r_v2(n_genes=None, n_cells=None),
        **kwargs,
    )


def test_input_fallbacks_need_no_compiler(monkeypatch):
    monkeypatch.setitem(sys.modules, "sctpy._jit_input", None)
    x = _counts()
    with pytest.raises(TypeError, match="jit_input"):
        _fit(x, jit_input=1)
    expected = _fit(x)
    with np.errstate(under="warn"):
        actual = _fit(x, jit_input=True)
    np.testing.assert_array_equal(actual.residuals, expected.residuals)
    assert _matrix._try_jit_input(x.astype(float)) is None
    assert _matrix._try_jit_input(x[:, :-1]) is None
    assert _matrix._try_jit_input(x.toarray()) is None
    x.data.flags.writeable = False
    assert _matrix._try_jit_input(x) is None
    x = _counts()
    x.indptr[3] = -1
    with pytest.raises(ValueError, match="pointers"):
        _fit(x, jit_input=True)


@pytest.mark.skipif(hasattr(np, "set_numeric_ops"), reason="Requires NumPy 2")
def test_input_compiler_missing_or_disabled(monkeypatch):
    monkeypatch.delitem(sys.modules, "sctpy._jit_input", raising=False)
    monkeypatch.setitem(sys.modules, "numba", None)
    with pytest.raises(ImportError, match=r"sct-python\[jit\]"):
        _fit(_counts(), jit_input=True)
    disabled = SimpleNamespace(config=SimpleNamespace(DISABLE_JIT=True))
    monkeypatch.setitem(sys.modules, "numba", disabled)
    with pytest.raises(RuntimeError, match="enabled"):
        _fit(_counts(), jit_input=True)


@pytest.mark.skipif(hasattr(np, "set_numeric_ops"), reason="Requires NumPy 2")
def test_jit_input_preserves_statistics_and_rejects_stale_flags():
    pytest.importorskip("numba")
    x = _counts()
    expected = _fit(x)
    actual = _fit(x, jit_input=True)
    np.testing.assert_array_equal(actual.residuals, expected.residuals)
    x.data[:] = np.arange(x.nnz) % 65535 + 1
    before = x.copy()
    ref = x.astype(float)
    stats = _matrix._matrix_statistics_with_sums(ref, validated=True)
    matrix, depth, result = _matrix._try_jit_input(x)
    assert matrix.has_canonical_format and matrix.dtype == np.float64
    np.testing.assert_array_equal(matrix.data, ref.data)
    np.testing.assert_array_equal(depth, np.asarray(ref.sum(axis=0)).ravel())
    for a, b in zip(result, stats, strict=True):
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
    for key in ("data", "indptr", "indices"):
        np.testing.assert_array_equal(getattr(x, key), getattr(before, key))
    for value in (0, -1, 65536):
        x.data[-1] = value
        assert _matrix._try_jit_input(x) is None
    x.data[-1] = 1
    x.has_canonical_format = True
    x.indices[-1] = x.indices[-2]
    assert _matrix._try_jit_input(x) is None
    x.indices[-1] = x.shape[1]
    with pytest.raises(ValueError, match="index out of bounds"):
        _fit(x, jit_input=True)
