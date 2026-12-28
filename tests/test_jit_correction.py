import sys

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse

from sctpy import SCTConfig, core, fit_transform


def _fit(**kwargs):
    counts = sparse.csr_matrix([[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1]])
    return fit_transform(
        counts,
        gene_names=("a", "b"),
        cell_names=tuple(f"c{i}" for i in range(6)),
        config=SCTConfig.r_v2(
            min_cells=3, n_genes=None, n_cells=None, residual_output="summary"
        ),
        return_corrected_umi=True,
        **kwargs,
    )


@pytest.mark.parametrize("value", [0, 1, None, "true"])
def test_jit_correction_requires_bool(value):
    with pytest.raises(TypeError, match="jit_correction"):
        _fit(jit_correction=value)


def test_small_summary_needs_no_compiler(monkeypatch):
    monkeypatch.setitem(sys.modules, "sctpy._pack", None)
    expected = _fit()
    actual = _fit(jit_correction=True)
    assert actual.residuals is None
    assert_array_equal(actual.corrected_umi.toarray(), expected.corrected_umi.toarray())
    assert_array_equal(actual.hvg_order, expected.hvg_order)


def test_missing_jit_extra_reports_install_target(monkeypatch):
    if hasattr(np, "set_numeric_ops"):
        _fit(jit_correction=True)
        return
    monkeypatch.setattr(core, "_JIT_MIN_POSITIONS", 0)
    monkeypatch.delitem(sys.modules, "sctpy._pack", raising=False)
    monkeypatch.setitem(sys.modules, "numba", None)
    with pytest.raises(ImportError, match=r"sct-python\[jit\]"):
        _fit(jit_correction=True)


@pytest.fixture
def jit_pack(monkeypatch):
    pytest.importorskip("numba", reason="Numba is an optional CPU dependency")
    if hasattr(np, "set_numeric_ops"):
        pytest.skip("NumPy with custom numeric operations uses the standard path")
    from sctpy import _pack

    monkeypatch.setattr(core, "_JIT_MIN_POSITIONS", 0)
    return _pack


def test_jit_correction_propagates_kernel_errors(monkeypatch, jit_pack):
    def fail(*args):
        raise RuntimeError("kernel failed")

    monkeypatch.setattr(jit_pack, "pack", fail)
    _fit()
    with np.errstate(under="warn"):
        _fit(jit_correction=True)
    with pytest.raises(RuntimeError, match="kernel failed"):
        _fit(jit_correction=True)


def test_jit_correction_preserves_mixed_support_and_empty_tail(monkeypatch, jit_pack):
    counts = np.zeros((4, 4))
    counts[0, 0] = 36
    counts[2, 3] = 1
    source = sparse.csr_matrix(counts)
    for buffer in (source.data, source.indices, source.indptr):
        buffer.flags.writeable = False
    options = dict(
        library_size=np.array([1.0, 4.0, 100.0, 400.0]),
        eligible=np.array([True, False, True, True]),
        intercept=np.log([0.0002, 1, 1, 0.0002]),
        theta=np.array([1.0, np.inf, np.inf, np.inf]),
        clip_range=(-1.0, 1.0),
        standard_deviation_floor=0.2,
        block_size=2,
        store_residuals=False,
        residual_dtype="float64",
        corrected_umi_depth=100.0,
    )
    expected = core._residuals_and_summary(counts, **options)
    pack = jit_pack.pack
    blocks = []

    def track(pearson, target, scale, rows, keep, *args):
        used, issue = pack(pearson, target, scale, rows, keep, *args)
        blocks.append((rows.tolist(), keep.tolist(), used))
        return used, issue

    monkeypatch.setattr(jit_pack, "pack", track)
    actual = core._residuals_and_summary(source, jit_correction=True, **options)
    assert pack.nopython_signatures
    assert blocks == [([0, 2], [True, False], 3), ([3], [True], 0)]
    assert actual[0] is None
    corrected = actual[1]
    assert corrected.has_canonical_format
    assert corrected[0, 0] == 26  # Reconstruction uses the unclipped residual.
    assert corrected[2, 0] == 90
    assert corrected[2, 3] == 0
    for field in ("indptr", "indices", "data"):
        values = getattr(corrected, field)
        assert_array_equal(values, getattr(expected[1], field))
        assert not np.shares_memory(values, getattr(source, field))
    for left, right in zip(actual[2:], expected[2:], strict=True):
        assert_array_equal(left, right)
    assert_array_equal(source.toarray(), counts)
