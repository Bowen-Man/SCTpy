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


def test_two_workers_require_prepared_input_for_jit_correction(monkeypatch, jit_pack):
    from threading import current_thread

    # Reach the input JIT threshold with eight overdispersed genes.
    data = np.ones((64, 1024), dtype=np.int32)
    for i in range(8):
        data[i, i::8] += 8 + i
    counts = sparse.csr_matrix(data)
    options = dict(
        gene_names=tuple(f"g{i}" for i in range(64)),
        cell_names=tuple(f"c{i}" for i in range(1024)),
        config=SCTConfig.r_v2(
            n_genes=None, n_cells=None, cox_reid_batch_size=5, residual_output="summary"
        ),
        cox_reid_workers=2,
        return_corrected_umi=True,
        jit_correction=True,
    )
    caller = current_thread()
    workers = []
    solver = core.fit_cox_reid_offset_batch

    def solve(block, exposure):
        workers.append(current_thread())
        return solver(block, exposure)

    def fail(*args):
        assert current_thread() is caller
        assert len(workers) == 2
        assert all(not worker.is_alive() for worker in workers)
        raise RuntimeError("pack reached")

    expected = fit_transform(counts, **options)
    actual = fit_transform(counts, jit_input=True, **options)
    assert_array_equal(actual.corrected_umi.toarray(), expected.corrected_umi.toarray())
    assert_array_equal(actual.hvg_order, expected.hvg_order)
    monkeypatch.setattr(jit_pack, "pack", fail)
    fit_transform(counts, **options)
    fit_transform(counts.astype(float), jit_input=True, **options)
    with np.errstate(under="warn"):
        fit_transform(counts, jit_input=True, **options)
    monkeypatch.setattr(core, "fit_cox_reid_offset_batch", solve)
    with pytest.raises(RuntimeError, match="pack reached"):
        fit_transform(counts, jit_input=True, **options)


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


def test_standardize_preserves_pearson_and_clipping_bits(jit_pack):
    depth = np.resize([0.0, 1.0, 0.25, 2.0**-64, 2.0**64, 7.0], 97)
    depth.flags.writeable = False
    observed = np.resize([0.0, 36.0, 1.0, 0.0, 1.0], (3, depth.size))
    rate = np.array([0.0002, 0.3, 1.0])
    phi = np.array([1.0, 2.0**-56, 0.0])
    mu = rate[:, None] * depth
    sd = np.sqrt(mu + mu**2 * phi[:, None])
    expected = (observed - mu) / np.maximum(sd, 0.2)
    raw, clipped = jit_pack.standardize(observed, rate, depth, phi, 0.2, -1.0, 2.0)
    assert jit_pack.standardize.nopython_signatures
    assert_array_equal(raw.view(np.uint64), expected.view(np.uint64))
    assert_array_equal(
        clipped.view(np.uint64), np.clip(expected, -1, 2).view(np.uint64)
    )
    with pytest.raises(ValueError):
        jit_pack.standardize(observed, rate, depth[:-1], phi, 0.2, -1.0, 2.0)


def test_standardize_preserves_depth_bins_and_fallbacks(monkeypatch, jit_pack):
    depth = np.arange(1.0, 34.0)[::-1].copy()
    counts = np.zeros((2, depth.size))
    counts[0, -1] = 36
    counts[1, 0] = 1
    source = sparse.csr_matrix(counts)
    options = dict(
        eligible=np.ones(2, dtype=bool),
        intercept=np.log([0.0002, 1.0]),
        theta=np.array([1.0, np.inf]),
        standard_deviation_floor=0.2,
        block_size=2,
        store_residuals=False,
        residual_dtype="float64",
        corrected_umi_depth=100.0,
    )
    standardize = jit_pack.standardize
    calls = []

    def track(*args):
        calls.append(args[0].shape)
        return standardize(*args)

    monkeypatch.setattr(jit_pack, "standardize", track)
    for library, clip in (
        (depth, (-1.0, 1.0)),
        (np.repeat(depth, 2)[::2], (-1.0, 1.0)),
        (depth, (0.0, 1.0)),
    ):
        options.update(library_size=library, clip_range=clip)
        expected = core._residuals_and_summary(counts, **options)
        actual = core._residuals_and_summary(source, jit_correction=True, **options)
        assert actual[1].has_canonical_format
        assert actual[1][0, -1] == 26
        assert actual[1][1, -1] == 90
        for key in ("data", "indices", "indptr"):
            assert_array_equal(getattr(actual[1], key), getattr(expected[1], key))
        for left, right in zip(actual[2:], expected[2:], strict=True):
            assert_array_equal(left, right)
    assert calls == [counts.shape]


def test_sparse_standardization_uses_only_modeled_rows(monkeypatch, jit_pack):
    update = jit_pack.update_observed
    calls = []

    def track(rows, *args):
        calls.append(rows.tolist())
        return update(rows, *args)

    monkeypatch.setattr(jit_pack, "update_observed", track)
    # Eight stored values cost exactly one scan for either index width.
    for dtype, cells in ((np.int32, 9), (np.int64, 10)):
        for stored in (7, 8):
            counts = np.zeros((5, cells))
            counts[1] = 1.0
            counts[4, :stored] = np.arange(1, stored + 1)
            source = sparse.csr_matrix(counts)
            source.indices = source.indices.astype(dtype)
            source.indptr = source.indptr.astype(dtype)
            for buf in (source.data, source.indices, source.indptr):
                buf.flags.writeable = False
            options = dict(
                library_size=np.arange(1.0, cells + 1),
                eligible=np.array([True, False, True, True, True]),
                intercept=np.linspace(-4.0, 0.0, 5),
                theta=np.array([1.0, 1.0, np.inf, 2.0**55, 1.0]),
                clip_range=(-1.0, 1.0),
                standard_deviation_floor=0.2,
                block_size=3,
                store_residuals=False,
                residual_dtype="float64",
                corrected_umi_depth=2.0,
            )
            calls.clear()
            expected = core._residuals_and_summary(counts, **options)
            actual = core._residuals_and_summary(source, jit_correction=True, **options)
            assert calls == ([[0, 2, 3], [4]] if stored == 7 else [])
            assert actual[1].has_canonical_format
            for key in ("data", "indices", "indptr"):
                assert_array_equal(getattr(actual[1], key), getattr(expected[1], key))
            for left, right in zip(actual[2:], expected[2:], strict=True):
                assert_array_equal(left, right)
            assert_array_equal(source.toarray(), counts)


@pytest.mark.parametrize(
    ("case", "nnz"), [("grow", 55), ("shrink", 45), ("empty", 0), ("no_cache", 54)]
)
def test_sparse_correction_capacity(monkeypatch, jit_pack, case, nnz):
    counts = np.zeros((9, 32))
    counts[:, :6] = 1.0
    source = sparse.csr_matrix(counts)
    depth = np.ones(32)
    rate = np.ones(9)
    if case == "grow":
        depth[-1] = 0.0  # Only the last row rounds this implicit zero up.
        rate[:-1] = 0.1
    elif case == "shrink":
        depth[5] = 16.0
    elif case == "empty":
        rate[:] = 0.1
    options = dict(
        library_size=depth,
        eligible=np.ones(9, dtype=bool),
        intercept=np.log(rate),
        theta=np.full(9, np.inf),
        clip_range=(-1.0, 1.0),
        standard_deviation_floor=0.2,
        block_size=1,
        store_residuals=False,
        residual_dtype="float64",
        corrected_umi_depth=0.01 if case == "empty" else 1.0,
    )
    expected = core._residuals_and_summary(counts, **options)
    model = core._row_model
    pack = jit_pack.pack
    calls = []
    held = []

    def build(*args):
        calls.append(True)
        if case == "no_cache":
            raise MemoryError
        return model(*args)

    def track(*args):
        # Keep only the value view alive so the column buffer can still shrink.
        if case == "shrink" and not held:
            held.append(args[-1])
        return pack(*args)

    monkeypatch.setattr(core, "_row_model", build)
    monkeypatch.setattr(jit_pack, "pack", track)
    actual = core._residuals_and_summary(source, jit_correction=True, **options)
    assert calls == [True]
    if case == "shrink":
        assert held[0].base is not None and held[0].size == source.nnz
    assert actual[1].has_canonical_format and actual[1].nnz == nnz
    for key in ("data", "indices", "indptr"):
        result = getattr(actual[1], key)
        reference = getattr(expected[1], key)
        assert_array_equal(result, reference)
        assert result.strides == reference.strides
    for left, right in zip(actual[2:], expected[2:], strict=True):
        assert_array_equal(left, right)
    assert_array_equal(source.toarray(), counts)
