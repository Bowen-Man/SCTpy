import numpy as np
import pytest
from scipy import sparse

from sctpy import _gpu_residuals as gpu
from sctpy.core import _residuals_and_summary


def _options(genes, cells):
    return dict(
        library_size=np.ones(cells),
        eligible=np.ones(genes, dtype=bool),
        intercept=np.zeros(genes),
        theta=np.full(genes, np.inf),
        clip_range=(-1.0, 1.0),
        standard_deviation_floor=0.2,
        block_size=256,
        store_residuals=True,
        residual_dtype="float64",
        corrected_umi_depth=1.0,
    )


def test_device_block_size_bounds_workspace_and_keeps_error_policy():
    options = _options(256, 32000)
    args = (
        np.arange(256),
        options["library_size"],
        options["intercept"],
        options["theta"],
    )
    size = gpu.device_block_size(*args, 256, None)
    assert 0 < size < 256 and size * 32000 <= gpu._MAX_ELEMENTS
    assert gpu.device_block_size(*args, 1, None) == 0
    with np.errstate(over="raise"):
        assert gpu.device_block_size(*args, 256, None) == 0
    options["theta"][1] = 1e-300
    assert gpu.device_block_size(*args, 256, None) == 0


@pytest.mark.parametrize("rows", [[1, 2, 3], [1, 3], [0, 3], [2]])
def test_csr_device_rows_with_gaps_and_empty_rows(cupy_device, rows):
    cp = cupy_device
    x = np.array([[1.0, 0.0, 2.0], [0.0, 4.0, 5.0], [0.0, 0.0, 0.0], [7.0, 1.0, 0.0]])
    result = gpu._device_counts(cp, sparse.csr_matrix(x), np.asarray(rows))
    np.testing.assert_array_equal(result.get(), x[rows])
    csr = gpu._host_csr(cp, result.astype(cp.int64))
    assert csr.has_canonical_format
    np.testing.assert_array_equal(csr.toarray(), x[rows])


@pytest.mark.parametrize("container", [np.asarray, sparse.csr_matrix])
@pytest.mark.parametrize("store,correct", [(True, True), (False, True), (False, False)])
def test_residual_blocks_match_host(
    cupy_device, monkeypatch, container, store, correct
):
    cp = cupy_device
    rng = np.random.default_rng(1871218)
    genes, cells = 259, 1031
    x = rng.poisson(0.2, size=(genes, cells)).astype(float)
    x[0, 0], x[2, 0] = 36.0, 0.0
    counts = container(x)
    options = _options(genes, cells)
    options["library_size"][1:] = rng.integers(2, 201, size=cells - 1)
    options["eligible"][1] = False
    options["intercept"][0] = np.log(0.0002)
    options["intercept"][3:] = rng.uniform(-10, 0, size=genes - 3)
    options["theta"][::2] = 1.0
    options["theta"][2] = np.inf
    options["corrected_umi_depth"] = 100.0 if correct else None
    options["store_residuals"] = store
    expected = _residuals_and_summary(counts, **options)
    blocks = []
    compute = gpu.ResidualBlocks.compute

    def capture(self, matrix, rows, *args):
        blocks.append(rows.size)
        return compute(self, matrix, rows, *args)

    monkeypatch.setattr(gpu.ResidualBlocks, "compute", capture)
    pool = cp.cuda.MemoryPool()
    stream = cp.cuda.Stream(non_blocking=True)
    with stream, cp.cuda.using_allocator(pool.malloc):
        actual = _residuals_and_summary(counts, **options, use_cupy=True)
        assert cp.cuda.get_current_stream() == stream
        stream.synchronize()
    assert blocks == [256, 2]
    assert pool.used_bytes() == 0
    if store:
        np.testing.assert_array_equal(actual[0], expected[0])
        assert np.isnan(actual[0][1]).all()
        assert actual[0][0, 0] == 1.0
    else:
        assert actual[0] is None
    if correct:
        assert actual[1].has_canonical_format
        assert actual[1].dtype == np.int64
        assert actual[1][0, 0] == 26  # Unclipped quotient with an SD floor.
        assert actual[1][2, 0] == 90  # An implicit zero gains a count.
        for key in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(
                getattr(actual[1], key), getattr(expected[1], key)
            )
    else:
        assert actual[1] is None
    for i in (2, 3):
        np.testing.assert_allclose(actual[i], expected[i], atol=1e-10, rtol=0)
    for i in (4, 5):
        np.testing.assert_array_equal(actual[i], expected[i])


def test_near_tie_uses_host_order_without_duplicating_counts(cupy_device, monkeypatch):
    monkeypatch.setattr(gpu, "_MIN_ELEMENTS", 1)
    compute = gpu.ResidualBlocks.compute

    def perturb(self, *args):
        values, means, variances, corrected = compute(self, *args)
        variances[1] = np.nextafter(variances[0], np.inf)
        return values, means, variances, corrected

    monkeypatch.setattr(gpu.ResidualBlocks, "compute", perturb)
    counts = sparse.csr_matrix([[1.0, 2.0], [1.0, 2.0], [0.0, 0.0]])
    opts = _options(*counts.shape)
    opts["store_residuals"] = False
    result = _residuals_and_summary(counts, use_cupy=True, **opts)
    np.testing.assert_array_equal(result[4], [0, 1, 2])
    np.testing.assert_array_equal(result[3], [0.5, 0.5, 0.0])
    np.testing.assert_array_equal(result[1].toarray(), counts.toarray())


def test_sparse_empty_and_half_even_blocks(cupy_device, monkeypatch):
    monkeypatch.setattr(gpu, "_MIN_ELEMENTS", 1)
    opts = _options(2, 4)
    opts["block_size"] = 1
    opts["library_size"][:] = 4.0
    # target + (observed - 4)/2 gives half ties, including 0.5 and 2.5.
    x = sparse.csr_matrix([[0.0, 0.0, 0.0, 0.0], [3.0, 5.0, 7.0, 9.0]])
    result = _residuals_and_summary(x, use_cupy=True, **opts)
    np.testing.assert_array_equal(result[1].toarray(), [[0, 0, 0, 0], [0, 2, 2, 4]])


@pytest.mark.parametrize("device", [False, True])
def test_corrected_int64_upper_boundary(device, request, monkeypatch):
    if device:
        request.getfixturevalue("cupy_device")
    monkeypatch.setattr(gpu, "_MIN_ELEMENTS", 1)
    opts = _options(1, 2)
    opts["corrected_umi_depth"] = 2.0**63
    opts["library_size"][:] = 2.0**63
    with pytest.raises(OverflowError, match="int64"):
        _residuals_and_summary(np.full((1, 2), 2.0**63), use_cupy=device, **opts)


@pytest.mark.parametrize("capacity", [0, 1, 4, 12])
@pytest.mark.parametrize("first", [65535, 65536, 2**53 + 1])
def test_host_correction_preserves_rows_and_integer_counts(capacity, first):
    rows = np.array([0, 2, 3, 5])
    x = np.zeros((6, 4), dtype=np.int64)
    x[0, 3] = first
    x[3, :2] = [1, 7]
    x[5, 2] = 2**40
    writer = gpu._HostCorrection(x.shape, rows, capacity)
    for row in rows:
        block = sparse.csr_matrix(x[row : row + 1])
        writer.flush()
        if block.nnz:
            writer.append(block.indptr, block.data, block.indices)
        else:
            writer.append(block.indptr)
    result = writer.finish()
    assert result.dtype == np.int64 and result.has_canonical_format
    np.testing.assert_array_equal(result.toarray(), x)


def test_host_correction_compacts_with_outstanding_views():
    writer = gpu._HostCorrection((1, 3), np.array([0]), 4)
    writer.append(np.array([0, 1]), np.array([2**53 + 1]), np.array([2]))
    writer.flush()
    values = writer.data[:]
    columns = writer.columns[:]

    result = writer.finish()

    assert values.size == columns.size == 4
    assert result.nnz == 1 and result[0, 2] == 2**53 + 1
    assert not np.shares_memory(result.data, values)
    assert not np.shares_memory(result.indices, columns)


def test_gpu_summary_rechecks_ties_with_bounded_host_blocks(cupy_device, monkeypatch):
    from sctpy import core

    x = sparse.eye(7, 65536, k=1, format="csr")
    opts = _options(*x.shape)
    opts.update(block_size=4, store_residuals=False, corrected_umi_depth=100.0)
    opts["library_size"][1:] = 100.0
    opts["eligible"][2] = False
    expected = _residuals_and_summary(x, **opts)
    completed = []
    finish = gpu._HostCorrection.finish
    dense = core.dense_gene_block
    checked = []

    def capture(self):
        result = finish(self)
        completed.append(result.nnz)
        return result

    def recheck(counts, rows):
        block = dense(counts, rows)
        assert block.nbytes <= 1 << 20
        checked.extend(rows)
        return block

    monkeypatch.setattr(gpu._HostCorrection, "finish", capture)
    monkeypatch.setattr(core, "dense_gene_block", recheck)
    actual = _residuals_and_summary(x, use_cupy=True, **opts)
    assert completed == [12]  # Each modeled row gains a count in column zero.
    np.testing.assert_array_equal(checked, np.flatnonzero(opts["eligible"]))
    assert actual[1].has_canonical_format and (actual[1] != expected[1]).nnz == 0
    for i in range(2, 6):
        np.testing.assert_array_equal(actual[i], expected[i])
