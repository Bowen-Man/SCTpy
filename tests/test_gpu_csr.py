import numpy as np
import pytest
from scipy import sparse

from sctpy._gpu_residuals import _device_counts, _host_csr


def test_gpu_indices_are_bounded_before_allocation(monkeypatch):
    from sctpy import _gpu_residuals

    monkeypatch.setattr(_gpu_residuals, "_MAX_ELEMENTS", 3)
    with pytest.raises(ValueError, match="workspace limit"):
        _host_csr(None, np.empty((4, 1), dtype=np.int64))
    with pytest.raises(ValueError, match="workspace limit"):
        _device_counts(None, sparse.csr_matrix((2, 2)), np.arange(2))


@pytest.mark.parametrize("width", [1, 31, 32, 33, 255, 256, 257, 65537])
def test_gpu_csr_warp_boundaries(cupy_device, width):
    cp = cupy_device
    rng = np.random.default_rng(1891227)
    values = rng.integers(0, 4, (9, width), dtype=np.int64)
    values[1] = 0
    values[2, -1] = 2**40
    values[3:7] = 1
    source = sparse.csr_matrix(values)
    source.indices = source.indices.astype(np.int64)
    source.indptr = source.indptr.astype(np.int64)
    with cp.cuda.Stream(non_blocking=True):
        for rows in (np.array([0, 1, 2, 3, 4]), np.array([8, 2, 1, 2])):
            dense = _device_counts(cp, source, rows)
            np.testing.assert_array_equal(dense.get(), values[rows])
            actual = _host_csr(cp, dense.astype(cp.int64))
            expected = source[rows]
            assert actual.has_canonical_format
            for key in ("data", "indices", "indptr"):
                np.testing.assert_array_equal(
                    getattr(actual, key), getattr(expected, key)
                )


@pytest.mark.parametrize(
    "maximum, dtype",
    [(65535, np.uint16), (65536, np.int64), (np.iinfo(np.int64).max, np.int64)],
)
def test_gpu_csr_lossless_transfer_with_odd_nnz(cupy_device, maximum, dtype):
    cp = cupy_device
    x = np.zeros((3, 65537), dtype=np.int64)
    x[0, 31:33] = [7, 2]
    x[-1, -1] = maximum
    with cp.cuda.Stream(non_blocking=True):
        result = _host_csr(cp, cp.asarray(x))
    assert result.dtype == dtype and result.has_canonical_format
    np.testing.assert_array_equal(result.toarray(), x)


def test_gpu_csr_overflow_after_empty_warps(cupy_device):
    cp = cupy_device
    x = cp.zeros((3, 97), dtype=cp.int64)
    assert _host_csr(cp, x).nnz == 0
    x[0, 0] = 65536
    x[-1, -1] = -1
    with pytest.raises(OverflowError, match="int64"):
        _host_csr(cp, x)
