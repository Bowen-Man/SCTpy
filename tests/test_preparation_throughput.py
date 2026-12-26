import numpy as np
import pytest
from scipy import sparse

from sctpy import _matrix


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.float64])
@pytest.mark.parametrize("extra", [0, 3])
@pytest.mark.parametrize("borrow", [False, True])
def test_prepare_unsorted_entries_and_explicit_zeros(dtype, extra, borrow):
    x = sparse.csr_matrix(
        (np.array([1, 2, 5, extra, 6], dtype=dtype), [2, 1, 1, 0, 0], [0, 4, 5]),
        shape=(2, 3),
    )
    x.has_canonical_format = True  # Stale cached metadata must not hide duplicates.
    original = [a.copy() for a in (x.data, x.indices, x.indptr)]
    matrix, _, _, depths = _matrix.prepare_counts_with_depths(
        x,
        gene_names=["x", "y"],
        cell_names=["a", "b", "c"],
        orientation="genes_by_cells",
        borrow_csr=borrow,
    )
    assert matrix.has_canonical_format and matrix.nnz == 3 + bool(extra)
    np.testing.assert_array_equal(matrix.toarray(), [[extra, 7, 1], [6, 0, 0]])
    np.testing.assert_array_equal(depths, [6 + extra, 7, 1])
    for before, after in zip(original, (x.data, x.indices, x.indptr), strict=True):
        np.testing.assert_array_equal(before, after)


def test_blocked_row_sums_match_direct_csr_reductions():
    # Cover every positive lookup index in shuffled order across multiple blocks.
    rng = np.random.default_rng(189)
    counts = np.tile(np.arange(1, 65536, dtype=np.float64), 3)
    rng.shuffle(counts)
    x = sparse.csr_matrix(counts.reshape(-1, 15))
    sums = np.asarray(x.sum(axis=1)).ravel()
    mean, variance, detected, geometric, totals = _matrix._matrix_statistics_with_sums(
        x
    )
    np.testing.assert_array_equal(totals, sums)
    np.testing.assert_array_equal(mean, sums / 15)
    np.testing.assert_array_equal(detected, 15)
    squares, logs = _matrix._csr_transformed_sums(x, validated=True)
    for observed, op in ((squares, np.square), (logs, np.log1p)):
        expected = x.copy()
        expected.data = op(x.data)
        np.testing.assert_array_equal(
            observed, np.asarray(expected.sum(axis=1)).ravel()
        )
    np.testing.assert_array_equal(geometric, np.expm1(logs / 15))
    np.testing.assert_array_equal(variance, (squares - 15 * mean**2) / 14)


@pytest.mark.parametrize("value", [0.25, 0.0, 65536.0, 2.0**40])
def test_non_lookup_values_preserve_log1p(value):
    x = sparse.csr_matrix(np.ones((256, 256)))
    x.data[17] = value
    original = x.data.copy()
    expected = x.copy()
    expected.data = np.log1p(original)
    _, logs = _matrix._csr_transformed_sums(x)
    np.testing.assert_array_equal(logs, np.asarray(expected.sum(axis=1)).ravel())
    np.testing.assert_array_equal(x.data, original)


@pytest.mark.parametrize("borrow", [False, True])
def test_read_only_canonical_csr_ownership(borrow):
    x = sparse.csr_matrix([[1.0, 0.0, 4.0], [0.0, 2.0, 1.0]])
    for a in (x.data, x.indices, x.indptr):
        a.flags.writeable = False
    matrix, _, _, depths = _matrix.prepare_counts_with_depths(
        x,
        gene_names=["a", "b"],
        cell_names=["x", "y", "z"],
        orientation="genes_by_cells",
        borrow_csr=borrow,
    )
    np.testing.assert_array_equal(depths, [1.0, 2.0, 5.0])
    for key in ("data", "indices", "indptr"):
        assert np.shares_memory(getattr(matrix, key), getattr(x, key)) == borrow
