import numpy as np
import pytest
from scipy import sparse

from sctpy import SCTConfig, fit_transform
from sctpy._corrected import corrected_depth_bins, zero_preserving_rows
from sctpy.core import _residuals_and_summary


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_reconstruction_uses_unclipped_floored_residual(dtype):
    # Original mean 0.0002/0.02; target mean 0.02, target SD sqrt(0.0204).
    result = _residuals_and_summary(
        np.array([[36.0, 0.0]]),
        library_size=np.array([1.0, 100.0]),
        eligible=np.array([True]),
        intercept=np.log(np.array([0.0002])),
        theta=np.array([1.0]),
        clip_range=(-1.0, 1.0),
        standard_deviation_floor=0.2,
        block_size=1,
        store_residuals=True,
        residual_dtype=dtype,
        corrected_umi_depth=100.0,
    )
    residuals, corrected = result[:2]
    assert residuals[0, 0] == 1.0
    # round(0.02 + (36 - 0.0002) / 0.2 * sqrt(0.0204)) = 26.
    np.testing.assert_array_equal(corrected.toarray(), [[26, 0]])


def test_v2_poisson_intercept_uses_eligible_gene_total():
    counts = np.array([[1, 1, 1, 1], [0, 2, 0, 8], [100, 0, 0, 0]])
    result = fit_transform(
        counts,
        gene_names=("constant", "burst", "excluded"),
        cell_names=("a", "b", "c", "d"),
        config=SCTConfig.r_v2(min_cells=2, n_genes=None, n_cells=None),
    )
    assert result.poisson_gene[0] and not result.eligible_gene[2]
    assert result.regularized_intercept[0] == pytest.approx(np.log(4 / 14))
    np.testing.assert_array_equal(result.library_size, [101, 3, 1, 9])


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_corrected_sparse_rows_keep_new_counts_and_original_row_order(dtype):
    counts = np.array([[2, 0, 0, 1], [0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 2, 0]])
    options = dict(
        library_size=np.array([1.0, 4.0, 16.0, 64.0]),
        eligible=np.array([True, False, True, True]),
        intercept=np.log([1 / 64, 1, 1, 1 / 64]),
        theta=np.full(4, np.inf),
        clip_range=(-3.0, 3.0),
        standard_deviation_floor=0.2,
        block_size=4,
        store_residuals=True,
        residual_dtype=dtype,
        corrected_umi_depth=4.0,
    )
    source = sparse.csr_matrix(counts)
    expected = _residuals_and_summary(counts, **options)[1]
    actual = _residuals_and_summary(source, **options)[1]
    assert actual.has_canonical_format
    assert actual[2, 0] == 2  # An implicit zero acquires a positive count.
    assert actual[0, 3] == 0  # An observed count rounds to zero.
    for key in ("indptr", "indices", "data"):
        x, y = getattr(actual, key), getattr(expected, key)
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)
        assert not np.shares_memory(x, getattr(source, key))
    np.testing.assert_array_equal(source.toarray(), counts)


def test_corrected_zero_bound_uses_round_to_even():
    target = np.array([np.nextafter(0.5, 0.0), 0.5, np.nextafter(0.5, 1.0)])[:, None]
    zero = np.zeros_like(target)
    flags = zero_preserving_rows(
        (np.array([0]), np.array([0])),
        target,
        zero.ravel(),
        zero,
        zero,
        target,
        target,
        0.2,
    )
    np.testing.assert_array_equal(flags, [True, True, False])


def test_corrected_depth_bins_decline_stale_csr_order():
    counts = sparse.csr_matrix([[2.0, 1.0], [0.0, 1.0]])
    assert counts.has_canonical_format
    counts.indices[0] = counts.indices[1]
    assert (
        corrected_depth_bins(counts, np.ones(2), np.zeros(2), np.ones(2), 1.0, 0.2)
        is None
    )
