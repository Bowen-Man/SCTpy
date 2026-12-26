import numpy as np
import pytest
from scipy import sparse

from sctpy import SCTConfig, _matrix, fit_transform


def _fit(counts: object, **kwargs: object) -> object:
    return fit_transform(
        counts,
        gene_names=("g0", "g1"),
        cell_names=("c0", "c1"),
        config=SCTConfig(min_cells=1, n_genes=None, n_cells=None),
        **kwargs,
    )


@pytest.mark.parametrize(
    ("counts", "message"),
    [
        (np.array([[1.0, -1.0], [0.0, 2.0]]), "nonnegative"),
        (np.array([[1.5, 0.0], [0.0, 2.0]]), "integer-valued"),
        (np.array([[np.nan, 1.0], [1.0, 1.0]]), "finite"),
    ],
)
def test_invalid_count_values_are_rejected(counts: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _fit(counts)


def test_sparse_input_is_validated() -> None:
    counts = sparse.csr_matrix(np.array([[1.0, 0.25], [0.0, 2.0]]))
    with pytest.raises(ValueError, match="integer-valued"):
        _fit(counts)


def test_sparse_duplicate_entries_cannot_hide_negative_counts() -> None:
    counts = sparse.coo_matrix(([-1.0, 2.0, 1.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2))
    with pytest.raises(ValueError, match="nonnegative"):
        _fit(counts)


@pytest.mark.parametrize("container", [sparse.coo_matrix, sparse.coo_array])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize(
    "dtype, a, b", [(np.uint8, 200, 100), (np.int8, 100, 100), (np.float32, 2**24, 1)]
)
def test_coo_duplicates_sum_in_float64(container, transpose, dtype, a, b):
    data = np.array([a, b, 3, 4], dtype=dtype)
    counts = container((data, ([0, 0, 1, 1], [1, 1, 0, 2])), shape=(2, 3))
    matrix, _, _, depths = _matrix.prepare_counts_with_depths(
        counts.T if transpose else counts,
        gene_names=["x", "y"],
        cell_names=["a", "b", "c"],
        orientation="cells_by_genes" if transpose else "genes_by_cells",
    )
    assert matrix.has_canonical_format and matrix.dtype == np.float64
    np.testing.assert_array_equal(matrix.toarray(), [[0, a + b, 0], [3, 0, 4]])
    np.testing.assert_array_equal(depths, [3, a + b, 4])
    np.testing.assert_array_equal(counts.data, [a, b, 3, 4])


@pytest.mark.parametrize("container", [sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize(
    "data, error",
    [
        ([-1, 2, 1], "nonnegative"),
        ([0.5, 0.5, 1], "integer-valued"),
        ([0.5, -1, np.inf], "finite"),
        ([0.5, -1, 2], "nonnegative"),
    ],
)
def test_compressed_entries_checked_before_coalescing(
    monkeypatch, container, data, error
):
    monkeypatch.setattr(_matrix, "_BLOCK_NNZ", 1)
    counts = container((data, [0, 0, 1], [0, 2, 3]), shape=(2, 2))
    with pytest.raises(ValueError, match=error):
        _fit(counts)


def test_invalid_csr_coordinates_rejected():
    counts = sparse.csr_matrix(np.eye(2))
    counts.indices[-1] = 2
    with pytest.raises(ValueError, match="out of bounds"):
        _fit(counts)
    counts.indptr[-1] = 0
    with pytest.raises(ValueError, match="pointers"):
        _fit(counts)


def test_unfiltered_csr_median_propagates_nan():
    counts = sparse.csr_matrix([[1.0, 1.0, np.nan]])
    assert np.isnan(_matrix.global_nonzero_median(counts))


@pytest.mark.parametrize("transpose", [True, False])
def test_sparse_preparation_preserves_input_and_float64_depths(transpose):
    counts = sparse.csr_matrix(
        (np.array([7, 2**31 - 1, 0, 1, 1], dtype=np.int32), [1, 0, 1, 0, 1], [0, 4, 5]),
        shape=(2, 2),
    )
    original = [a.copy() for a in (counts.data, counts.indices, counts.indptr)]
    matrix, _, _, depths = _matrix.prepare_counts_with_depths(
        counts.T if transpose else counts,
        gene_names=["x", "y"],
        cell_names=["a", "b"],
        orientation="cells_by_genes" if transpose else "genes_by_cells",
    )
    assert matrix.has_canonical_format and matrix.nnz == 3
    np.testing.assert_array_equal(depths, [2**31, 8])
    for a, b in zip(
        original, (counts.data, counts.indices, counts.indptr), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_csr_stats_match_full_row_reductions(monkeypatch):
    monkeypatch.setattr(_matrix, "_BLOCK_NNZ", 3)
    rng = np.random.default_rng(188)
    x = rng.integers(0, 2**32, size=(11, 39)).astype(np.float64)
    x[[0, 3, 6, 7, 10]] = 0
    x[[1, 2, 4], 1:] = 0
    counts = sparse.csr_matrix(x)
    squares, logs = _matrix._csr_transformed_sums(counts)
    for result, operation in ((squares, np.square), (logs, np.log1p)):
        reference = counts.copy()
        reference.data = operation(counts.data)
        np.testing.assert_array_equal(result, np.asarray(reference.sum(axis=1)).ravel())
    np.testing.assert_array_equal(counts.toarray(), x)


@pytest.mark.parametrize("rows", [None, [1, 3], [0, 2], [1, 2, 3], [2], []])
def test_csr_median_keeps_both_middle_ranks(monkeypatch, rows):
    monkeypatch.setattr(_matrix, "_BLOCK_NNZ", 2)
    counts = sparse.csr_matrix(
        [[1.0, 1.0, 1.0], [1.0, 3.0, 0.0], [0.0] * 3, [1.0, 2**40, 0.0]]
    )
    eligible = None if rows is None else np.isin(np.arange(4), rows)
    data = counts.data.copy()
    selected = data if eligible is None else counts[eligible].data
    expected = float(np.median(selected)) if selected.size else 0.0
    assert _matrix.global_nonzero_median(counts, eligible=eligible) == expected
    np.testing.assert_array_equal(counts.data, data)


def test_zero_library_cell_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive library size"):
        _fit(np.array([[1, 0], [2, 0]]))


def test_duplicate_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="gene_names must be unique"):
        fit_transform(
            np.ones((2, 2), dtype=int),
            gene_names=("g", "g"),
            cell_names=("c0", "c1"),
            config=SCTConfig(min_cells=1, n_genes=None, n_cells=None),
        )


def test_unknown_orientation_is_rejected() -> None:
    with pytest.raises(ValueError, match="orientation"):
        _fit(np.ones((2, 2), dtype=int), matrix_orientation="unknown")  # type: ignore[arg-type]


def test_unknown_dispersion_regularization_is_rejected() -> None:
    with pytest.raises(ValueError, match="dispersion_regularization"):
        SCTConfig(dispersion_regularization="unknown")  # type: ignore[arg-type]


def test_unknown_fit_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="fit_method"):
        SCTConfig(fit_method="unknown")  # type: ignore[arg-type]


def test_unknown_regularization_support_is_rejected() -> None:
    with pytest.raises(ValueError, match="regularization_support"):
        SCTConfig(regularization_support="unknown")  # type: ignore[arg-type]


def test_unknown_regularization_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="regularization_method"):
        SCTConfig(regularization_method="unknown")  # type: ignore[arg-type]


def test_unknown_theta_postprocess_is_rejected() -> None:
    with pytest.raises(ValueError, match="theta_postprocess"):
        SCTConfig(theta_postprocess="unknown")  # type: ignore[arg-type]


def test_unknown_residual_output_is_rejected() -> None:
    with pytest.raises(ValueError, match="residual_output"):
        SCTConfig(residual_output="unknown")  # type: ignore[arg-type]


def test_unknown_residual_dtype_is_rejected() -> None:
    with pytest.raises(ValueError, match="residual_dtype"):
        SCTConfig(residual_dtype="float16")  # type: ignore[arg-type]


@pytest.mark.parametrize("depth", [0.0, -1.0, np.inf, np.nan])
def test_corrected_umi_depth_is_explicit_and_positive(depth: float) -> None:
    with pytest.raises(ValueError, match="corrected_umi_depth"):
        _fit(
            np.ones((2, 2), dtype=int),
            return_corrected_umi=True,
            corrected_umi_depth=depth,
        )
    with pytest.raises(ValueError, match="requires return_corrected_umi"):
        _fit(
            np.ones((2, 2), dtype=int),
            corrected_umi_depth=1.0,
        )


def test_r_v2_preset_is_fixed_and_sampling_is_configurable() -> None:
    config = SCTConfig.r_v2(
        min_cells=7,
        n_genes=None,
        n_cells=500,
        seed=42,
        residual_block_size=64,
    )

    assert config.statistical_mode == "r_v2"
    assert config.min_cells == 7
    assert config.n_genes is None
    assert config.n_cells == 500
    assert config.seed == 42
    assert config.residual_block_size == 64
    assert config.fit_method == "cox_reid"
    assert config.cox_reid_gene_bin_size == 500
    assert config.cox_reid_batch_size == 64
    assert config.dispersion_regularization == "sct_v2"
    assert config.regularization_method == "r_stats"
    assert config.regularization_support == "clamp"
    assert config.theta_postprocess == "moment_ratio"
    assert config.theta_moment_ratio_threshold == 1.0e-3


def test_statistical_modes_do_not_change_the_default_path() -> None:
    assert SCTConfig().statistical_mode == "native"
    assert SCTConfig(fit_method="cox_reid").statistical_mode == "experimental"
    assert SCTConfig.r_v2().statistical_mode == "r_v2"
    assert SCTConfig.r_v2().clip_range is None
    assert SCTConfig.r_v2() == SCTConfig(
        fit_method="cox_reid",
        cox_reid_gene_bin_size=500,
        cox_reid_batch_size=64,
        dispersion_regularization="sct_v2",
        regularization_method="r_stats",
        regularization_support="clamp",
        theta_postprocess="moment_ratio",
    )


def test_cox_reid_gene_bin_size_is_explicit_and_validated() -> None:
    assert SCTConfig(fit_method="cox_reid").cox_reid_gene_bin_size is None
    assert (
        SCTConfig(fit_method="cox_reid", cox_reid_gene_bin_size=500).statistical_mode
        == "experimental"
    )
    with pytest.raises(ValueError, match="cox_reid_gene_bin_size"):
        SCTConfig(cox_reid_gene_bin_size=0)
    with pytest.raises(ValueError, match="cox_reid_batch_size"):
        SCTConfig(cox_reid_batch_size=0)


@pytest.mark.parametrize(
    ("keyword", "message"),
    [
        ({"batch": np.array([0, 1])}, "batch models"),
        ({"covariates": np.ones((2, 1))}, "additional covariates"),
    ],
)
def test_unsupported_features_fail_explicitly(
    keyword: dict[str, object], message: str
) -> None:
    with pytest.raises(NotImplementedError, match=message):
        _fit(np.ones((2, 2), dtype=int), **keyword)
