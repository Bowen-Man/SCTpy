import numpy as np
import pytest
from scipy import sparse

from sctpy import core


@pytest.mark.parametrize("shape", [(47, 4097), (4, 131073)])
@pytest.mark.parametrize("target", [None, 800.0])
def test_bounded_cpu_blocks_preserve_full_rows(monkeypatch, shape, target):
    genes, cells = shape
    rng = np.random.default_rng(1891227)
    counts = rng.poisson(0.06, size=shape).astype(np.float64)
    source = sparse.csr_matrix(counts)
    options = dict(
        library_size=rng.integers(50, 1600, cells).astype(np.float64),
        eligible=np.arange(genes) % 5 != 0,
        intercept=np.linspace(-12.0, -5.0, genes),
        theta=np.where(np.arange(genes) % 2, 1.2, np.inf),
        clip_range=(-1.0, 2.0),
        standard_deviation_floor=0.2,
        block_size=128,
        store_residuals=True,
        residual_dtype="float64",
        corrected_umi_depth=target,
    )
    # Strict floating-point policy keeps the original unsplit host block.
    with np.errstate(all="raise"):
        expected = core._residuals_and_summary(counts, **options)

    blocks = []
    original = core.dense_gene_block

    def track(matrix, rows):
        blocks.append(rows.size)
        return original(matrix, rows)

    monkeypatch.setattr(core, "dense_gene_block", track)
    actual = core._residuals_and_summary(source, **options)
    assert len(blocks) > 1
    assert max(blocks) * cells <= max(cells, 1 << 17)
    for left, right in zip(actual, expected, strict=True):
        if left is None:
            assert right is None
        elif sparse.issparse(left):
            assert left.has_canonical_format
            for field in ("indptr", "indices", "data"):
                np.testing.assert_array_equal(
                    getattr(left, field), getattr(right, field)
                )
        else:
            np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(source.toarray(), counts)
