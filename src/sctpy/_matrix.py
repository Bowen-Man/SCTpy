from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, Literal, cast

import numpy as np
from scipy import sparse

MatrixOrientation = Literal["genes_by_cells", "cells_by_genes"]
CountMatrix = np.ndarray | sparse.csr_matrix
_Statistics = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
_BLOCK_NNZ = 1 << 20
_LOG_TABLE_SIZE = 1 << 16


def _validate_count_values(values: np.ndarray) -> bool:
    """Validate raw counts and report whether all stored values are positive."""
    if values.dtype.kind not in "iuf":
        raise TypeError("counts must contain real numeric values")
    if values.dtype.kind in "iu":
        minimum = values.min() if values.size else 0
        if minimum < 0:
            raise ValueError("counts must be nonnegative")
        return bool(minimum > 0)

    # Bound temporary arrays while preserving error priority across blocks.
    negative = fractional = False
    positive = True
    for block in np.nditer(
        values,
        flags=["external_loop", "buffered", "zerosize_ok"],
        buffersize=_BLOCK_NNZ,
    ):
        chunk = np.asarray(block)
        if not np.all(np.isfinite(chunk)):
            raise ValueError("counts must be finite")
        minimum = chunk.min()
        negative = negative or bool(minimum < 0)
        positive = positive and bool(minimum > 0)
        fractional = fractional or not np.all(chunk == np.floor(chunk))
    if negative:
        raise ValueError("counts must be nonnegative")
    if fractional:
        raise ValueError("counts must be integer-valued raw UMI counts")
    return positive


def _validate_names(
    names: Sequence[str], *, expected: int, kind: str
) -> tuple[str, ...]:
    values = tuple(names)
    if len(values) != expected:
        raise ValueError(f"{kind}_names has length {len(values)}; expected {expected}")
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{kind}_names must contain non-empty strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{kind}_names must be unique")
    return values


def prepare_counts(
    counts: object,
    *,
    gene_names: Sequence[str],
    cell_names: Sequence[str],
    orientation: MatrixOrientation,
) -> tuple[CountMatrix, tuple[str, ...], tuple[str, ...]]:
    """Validate counts and return a float64 genes-by-cells matrix."""
    matrix, genes, cells, _ = prepare_counts_with_depths(
        counts, gene_names=gene_names, cell_names=cell_names, orientation=orientation
    )
    return matrix, genes, cells


def prepare_counts_with_depths(
    counts: object,
    *,
    gene_names: Sequence[str],
    cell_names: Sequence[str],
    orientation: MatrixOrientation,
    borrow_csr: bool = False,
) -> tuple[CountMatrix, tuple[str, ...], tuple[str, ...], np.ndarray]:
    if orientation not in ("genes_by_cells", "cells_by_genes"):
        raise ValueError("orientation must be 'genes_by_cells' or 'cells_by_genes'")

    if sparse.issparse(counts):
        sparse_counts = cast(Any, counts)
        matrix = sparse_counts.T if orientation == "cells_by_genes" else sparse_counts
        if matrix.ndim != 2:
            raise ValueError("counts must be a two-dimensional matrix")
        all_positive = False
        if matrix.format in ("csr", "csc"):
            # Validate raw entries before coalescing. Avoid materializing COO rows.
            major, width = (
                matrix.shape if matrix.format == "csr" else matrix.shape[::-1]
            )
            ptr = matrix.indptr
            if (
                ptr.size != major + 1
                or ptr[0] != 0
                or ptr[-1] > min(matrix.indices.size, matrix.data.size)
                or np.any(ptr[1:] < ptr[:-1])
            ):
                raise ValueError("invalid compressed count pointers")
            indices = matrix.indices[: matrix.nnz]
            if indices.size and (indices.min() < 0 or indices.max() >= width):
                raise ValueError("sparse count index out of bounds")
            all_positive = _validate_count_values(matrix.data[: matrix.nnz])
        else:
            _validate_count_values(np.asarray(sparse_counts.tocoo(copy=False).data))
        # A single internal sparse representation keeps matrix/array and format
        # differences out of the numerical core.
        if type(matrix) is sparse.csr_matrix:
            # Reconstruct the wrapper so stale caller flags cannot hide a
            # duplicate. Borrow buffers only for the read-only fitting path.
            borrow = (
                borrow_csr
                and all_positive
                and all(
                    a.flags.c_contiguous and a.flags.aligned
                    for a in (matrix.data, matrix.indices, matrix.indptr)
                )
            )
            matrix = sparse.csr_matrix(
                (matrix.data, matrix.indices, matrix.indptr),
                shape=matrix.shape,
                dtype=np.float64,
                copy=not borrow,
            )
            if borrow and not matrix.has_canonical_format:
                matrix = matrix.copy()
        elif matrix.format == "coo":
            # COO conversion sums duplicates before a CSR constructor's dtype
            # conversion. Promote the raw values first to avoid overflow.
            data = matrix.data.astype(np.float64, copy=False)
            matrix = sparse.csr_matrix(
                (data, (matrix.row, matrix.col)), shape=matrix.shape
            )
        else:
            matrix = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
        if not matrix.has_canonical_format:
            matrix.sum_duplicates()
        # Coalescing strictly positive raw entries cannot introduce zeros.
        if not all_positive:
            matrix.eliminate_zeros()
        prepared: CountMatrix = matrix
    else:
        array = np.asarray(counts)
        if array.ndim != 2:
            raise ValueError("counts must be a two-dimensional matrix")
        if orientation == "cells_by_genes":
            array = array.T
        _validate_count_values(array)
        prepared = np.asarray(array, dtype=np.float64, order="C")

    genes, cells = prepared.shape
    checked_genes = _validate_names(gene_names, expected=genes, kind="gene")
    checked_cells = _validate_names(cell_names, expected=cells, kind="cell")
    if genes == 0 or cells == 0:
        raise ValueError("counts must contain at least one gene and one cell")

    library_size = np.asarray(prepared.sum(axis=0), dtype=np.float64).ravel()
    if np.any(library_size <= 0):
        bad = np.flatnonzero(library_size <= 0)
        raise ValueError(
            "every cell must have positive library size; zero-count cell indices: "
            f"{bad.tolist()}"
        )
    return prepared, checked_genes, checked_cells, library_size


def _csr_capacity(lengths: np.ndarray) -> int:
    # A single long row may exceed the target. Never split a reduction.
    return max(min(_BLOCK_NNZ, 1 << 17), int(lengths.max(initial=0)))


def _log_table(nnz: int, capacity: int) -> np.ndarray | None:
    if nnz < _LOG_TABLE_SIZE or 2 * capacity + _LOG_TABLE_SIZE > _BLOCK_NNZ:
        return None
    return np.log1p(np.arange(_LOG_TABLE_SIZE, dtype=np.float64))


def _csr_blocks(
    ptr: np.ndarray, lengths: np.ndarray, capacity: int
) -> Iterator[tuple[np.ndarray, int, int]]:
    rows = np.flatnonzero(lengths)
    ends = ptr[rows + 1]
    first = 0
    while first < rows.size:
        start = int(ptr[rows[first]])
        stop = int(np.searchsorted(ends, start + capacity, side="right"))
        yield rows[first:stop], start, int(ends[stop - 1])
        first = stop


def _try_jit_input(
    counts: object,
) -> tuple[sparse.csr_matrix, np.ndarray, _Statistics] | None:
    """Fuse validation and row moments for the integer CSR borrowing path."""
    if (
        type(counts) is not sparse.csr_matrix
        or hasattr(np, "set_numeric_ops")
        or np.geterrcall() is not None
        or np.geterr()
        != {"over": "warn", "under": "ignore", "invalid": "warn", "divide": "warn"}
    ):
        return None
    ptr, indices, data = counts.indptr, counts.indices, counts.data
    genes, cells = counts.shape
    if not all(
        type(a) is np.ndarray and a.dtype == np.int32 and a.ndim == 1 and a.flags.carray
        for a in (ptr, indices, data)
    ):
        return None
    if (
        genes < 1
        or not 2 <= cells <= data.size
        or ptr.size != genes + 1
        or ptr[0] != 0
        or ptr[-1] != data.size
        or data.size != indices.size
        or np.any(ptr[1:] < ptr[:-1])
    ):
        return None
    lengths = np.diff(ptr)
    capacity = _csr_capacity(lengths)
    table = _log_table(data.size, capacity)
    if table is None:
        return None

    from ._jit_input import collect

    # The table and block limits bound each row's sum of squares below
    # 2**53. Even int32's maximum nnz times the largest count fits exactly.
    target = np.empty(data.size, dtype=np.float64)
    depth = np.zeros(cells, dtype=np.float64)
    sums = np.zeros(genes, dtype=np.float64)
    squares = np.zeros_like(sums)
    logs = np.zeros_like(sums)
    transformed = np.empty(capacity, dtype=np.float64)
    for group, start, end in _csr_blocks(ptr, lengths, capacity):
        if not collect(
            ptr,
            indices,
            data,
            int(group[0]),
            int(group[-1]) + 1,
            target,
            depth,
            sums,
            squares,
            table,
            transformed,
        ):
            return None
        logs[group] = np.add.reduceat(transformed[: end - start], ptr[group] - start)
    if np.any(depth <= 0):
        return None
    matrix = sparse.csr_matrix((target, indices, ptr), shape=counts.shape, copy=False)
    # The kernel verified strict ordering independently of the caller's flags.
    matrix.has_canonical_format = True
    stats = _finish_statistics(cells, sums, lengths.astype(np.int64), squares, logs)
    return matrix, depth, stats


def _csr_transformed_sums(
    counts: sparse.csr_matrix, *, validated: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Retain CSR reduction order, using bounded blocks of whole rows."""
    ptr = counts.indptr
    lengths = np.diff(ptr)
    squares = np.zeros(counts.shape[0], dtype=np.float64)
    logs = np.zeros_like(squares)
    capacity = _csr_capacity(lengths)
    table = _log_table(counts.nnz, capacity) if validated else None
    for group, start, end in _csr_blocks(ptr, lengths, capacity):
        values = counts.data[start:end]
        offsets = ptr[group] - start
        squares[group] = np.add.reduceat(np.square(values), offsets)
        # Only prepared matrices guarantee positive integer entries.
        if table is not None and values.max() < table.size:
            transformed = table[values.astype(np.intp)]
        else:
            transformed = np.log1p(values)
        logs[group] = np.add.reduceat(transformed, offsets)
        del transformed
    return squares, logs


def matrix_statistics(
    counts_gxc: CountMatrix,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return mean, sample variance, detection count, and pseudocount geometric mean."""
    return _matrix_statistics_with_sums(counts_gxc)[:4]


def _matrix_statistics_with_sums(
    counts_gxc: CountMatrix, *, validated: bool = False
) -> _Statistics:
    """Keep the original row sums available for fitting Poisson intercepts."""
    n_cells = counts_gxc.shape[1]
    sums = np.asarray(counts_gxc.sum(axis=1), dtype=np.float64).ravel()
    detected = matrix_detection_count(counts_gxc)
    if (
        type(counts_gxc) is sparse.csr_matrix
        and counts_gxc.dtype == np.float64
        and counts_gxc.has_canonical_format
    ):
        sum_squares, log_sums = _csr_transformed_sums(counts_gxc, validated=validated)
    elif sparse.issparse(counts_gxc):
        squared = counts_gxc.copy()
        squared.data **= 2
        sum_squares = np.asarray(squared.sum(axis=1), dtype=np.float64).ravel()
        del squared
        log_matrix = counts_gxc.copy().astype(np.float64)
        log_matrix.data = np.log1p(log_matrix.data)
        log_sums = np.asarray(log_matrix.sum(axis=1), dtype=np.float64).ravel()
    else:
        sum_squares = np.einsum("gc,gc->g", counts_gxc, counts_gxc)
        log_sums = np.log1p(counts_gxc).sum(axis=1)

    return _finish_statistics(n_cells, sums, detected, sum_squares, log_sums)


def _finish_statistics(
    n_cells: int,
    sums: np.ndarray,
    detected: np.ndarray,
    sum_squares: np.ndarray,
    log_sums: np.ndarray,
) -> _Statistics:
    means = sums / n_cells
    if n_cells > 1:
        variances = (sum_squares - n_cells * means**2) / (n_cells - 1)
        variances = np.maximum(variances, 0.0)
    else:
        variances = np.zeros_like(means)
    geometric_means = np.expm1(log_sums / n_cells)
    return means, variances, detected, geometric_means, sums


def matrix_detection_count(counts_gxc: CountMatrix) -> np.ndarray:
    """Count detected cells per gene without densifying a sparse matrix."""
    if sparse.issparse(counts_gxc):
        return np.asarray(counts_gxc.getnnz(axis=1), dtype=np.int64)
    return np.count_nonzero(counts_gxc, axis=1).astype(np.int64)


def global_nonzero_median(
    counts_gxc: CountMatrix, *, eligible: np.ndarray | None = None
) -> float:
    """Find the exact median of positive entries in prepared count rows."""
    if type(counts_gxc) is sparse.csr_matrix:
        ptr = counts_gxc.indptr
        data = counts_gxc.data[: counts_gxc.nnz]
        omitted = 0 if eligible is None else int(np.diff(ptr)[~eligible].sum())
        if omitted == data.size:
            return 0.0
        # Even if every omitted entry is a one, a strict majority fixes both
        # central ranks. Otherwise partition just the selected values.
        threshold = omitted + (data.size - omitted) // 2
        ones = 0
        for start in range(0, data.size, _BLOCK_NNZ):
            ones += int(np.count_nonzero(data[start : start + _BLOCK_NNZ] == 1))
            if ones > threshold:
                # Preserve NaN propagation for callers passing unfiltered data.
                return np.nan if eligible is None and np.isnan(data.max()) else 1.0
        if eligible is not None and omitted:
            edges = np.flatnonzero(np.diff(eligible, prepend=False, append=False))
            runs = ptr[edges].reshape(-1, 2)
            selected = np.concatenate([data[a:b] for a, b in runs if b > a])
            return float(np.median(selected, overwrite_input=True))
        return float(np.median(data))
    if eligible is not None:
        counts_gxc = counts_gxc[eligible]
    if sparse.issparse(counts_gxc):
        values = counts_gxc.data
    else:
        values = counts_gxc[counts_gxc > 0]
    if values.size == 0:
        return 0.0
    return float(np.median(values))


def dense_gene_row(counts_gxc: CountMatrix, gene_index: int) -> np.ndarray:
    if (
        type(counts_gxc) is sparse.csr_matrix
        and type(gene_index) is int
        and 0 <= gene_index < counts_gxc.shape[0]
        and counts_gxc.dtype == np.float64
        and counts_gxc.has_canonical_format
    ):
        start = counts_gxc.indptr[gene_index]
        stop = counts_gxc.indptr[gene_index + 1]
        row = np.zeros(counts_gxc.shape[1], dtype=np.float64)
        row[counts_gxc.indices[start:stop]] += counts_gxc.data[start:stop]
        return row
    if sparse.issparse(counts_gxc):
        return counts_gxc[[gene_index]].toarray().ravel()
    return np.asarray(counts_gxc[gene_index], dtype=np.float64)


def dense_gene_block(counts_gxc: CountMatrix, indices: np.ndarray) -> np.ndarray:
    block = counts_gxc[indices]
    if isinstance(block, sparse.csr_matrix):
        return block.toarray()
    return np.asarray(block, dtype=np.float64)
