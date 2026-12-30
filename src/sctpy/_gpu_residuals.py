"""Bounded float64 Pearson blocks on the caller's CuPy stream."""

from __future__ import annotations

import contextlib
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import sparse

from ._corrected import _compact_buffers
from ._gpu import _import_cupy
from ._matrix import CountMatrix

# Amortize transfers on blocks of at least 2 MiB. Limit each dense buffer
# to 32 MiB even when the caller requests a much larger gene block.
_MIN_ELEMENTS = 1 << 18
_MAX_ELEMENTS = 1 << 22


def device_block_size(
    rows: np.ndarray,
    depths: np.ndarray,
    intercept: np.ndarray,
    theta: np.ndarray,
    requested: int,
    target: float | None,
) -> int:
    """Keep small blocks and nonstandard NumPy error handling on the host."""
    cells = depths.size
    size = min(requested, _MAX_ELEMENTS // cells)
    if (
        cells < 2
        or min(rows.size, size) * cells < _MIN_ELEMENTS
        # Bound products before using device arithmetic without NumPy warnings.
        # The positive library totals also bound each individual raw count.
        or not 1 <= depths.min() <= depths.max() <= 2.0**64
        or (target is not None and not 2.0**-64 <= target <= 2.0**64)
        or np.any(np.abs(intercept[rows]) > 128)
        or np.any(theta[rows] < 2.0**-64)
        or np.geterrcall() is not None
        or np.geterr()
        != {"over": "warn", "under": "ignore", "invalid": "warn", "divide": "warn"}
    ):
        return 0
    return size


def ambiguous_rows(
    rows: np.ndarray, mean: np.ndarray, variance: np.ndarray, cells: int
) -> np.ndarray:
    """Find neighbors whose HVG order may depend on the reduction tree."""
    order = rows[np.argsort(variance[rows])]
    v = variance[order]
    # Bound either tree by serial summation. Summing squared deviations has
    # first-order error in the variance, centering error enters quadratically.
    # Allow for both backends and rounding the deviations, squares and division.
    error = cells * np.finfo(np.float64).eps
    radius = 8 * error * (v + error * np.max(np.abs(mean[rows])) ** 2)
    close = np.diff(v) <= radius[:-1] + radius[1:]
    return np.sort(order[np.r_[close, False] | np.r_[False, close]])


@lru_cache(maxsize=1)
def _pearson_kernel(cp: Any) -> Any:
    return cp.ElementwiseKernel(
        "float64 count, float64 depth, float64 rate, float64 phi, "
        "float64 target, float64 target_sd, float64 floor_sd, "
        "float64 low, float64 high, bool correct",
        "float64 residual, raw int64 corrected",
        """
        const double mu = __dmul_rn(rate, depth);
        const double extra = __dmul_rn(__dmul_rn(mu, mu), phi);
        const double sd = __dsqrt_rn(__dadd_rn(mu, extra));
        const double z = __ddiv_rn(__dsub_rn(count, mu), fmax(sd, floor_sd));
        residual = fmin(fmax(z, low), high);
        if (correct) {
            // Use the unclipped quotient. Separate operations preserve half ties.
            const double value = rint(__dadd_rn(target, __dmul_rn(z, target_sd)));
            corrected[i] = value >= 0x1p63 ? -1 : (long long)fmax(value, 0.0);
        }
        """,
        "sctpy_pearson",
    )


@lru_cache(maxsize=1)
def _csr_kernels(cp: Any) -> Any:
    # Launch one warp per 32 consecutive columns. Prefix sums of the warp
    # counts give both the row pointers and stable offsets for compaction.
    return cp.RawModule(
        code=r"""
    extern "C" __global__ void scatter(
            const int* bounds, const int* col, const double* data,
            int width, double* dense) {
        const int row = blockIdx.x;
        const int lane = blockIdx.y * blockDim.x + threadIdx.x;
        for (int j = bounds[2*row] + lane; j < bounds[2*row + 1];
             j += gridDim.y * blockDim.x)
            dense[row * width + col[j]] = data[j];
    }

    extern "C" __global__ void compact(
            const long long* values, int width, int tiles, int size,
            int* offsets, int* columns, void* data, int narrow) {
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        const int tile = tid / 32;
        if (tile >= size) return;
        const int lane = tid % 32;
        const int row = tile / tiles;
        const int col = (tile % tiles) * 32 + lane;
        const long long x = col < width ? values[row * width + col] : 0;
        const unsigned mask = __ballot_sync(0xffffffffu, x != 0);
        if (!data) {
            if (lane == 0) offsets[tile] = __popc(mask);
            // The first pass borrows the unused leading row pointer for flags.
            if (x < 0) atomicOr(columns, 2);
            else if (x > 65535) atomicOr(columns, 1);
        } else if (x != 0) {
            const int start = tile ? offsets[tile - 1] : 0;
            const int index = start + __popc(mask & ((1u << lane) - 1));
            columns[index] = col;
            if (narrow) static_cast<unsigned short*>(data)[index] = x;
            else static_cast<long long*>(data)[index] = x;
        }
    }
    """
    )


def _device_counts(cp: Any, counts: CountMatrix, rows: np.ndarray) -> Any:
    if rows.size * counts.shape[1] > _MAX_ELEMENTS:
        raise ValueError("GPU count block exceeds the workspace limit")
    if not isinstance(counts, sparse.csr_matrix):
        return cp.asarray(counts[rows], order="C")
    # Transfer neighboring CSR segments together, skipping short gaps on
    # device. Bound unused entries and fall back to gathering for large gaps.
    starts = counts.indptr[rows]
    ends = counts.indptr[rows + 1]
    width = counts.shape[1]
    dense = cp.zeros((rows.size, width), dtype=cp.float64)
    if not rows.size:
        return dense
    lo, hi = starts.min(), ends.max()
    if hi - lo > min(_MAX_ELEMENTS, (ends - starts).sum() + width):
        counts = counts[rows]
        starts, ends = counts.indptr[:-1], counts.indptr[1:]
        lo, hi = 0, counts.nnz
    if hi > lo:
        bounds = (np.column_stack((starts, ends)) - lo).astype(np.int32, copy=False)
        blocks = max(1, 256 // rows.size)
        _csr_kernels(cp).get_function("scatter")(
            (rows.size, blocks),
            (256,),
            (
                cp.asarray(bounds),
                cp.asarray(counts.indices[lo:hi], dtype=cp.int32, order="C"),
                cp.asarray(counts.data[lo:hi], dtype=cp.float64, order="C"),
                np.int32(width),
                dense,
            ),
        )
    return dense


class _HostCorrection:
    """Fill the previous corrected block while the device scans the next one."""

    def __init__(self, shape: tuple[int, int], rows: np.ndarray, capacity: int) -> None:
        self.shape = shape
        self.rows = rows
        self.row_nnz = np.zeros(shape[0], dtype=np.int64)
        self.data: np.ndarray = np.empty(capacity, dtype=np.int64)
        self.columns: np.ndarray = np.empty(capacity, dtype=np.int32)
        self.row = self.stop = 0
        self.pending: tuple[np.ndarray, np.ndarray] | None = None
        self.extra: list[tuple[np.ndarray, np.ndarray]] = []

    def append(
        self,
        ptr: np.ndarray,
        data: np.ndarray | None = None,
        cols: np.ndarray | None = None,
    ) -> None:
        end = self.row + len(ptr) - 1
        if data is not None:
            assert cols is not None and self.pending is None
            self.row_nnz[self.rows[self.row : end]] = np.diff(ptr)
            self.pending = data, cols
        self.row = end

    def flush(self) -> None:
        if self.pending is None:
            return
        values, cols = self.pending
        self.pending = None
        end = self.stop + values.size
        if self.extra or end > self.data.size:
            if (
                not self.extra
                and self.stop
                and self.data[: self.stop].max() <= np.iinfo(np.uint16).max
            ):
                # Counts have passed the device overflow check. Only pack a
                # prefix when every value fits without losing precision.
                with contextlib.suppress(MemoryError):
                    self.data = self.data[: self.stop].astype(np.uint16)
            self.extra.append((values, cols))
            return
        self.data[self.stop : end] = values
        self.columns[self.stop : end] = cols
        self.stop = end

    def finish(self) -> sparse.csr_matrix:
        self.flush()
        assert self.row == len(self.rows)
        ptr = np.empty(self.shape[0] + 1, dtype=np.int64)
        ptr[0] = 0
        np.cumsum(self.row_nnz, out=ptr[1:])
        if self.extra:
            total = int(ptr[-1])
            wide = max(*self.shape, total) > np.iinfo(np.int32).max
            # Release each old prefix before allocating the next field.
            data = np.empty(total, dtype=np.int64)
            data[: self.stop] = self.data[: self.stop]
            self.data = data
            columns = np.empty(total, dtype=np.int64 if wide else np.int32)
            columns[: self.stop] = self.columns[: self.stop]
            self.columns = columns
            while self.extra:
                values, cols = self.extra.pop()
                start = total - values.size
                data[start:total] = values
                columns[start:total] = cols
                total = start
                del values, cols
            assert total == self.stop
        elif self.stop < self.data.size:
            # Transfer ownership so NumPy can shrink in place when safe.
            buffers = self.columns, self.data
            del self.columns, self.data
            self.columns, self.data = _compact_buffers(buffers, self.stop)
        assert self.data.size == self.columns.size == int(ptr[-1])
        return sparse.csr_matrix((self.data, self.columns, ptr), shape=self.shape)


def _host_csr(
    cp: Any, counts: Any, writer: _HostCorrection | None = None
) -> sparse.csr_matrix | None:
    # An implicit zero may acquire a count. Compact the whole corrected block
    # in row-major order, including coordinates absent from the input CSR.
    rows, cells = counts.shape
    if rows * cells > _MAX_ELEMENTS:
        raise ValueError("GPU correction block exceeds the workspace limit")
    tiles = (cells + 31) // 32
    size = rows * tiles
    if not size:
        return sparse.csr_matrix(counts.shape, dtype=np.int64)
    compact = _csr_kernels(cp).get_function("compact")
    grid = ((size + 7) // 8,)
    args = (
        cp.ascontiguousarray(counts, dtype=cp.int64),
        np.int32(cells),
        np.int32(tiles),
        np.int32(size),
    )
    offsets = cp.empty(size, dtype=cp.int32)
    pointers = cp.zeros(rows + 1, dtype=cp.int32)
    compact(grid, (256,), (*args, offsets, pointers, np.uint64(0), np.int32(0)))
    cp.cumsum(offsets, dtype=cp.int32, out=offsets)
    pointers[1:] = offsets[tiles - 1 :: tiles]
    if writer is not None:
        writer.flush()
    ptr = cp.asnumpy(pointers)
    flags = int(ptr[0])
    if flags & 2:
        raise OverflowError("corrected UMI values exceed int64 range")
    ptr[0] = 0
    nnz = int(ptr[-1])
    if not nnz:
        if writer is not None:
            writer.append(ptr)
            return None
        return sparse.csr_matrix(counts.shape, dtype=np.int64)
    # Put the wider field first for alignment, even for odd nnz. Keep small
    # counts compact until the final copy into the public int64 CSR.
    narrow = flags == 0
    packed = cp.empty(3 * nnz, dtype=cp.uint16 if narrow else cp.int32)
    first, last = slice(None, 2 * nnz), slice(2 * nnz, None)
    cols, values = (first, last) if narrow else (last, first)
    compact(
        grid, (256,), (*args, offsets, packed[cols], packed[values], np.int32(narrow))
    )
    host = cp.asnumpy(packed)
    data = host[values].view(np.uint16 if narrow else np.int64)
    columns = host[cols].view(np.int32)
    if writer is not None:
        writer.append(ptr, data, columns)
        return None
    return sparse.csr_matrix((data, columns, ptr), shape=counts.shape)


class ResidualBlocks:
    def __init__(self, library_size: np.ndarray) -> None:
        self.writer: _HostCorrection | None = None
        self.cp, _ = _import_cupy()
        self.depths = self.cp.asarray(library_size)

    def compute(
        self,
        counts: CountMatrix,
        rows: np.ndarray,
        intercept: np.ndarray,
        theta: np.ndarray,
        floor: float,
        clip: tuple[float, float],
        target: float | None,
        store: bool,
    ) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, sparse.csr_matrix | None]:
        cp = self.cp
        # Evaluate the same host exponential and target parameters as NumPy.
        rate = np.exp(intercept[rows, None])
        phi = 1.0 / theta[rows, None]
        mu = rate * (0.0 if target is None else target)
        sd = np.sqrt(mu + mu**2 * phi)
        params = cp.asarray(np.stack((rate, phi, mu, sd)))
        block = _device_counts(cp, counts, rows)
        corrected = cp.empty(0 if target is None else block.shape, dtype=cp.int64)
        _pearson_kernel(cp)(
            block,
            self.depths,
            *params,
            floor,
            *clip,
            target is not None,
            block,
            corrected,
        )
        residuals = cp.asnumpy(block) if store else None
        mean = block.mean(axis=1, keepdims=True)
        block -= mean
        block *= block
        variance = block.sum(axis=1) / (counts.shape[1] - 1)
        del block
        result = _host_csr(cp, corrected, self.writer) if target is not None else None
        return residuals, cp.asnumpy(mean[:, 0]), cp.asnumpy(variance), result
