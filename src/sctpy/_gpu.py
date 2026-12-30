from __future__ import annotations

import importlib
from collections.abc import Callable
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np

from ._fit import (
    _COX_REID_CORRECTION,
    _DISPERSION_CEILING,
    _DISPERSION_FLOOR,
    GeneFit,
    _cox_reid_objective,
    _cox_reid_score_batch,
    _scaled_digamma_series,
    fit_cox_reid_offset_batch,
    offset_intercept,
)


def _import_cupy() -> tuple[Any, Any]:
    try:
        cp = importlib.import_module("cupy")
        special = importlib.import_module("cupyx.scipy.special")
    except ImportError as error:
        raise ImportError(
            "the CuPy Cox-Reid backend requires an optional CUDA extra"
        ) from error
    return cp, special.digamma


def _lazy_series_operation() -> str:
    """Use the shared series to emit the scalar CUDA branch."""
    statements: list[str] = []

    class Scalar:
        def __init__(self, text: str) -> None:
            self.text = text

        @staticmethod
        def literal(other: Scalar | float) -> str:
            return other.text if isinstance(other, Scalar) else repr(float(other))

        def __add__(self, other: Scalar | float) -> Scalar:
            return emit(f"{self.text} + {self.literal(other)}")

        def __radd__(self, other: Scalar | float) -> Scalar:
            return emit(f"{self.literal(other)} + {self.text}")

        def __sub__(self, other: Scalar | float) -> Scalar:
            return emit(f"{self.text} - {self.literal(other)}")

        def __mul__(self, other: Scalar | float) -> Scalar:
            return emit(f"{self.text} * {self.literal(other)}")

        def __rmul__(self, other: Scalar | float) -> Scalar:
            return emit(f"{self.literal(other)} * {self.text}")

        def __truediv__(self, other: Scalar | float) -> Scalar:
            return emit(f"{self.text} / {self.literal(other)}")

    def emit(expression: str) -> Scalar:
        name = f"term_{len(statements)}"
        statements.append(f"    const double {name} = {expression};")
        return Scalar(name)

    class Math:
        @staticmethod
        def log1p(value: Scalar) -> Scalar:
            return emit(f"log1p({value.text})")

        @staticmethod
        def expm1(value: Scalar) -> Scalar:
            return emit(f"expm1({value.text})")

    series = _scaled_digamma_series(Scalar("dispersion"), Scalar("counts"), xp=Math)
    return "\n".join(
        (
            "if (dispersion <= cutoff) {",
            *statements,
            f"    value = {series.text};",
            "} else {",
            "    value = __dmul_rn(theta, __dsub_rn(psi_sum, psi_theta));",
            "}",
        )
    )


@lru_cache(maxsize=1)
def _scaled_digamma_kernel(cp: Any, digamma: Any) -> Any:
    cutoff = (6.0 * np.finfo(np.float64).eps) ** (1.0 / 13.0)

    @cp.fuse()
    def series_kernel(phi: Any, counts: Any) -> Any:
        return _scaled_digamma_series(phi, counts, xp=cp)

    choose = cp.ElementwiseKernel(
        "float64 dispersion, float64 counts, float64 theta, "
        "float64 psi_sum, float64 psi_theta, float64 cutoff",
        "float64 value",
        _lazy_series_operation(),
        "sctpy_lazy_digamma_series",
    )

    def evaluate(dispersion: Any, counts: Any, inverse: Any = None) -> Any:
        use_lazy = (
            type(dispersion) is cp.ndarray
            and type(counts) is cp.ndarray
            and counts.ndim == 2
            and dispersion.shape == (counts.shape[0], 1)
            and dispersion.dtype == counts.dtype == cp.float64
            and dispersion.flags.c_contiguous
            and counts.flags.c_contiguous
            and dispersion.device.id == counts.device.id == cp.cuda.Device().id
        )
        series = (
            None if use_lazy else series_kernel(cp.minimum(dispersion, cutoff), counts)
        )
        theta = cp.minimum(
            1.0 / dispersion if inverse is None else inverse, 1.0 / cutoff
        )
        psi_sum = digamma(theta + counts)
        psi_theta = digamma(theta)
        if series is None:
            return choose(dispersion, counts, theta, psi_sum, psi_theta, cutoff)
        direct = theta * (psi_sum - psi_theta)
        return cp.where(dispersion <= cutoff, series, direct)

    return evaluate


@lru_cache(maxsize=1)
def _score_terms_kernel(cp: Any) -> Any:
    """Share the scaled mean across terms without changing the row reductions."""
    joint = cp.ElementwiseKernel(
        "float64 mu, float64 counts, float64 phi, float64 theta",
        "float64 term, float64 weight",
        """
        // Round each operation as in the separate float64 array expressions.
        const double x = __dmul_rn(mu, phi);
        const double scale = __dadd_rn(1.0, x);
        const double denom = __dadd_rn(mu, theta);
        double value = __dsub_rn(log1p(x), __ddiv_rn(mu, denom));
        if (x < 1.0e-4) {
            const double square = __dmul_rn(x, x);
            const double lower = __dmul_rn(
                square, __dsub_rn(__ddiv_rn(1.0, scale), 0.5));
            const double upper = __ddiv_rn(square, scale);
            if (x < 1.0e-10 || value < lower) {
                value = lower;
            } else if (value > upper) {
                value = upper;
            }
        }
        term = __dadd_rn(value, __ddiv_rn(counts, denom));
        weight = __ddiv_rn(mu, scale);
        """,
        "sctpy_score_terms",
    )

    def evaluate(mu: Any, counts: Any, phi: Any, theta: Any) -> tuple[Any, Any]:
        device = cp.cuda.Device().id
        if all(
            type(a) is cp.ndarray and a.dtype == cp.float64 and a.device.id == device
            for a in (mu, counts, phi, theta)
        ):
            terms, weights = joint(mu, counts, phi, theta)
            return terms, weights

        x = mu * phi
        suggestion = cp.log1p(x) - mu / (mu + theta)
        upper = x**2 / (1.0 + x)
        lower = x**2 * (1.0 / (1.0 + x) - 0.5)
        term = cp.where(
            x < 1.0e-10,
            lower,
            cp.where(x < 1.0e-4, cp.clip(suggestion, lower, upper), suggestion),
        )
        return term + counts / (mu + theta), mu / (1.0 + phi * mu)

    return evaluate


@lru_cache(maxsize=1)
def _row_score_kernel(cp: Any) -> Any:
    """Combine the four row reductions without contracting float64 operations."""
    return cp.ElementwiseKernel(
        "float64 phi, float64 theta, float64 terms, float64 squares, "
        "float64 weights, float64 psi, float64 correction",
        "float64 score",
        """
        const double likelihood = __dmul_rn(theta, terms);
        const double scale = __dmul_rn(__dmul_rn(0.5, phi), correction);
        const double adjustment = __ddiv_rn(
            __dmul_rn(scale, squares), __dadd_rn(weights, 1.0e-6));
        score = __dadd_rn(__dsub_rn(likelihood, psi), adjustment);
        """,
        "sctpy_row_score",
    )


def _cox_reid_score_cupy(
    cp: Any, digamma: Any, log_dispersion: Any, counts: Any, mu: Any
) -> Any:
    dispersion = cp.exp(log_dispersion)
    inverse_dispersion = 1.0 / dispersion
    terms, weights = _score_terms_kernel(cp)(
        mu, counts, dispersion[:, None], inverse_dispersion[:, None]
    )
    term_sum = cp.sum(terms, axis=1, dtype=cp.float64)
    del terms
    square_sum = cp.sum(weights * weights, axis=1, dtype=cp.float64)
    weight_sum = cp.sum(weights, axis=1, dtype=cp.float64)
    # Let the current stream reuse both matrices for the digamma workspace.
    del weights
    digamma_score = cp.sum(
        _scaled_digamma_kernel(cp, digamma)(
            dispersion[:, None], counts, inverse_dispersion[:, None]
        ),
        axis=1,
    )
    return _row_score_kernel(cp)(
        dispersion,
        inverse_dispersion,
        term_sum,
        square_sum,
        weight_sum,
        digamma_score,
        _COX_REID_CORRECTION,
    )


@lru_cache(maxsize=1)
def _bisection_kernel(cp: Any) -> Any:
    """Advance only bracketed roots and prepare the next score evaluation."""
    return cp.ElementwiseKernel(
        "float64 lo, float64 hi, float64 mid, float64 score, bool active",
        "float64 lower, float64 upper, float64 midpoint",
        """
        const bool positive = score > 0.0;
        lower = active && positive ? mid : lo;
        upper = active && !positive ? mid : hi;
        midpoint = __dmul_rn(0.5, __dadd_rn(lower, upper));
        """,
        "sctpy_bisection",
    )


class _CupyRootResult(NamedTuple):
    theta: Any
    poisson: Any
    ceiling: Any
    expansion_iterations: Any
    root_iterations: Any
    expansion_rounds: int
    host_synchronizations: int


class _WorkspaceMismatch(Exception):
    """The warmed score and captured score requested different scratch buffers."""


def _repeat_bisection(cp: Any, step: Callable[[], None], iterations: int) -> None:
    """Record one warmed step. Execute all iterations on the caller's stream."""
    allocate = cp.cuda.get_allocator()
    caller = cp.cuda.get_current_stream()
    workspace: list[tuple[int, Any]] = []

    def reserve(size: int) -> Any:
        pointer = allocate(size)
        workspace.append((size, pointer))
        return pointer

    # The warmup is the first real step. Only the final in-place update
    # writes root state, after the score has allocated all its temporaries.
    try:
        with cp.cuda.using_allocator(reserve):
            step()
    except cp.cuda.memory.OutOfMemoryError:
        workspace.clear()
    else:
        iterations -= 1
    if not workspace:
        for _ in range(iterations):
            step()
        return
    buffers = iter(workspace)

    def reuse(size: int) -> Any:
        expected, pointer = next(buffers, (-1, None))
        if size != expected:
            raise _WorkspaceMismatch
        return pointer

    # Only record on a private stream. All execution uses the caller's stream.
    try:
        with (
            cp.cuda.Stream(non_blocking=True) as recorder,
            cp.cuda.using_allocator(reuse),
        ):
            recorder.begin_capture()
            try:
                step()
            finally:
                graph = recorder.end_capture()
        if next(buffers, None) is not None:
            raise _WorkspaceMismatch
    except _WorkspaceMismatch:
        graph = None
    except cp.cuda.runtime.CUDARuntimeError as exc:
        # CUDA not supported, stream capture unsupported or invalidated.
        if exc.status not in (801, 900, 901):
            raise
        graph = None
    if graph is None:
        # No captured work has run. Never retry a launch after updating roots.
        workspace.clear()
        for _ in range(iterations):
            step()
        return
    # The graph references raw pointers. Hold the scratch through the final
    # launch. Its pool reuses released storage in caller-stream order.
    for _ in range(iterations):
        graph.launch(stream=caller)


def _dispersion_roots_cupy(
    cp: Any, digamma: Any, counts: Any, mu: Any, initial_dispersion: Any
) -> _CupyRootResult:
    lower = cp.full(counts.shape[0], np.log(_DISPERSION_FLOOR), dtype=cp.float64)
    lower_score = _cox_reid_score_cupy(cp, digamma, lower, counts, mu)
    poisson = lower_score < 0.0
    upper_dispersion = cp.minimum(
        cp.maximum(initial_dispersion, _DISPERSION_FLOOR * 4.0),
        _DISPERSION_CEILING,
    )
    upper_score = _cox_reid_score_cupy(
        cp, digamma, cp.log(upper_dispersion), counts, mu
    )
    expansion_iterations = cp.zeros(counts.shape[0], dtype=cp.int64)
    expansion_rounds = 0
    host_synchronizations = 0
    while True:
        expanding = (
            (~poisson) & (upper_score > 0.0) & (upper_dispersion < _DISPERSION_CEILING)
        )
        host_synchronizations += 1
        if not bool(cp.any(expanding).get()):
            break
        expansion_rounds += 1
        upper_dispersion = cp.where(
            expanding,
            cp.minimum(upper_dispersion * 4.0, _DISPERSION_CEILING),
            upper_dispersion,
        )
        candidate_score = _cox_reid_score_cupy(
            cp, digamma, cp.log(upper_dispersion), counts, mu
        )
        upper_score = cp.where(expanding, candidate_score, upper_score)
        expansion_iterations += expanding

    ceiling = (~poisson) & (upper_score > 0.0)
    bracketed = ~(poisson | ceiling)
    upper = cp.log(upper_dispersion)
    advance = _bisection_kernel(cp)
    midpoint = 0.5 * (lower + upper)
    iterations = 48
    # Bound each retained float64 matrix to 2 MiB. Keep foreign allocators
    # on the eager path rather than assuming stream-ordered buffer reuse.
    if (
        not cp.cuda.runtime.is_hip
        and counts.size <= 1 << 18
        and counts.flags.c_contiguous
        and mu.flags.c_contiguous
        and type(getattr(cp.cuda.get_allocator(), "__self__", None))
        is cp.cuda.MemoryPool
    ):

        def step() -> None:
            score = _cox_reid_score_cupy(cp, digamma, midpoint, counts, mu)
            advance(lower, upper, midpoint, score, bracketed, lower, upper, midpoint)

        _repeat_bisection(cp, step, iterations)
    else:
        for _ in range(iterations):
            score = _cox_reid_score_cupy(cp, digamma, midpoint, counts, mu)
            lower, upper, midpoint = advance(lower, upper, midpoint, score, bracketed)

    dispersion = cp.exp(midpoint)
    dispersion = cp.where(poisson, 0.0, dispersion)
    dispersion = cp.where(ceiling, _DISPERSION_CEILING, dispersion)
    theta = cp.where(dispersion == 0.0, cp.inf, 1.0 / dispersion)
    root_iterations = bracketed.astype(cp.int64) * iterations
    return _CupyRootResult(
        theta,
        poisson,
        ceiling,
        expansion_iterations,
        root_iterations,
        expansion_rounds,
        host_synchronizations,
    )


def fit_cox_reid_offset_batch_cupy(
    counts: np.ndarray, exposure: np.ndarray, *, jit_offset: bool = False
) -> list[GeneFit]:
    """Fit one CPU-resident gene block with CuPy dispersion roots.

    Preliminary intercepts, objectives, inputs, and outputs remain on CPU. The current
    CuPy device, stream, and allocator are respected.
    """
    counts = np.asarray(counts, dtype=np.float64)
    exposure = np.asarray(exposure, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[1] != exposure.size:
        raise ValueError("batched counts must be genes by exposure-sized cells")
    means = np.mean(counts, axis=1, dtype=np.float64)
    if np.any(means == 0.0):
        raise ValueError("batched Cox-Reid rows must contain at least one count")

    variances = np.var(counts, axis=1, ddof=1, dtype=np.float64)
    initial_dispersion = np.maximum(
        (variances - means / float(np.mean(exposure))) / means**2,
        0.0,
    )
    preliminary = [
        offset_intercept(row, exposure, float(dispersion), jit_offset=jit_offset)
        for row, dispersion in zip(counts, initial_dispersion, strict=True)
    ]
    intercept = np.asarray([value[0] for value in preliminary])
    intercept_iterations = np.asarray([value[1] for value in preliminary])
    mu = np.exp(intercept[:, None]) * exposure[None, :]

    cp, digamma = _import_cupy()
    device_result = _dispersion_roots_cupy(
        cp,
        digamma,
        cp.asarray(counts),
        cp.asarray(mu),
        cp.asarray(initial_dispersion),
    )
    # Run the independent host guards before waiting for device results.
    lower_score = _cox_reid_score_batch(
        np.full(counts.shape[0], np.log(_DISPERSION_FLOOR)), counts, mu
    )
    cpu_poisson = lower_score < 0.0
    ceiling_score = _cox_reid_score_batch(
        np.full(counts.shape[0], np.log(_DISPERSION_CEILING)), counts, mu
    )
    cpu_ceiling = (~cpu_poisson) & (ceiling_score > 0.0)
    theta = cp.asnumpy(device_result.theta)
    expansion_iterations = cp.asnumpy(device_result.expansion_iterations)
    root_iterations = cp.asnumpy(device_result.root_iterations)
    gpu_poisson = cp.asnumpy(device_result.poisson)
    gpu_ceiling = cp.asnumpy(device_result.ceiling)
    fallback_indices = np.flatnonzero(
        (gpu_poisson != cpu_poisson) | (gpu_ceiling != cpu_ceiling)
    )
    fallback = (
        dict(
            zip(
                (int(index) for index in fallback_indices),
                fit_cox_reid_offset_batch(counts[fallback_indices], exposure),
                strict=True,
            )
        )
        if fallback_indices.size
        else {}
    )

    output: list[GeneFit] = []
    log_exposure = np.log(exposure)
    for index in range(counts.shape[0]):
        if index in fallback:
            output.append(fallback[index])
            continue
        objective = _cox_reid_objective(
            counts[index], mu[index], intercept[index], theta[index], log_exposure
        )
        output.append(
            GeneFit(
                intercept=float(intercept[index]),
                theta=float(theta[index]),
                converged=True,
                objective=float(objective),
                iterations=int(
                    intercept_iterations[index]
                    + expansion_iterations[index]
                    + root_iterations[index]
                ),
                message="batched Cox-Reid adjusted dispersion fit",
            )
        )
    return output
