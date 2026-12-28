from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import digamma, gammaln

FitMethod = Literal["nb_mle", "cox_reid"]
ThetaPostprocess = Literal["none", "moment_ratio"]

_COX_REID_CORRECTION = 0.99
_DISPERSION_FLOOR = 1.0e-8
_DISPERSION_CEILING = 1.0e16


@dataclass(frozen=True)
class GeneFit:
    intercept: float
    theta: float
    converged: bool
    objective: float
    iterations: int
    message: str


def theta_moment_ratio_mask(
    gene_mean: np.ndarray,
    gene_variance: np.ndarray,
    theta: np.ndarray,
    *,
    threshold: float,
) -> np.ndarray:
    """Flag theta estimates far above their method-of-moments counterpart."""
    gene_mean = np.asarray(gene_mean, dtype=np.float64)
    gene_variance = np.asarray(gene_variance, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    if gene_mean.shape != gene_variance.shape or gene_mean.shape != theta.shape:
        raise ValueError("mean, variance, and theta must have identical shapes")
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be finite and positive")

    excess_variance = gene_variance - gene_mean
    theta_moment = np.full(gene_mean.shape, np.inf, dtype=np.float64)
    np.divide(
        gene_mean**2,
        excess_variance,
        out=theta_moment,
        where=excess_variance > 0.0,
    )
    ratio = np.full(gene_mean.shape, np.inf, dtype=np.float64)
    valid_theta = np.isfinite(theta) & (theta > 0.0)
    np.divide(theta_moment, theta, out=ratio, where=valid_theta)
    return ratio < threshold


def poisson_offset_intercept(y: np.ndarray, exposure: np.ndarray) -> float:
    total = float(y.sum())
    if total == 0.0:
        return -np.inf
    return float(np.log(total / exposure.sum()))


@dataclass(frozen=True)
class _NBCountLookup:
    values: np.ndarray
    indices: np.ndarray
    log_factorial: np.ndarray


def _nb_count_lookup(y: np.ndarray) -> _NBCountLookup | None:
    """Index small integer counts once per gene, outside the optimizer."""
    if type(y) is not np.ndarray or y.ndim != 1 or y.dtype != np.float64 or y.size < 64:
        return None
    maximum = y.max()
    if not 0 <= y.min() <= maximum < y.size // 2:
        return None
    indices = y.astype(np.intp)
    if not np.array_equal(indices, y):
        return None
    values = np.arange(int(maximum) + 1, dtype=np.float64)
    return _NBCountLookup(values, indices, gammaln(values + 1.0))


def _nb_objective(
    y: np.ndarray,
    log_mu: np.ndarray,
    log_theta: float,
    theta: float,
    log_mu_plus_theta: np.ndarray,
    lookup: _NBCountLookup | None = None,
) -> float:
    if lookup is None:
        coefficient = gammaln(y + theta) - gammaln(theta) - gammaln(y + 1.0)
    else:
        # Gather in cell order before combining with means or reducing.
        coefficient = (
            gammaln(lookup.values + theta) - gammaln(theta) - lookup.log_factorial
        )[lookup.indices]
    log_likelihood = (
        coefficient + theta * log_theta + y * log_mu - (y + theta) * log_mu_plus_theta
    )
    return -float(np.sum(log_likelihood))


def _cox_reid_objective(
    y: np.ndarray,
    mu: np.ndarray,
    intercept: float,
    theta: float,
    log_exposure: np.ndarray,
) -> float:
    """Report the likelihood at the fitted parameters without computing gradients."""
    if not np.isfinite(theta):
        return float(np.sum(mu - y * np.log(mu) + gammaln(y + 1.0), dtype=np.float64))
    log_mu = np.float64(intercept) + log_exposure
    log_theta = np.float64(np.log(theta))
    # Match the optimizer's log-parameter evaluation, including the round trip.
    return _nb_objective(
        y, log_mu, log_theta, float(np.exp(log_theta)), np.logaddexp(log_mu, log_theta)
    )


def _negative_log_likelihood_and_gradient(
    parameters: np.ndarray,
    y: np.ndarray,
    log_exposure: np.ndarray,
    lookup: _NBCountLookup | None = None,
) -> tuple[float, np.ndarray]:
    intercept, log_theta = parameters
    theta = float(np.exp(log_theta))
    log_mu = intercept + log_exposure
    mu = np.exp(log_mu)
    log_mu_plus_theta = np.logaddexp(log_mu, log_theta)
    objective = _nb_objective(y, log_mu, log_theta, theta, log_mu_plus_theta, lookup)
    score_intercept = np.sum(theta * (y - mu) / (mu + theta))
    psi = (
        digamma(y + theta)
        if lookup is None
        else digamma(lookup.values + theta)[lookup.indices]
    )
    score_theta = np.sum(
        psi
        - digamma(theta)
        + log_theta
        + 1.0
        - log_mu_plus_theta
        - (y + theta) / (mu + theta)
    )
    gradient = -np.asarray([score_intercept, theta * score_theta], dtype=np.float64)
    return objective, gradient


def fit_nb_offset(
    y: np.ndarray,
    exposure: np.ndarray,
    *,
    theta_min: float,
    theta_max: float,
    maxiter: int,
    ftol: float,
    gtol: float,
) -> GeneFit:
    """Independently fit an NB2 intercept and gene-specific theta by MLE."""
    intercept = poisson_offset_intercept(y, exposure)
    mu = np.exp(intercept) * exposure
    denominator = float(np.dot(mu, mu))
    excess = float(np.sum((y - mu) ** 2 - y))
    if denominator > 0.0 and excess > 0.0:
        theta_start = denominator / excess
    else:
        theta_start = min(100.0, np.sqrt(theta_max))
    theta_start = float(np.clip(theta_start, theta_min, theta_max))
    initial = np.asarray([intercept, np.log(theta_start)], dtype=np.float64)

    result = minimize(
        _negative_log_likelihood_and_gradient,
        initial,
        args=(y, np.log(exposure), _nb_count_lookup(y)),
        method="L-BFGS-B",
        jac=True,
        bounds=((-50.0, 5.0), (np.log(theta_min), np.log(theta_max))),
        options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol, "maxls": 50},
    )
    fitted_intercept = float(result.x[0])
    fitted_theta = float(np.exp(result.x[1]))
    finite = bool(
        np.isfinite(result.fun)
        and np.isfinite(fitted_intercept)
        and np.isfinite(fitted_theta)
    )
    return GeneFit(
        intercept=fitted_intercept,
        theta=fitted_theta,
        converged=bool(result.success and finite),
        objective=float(result.fun),
        iterations=int(result.nit),
        message=str(result.message),
    )


def offset_intercept(
    y: np.ndarray,
    exposure: np.ndarray,
    dispersion: float,
    *,
    jit_offset: bool = False,
) -> tuple[float, int]:
    """Fit one offset intercept for a fixed NB2 dispersion."""
    total = float(y.sum())
    if total == 0.0:
        return -np.inf, 0
    depth = exposure.sum()
    center = float(np.log(total / depth))
    if dispersion == 0.0:
        return center, 0

    lower = center - 30.0
    upper = center + 30.0

    # For validated counts and positive depths these bounds keep even the
    # bracket endpoints far from overflow. Preserve NumPy's error handling
    # outside that domain and keep the original reduction in both paths.
    if (
        jit_offset
        and not hasattr(np, "set_numeric_ops")
        and type(y) is np.ndarray
        and type(exposure) is np.ndarray
        and y.ndim == 1
        and exposure.shape == y.shape
        and y.dtype == exposure.dtype == np.float64
        and y.flags.carray
        and exposure.flags.carray
        and type(dispersion) is float
        and 1.0e-100 <= dispersion <= 1.0e100
        and 1.0 <= total <= 2.0**100
        and 1.0 <= depth <= 2.0**100
        and np.geterrcall() is None
        and np.geterr()
        == {"over": "warn", "under": "ignore", "invalid": "warn", "divide": "warn"}
    ):
        from ._jit_offset import score_terms

        def score(intercept: float) -> float:
            return float(score_terms(y, exposure, np.exp(intercept), dispersion).sum())

    else:

        def score(intercept: float) -> float:
            mu = np.exp(intercept) * exposure
            return float(((y - mu) / (1.0 + dispersion * mu)).sum())

    root, result = brentq(
        score,
        lower,
        upper,
        xtol=1.0e-12,
        rtol=1.0e-14,
        full_output=True,
    )
    return float(root), int(result.iterations)


def _cox_reid_score(log_dispersion: float, y: np.ndarray, mu: np.ndarray) -> float:
    return float(
        _cox_reid_score_batch(
            np.asarray([log_dispersion]),
            np.asarray(y, dtype=np.float64)[None, :],
            np.asarray(mu, dtype=np.float64)[None, :],
        )[0]
    )


def _scaled_digamma_series(phi: Any, counts: Any, *, xp: Any = np) -> Any:
    scaled_counts = phi * counts
    log_ratio = xp.log1p(scaled_counts)
    series = log_ratio / phi + 0.5 * scaled_counts / (1.0 + scaled_counts)
    # expm1(-2*k*t) = expm1(-2*t) * sum(exp(-2*j*t), j=0..k-1).
    first_difference = xp.expm1(-2.0 * log_ratio)
    if xp is np:
        # Release initialization arrays before the coefficient loop allocates scratch.
        del scaled_counts, log_ratio
    ratio_squared = 1.0 + first_difference
    geometric_sum = 1.0
    phi_power = phi
    phi_squared = phi * phi
    coefficients = (1 / 12, -1 / 120, 1 / 252, -1 / 240, 1 / 132, -691 / 32760)
    for coefficient in coefficients:
        series -= coefficient * phi_power * first_difference * geometric_sum
        geometric_sum = 1.0 + ratio_squared * geometric_sum
        phi_power = phi_power * phi_squared
    return series


def _scaled_digamma_difference(
    dispersion: Any, counts: Any, *, xp: Any = np, psi: Any = digamma
) -> Any:
    """Return theta*(psi(theta+y)-psi(theta)) without small-phi cancellation.

    DLMF 5.11.2 and 5.11(ii): after B12, the two positive-real remainder
    bounds sum to at most phi**13/6. The switch limits this to float64 epsilon
    per count, independently of observed oracle agreement.
    """
    cutoff = (6.0 * np.finfo(np.float64).eps) ** (1.0 / 13.0)
    if xp is np:
        small = dispersion <= cutoff
        output = np.empty_like(counts, dtype=np.float64)
        output[small] = _scaled_digamma_series(dispersion[small, None], counts[small])
        theta = (1.0 / dispersion[~small])[:, None]
        if (
            psi is digamma
            and type(dispersion) is np.ndarray
            and type(counts) is np.ndarray
            and counts.ndim == 2
            and dispersion.shape == (counts.shape[0],)
            and dispersion.dtype == counts.dtype == np.float64
            and counts.flags.c_contiguous
            and counts.flags.aligned
            and dispersion.flags.aligned
        ):
            direct = counts[~small]
            np.add(theta, direct, out=direct)
            psi(direct, out=direct)
            np.subtract(direct, psi(theta), out=direct)
            np.multiply(theta, direct, out=direct)
            output[~small] = direct
        else:
            output[~small] = theta * (psi(theta + counts[~small]) - psi(theta))
        return output
    phi = xp.minimum(dispersion, cutoff)[:, None]
    series = _scaled_digamma_series(phi, counts, xp=xp)
    theta = (1.0 / dispersion)[:, None]
    # Bound the unused branch too, avoiding cancellation at huge theta.
    direct_theta = xp.minimum(theta, 1.0 / cutoff)
    direct = direct_theta * (psi(direct_theta + counts) - psi(direct_theta))
    return xp.where(dispersion[:, None] <= cutoff, series, direct)


def _cox_reid_likelihood_score(
    dispersion: np.ndarray,
    inverse_dispersion: np.ndarray,
    y: np.ndarray,
    mu: np.ndarray,
) -> np.ndarray:
    scaled_mu = mu * dispersion[:, None]
    inverse = inverse_dispersion[:, None]
    if (
        mu.dtype == np.float64
        and mu.flags.c_contiguous
        and mu.ndim == 2
        and mu.size > 0
        and scaled_mu.shape == mu.shape
        and scaled_mu.flags.c_contiguous
        and np.all(scaled_mu >= 1.0e-4)
    ):
        likelihood_term = np.log1p(scaled_mu) - mu / (mu + inverse)
    else:
        likelihood_term = np.empty_like(scaled_mu)
        tiny = scaled_mu < 1.0e-10
        small = (scaled_mu >= 1.0e-10) & (scaled_mu < 1.0e-4)
        regular = ~(tiny | small)
        likelihood_term[tiny] = scaled_mu[tiny] ** 2 * (
            1.0 / (1.0 + scaled_mu[tiny]) - 0.5
        )
        inverse_grid = np.broadcast_to(inverse, mu.shape)
        suggestion = np.log1p(scaled_mu[small]) - mu[small] / (
            mu[small] + inverse_grid[small]
        )
        upper = scaled_mu[small] ** 2 / (1.0 + scaled_mu[small])
        lower = scaled_mu[small] ** 2 * (1.0 / (1.0 + scaled_mu[small]) - 0.5)
        likelihood_term[small] = np.clip(suggestion, lower, upper)
        likelihood_term[regular] = np.log1p(scaled_mu[regular]) - mu[regular] / (
            mu[regular] + inverse_grid[regular]
        )
    if (
        type(mu) is np.ndarray
        and type(y) is np.ndarray
        and type(likelihood_term) is np.ndarray
        and type(inverse_dispersion) is np.ndarray
        and mu.ndim == 2
        and y.shape == likelihood_term.shape == mu.shape
        and inverse_dispersion.shape == (mu.shape[0],)
        and mu.dtype
        == y.dtype
        == likelihood_term.dtype
        == inverse_dispersion.dtype
        == np.float64
        and mu.flags.c_contiguous
        and y.flags.c_contiguous
        and likelihood_term.flags.c_contiguous
        and mu.flags.aligned
        and y.flags.aligned
        and likelihood_term.flags.aligned
        and inverse_dispersion.flags.aligned
    ):
        count_ratio = mu + inverse
        np.divide(y, count_ratio, out=count_ratio)
        np.add(likelihood_term, count_ratio, out=count_ratio)
        return inverse_dispersion * np.sum(count_ratio, axis=1)
    return inverse_dispersion * np.sum(
        likelihood_term + y / (mu + inverse_dispersion[:, None]), axis=1
    )


def _digamma_lookup(y: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Index repeated counts once for the fixed set of bisection rows."""
    if not y.size or not y.flags.c_contiguous or y.shape[1] < 64:
        return None
    # Bound the table by distinct values, even for a very large outlier.
    counts = []
    indices = np.empty(y.shape, dtype=np.intp)
    for i, row in enumerate(y):
        values, inverse = np.unique(row, return_inverse=True)
        if 2 * values.size > y.shape[1]:
            return None
        counts.append(values)
        indices[i] = inverse
    width = max(values.size for values in counts)
    table = np.zeros((len(counts), width), dtype=np.float64)
    for i, values in enumerate(counts):
        table[i, : values.size] = values
    indices += np.arange(len(counts), dtype=np.intp)[:, None] * width
    return table, indices


def _cox_reid_score_batch(
    log_dispersion: np.ndarray,
    y: np.ndarray,
    mu: np.ndarray,
    *,
    lookup: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Evaluate independent Cox--Reid scores in one float64 gene block."""
    dispersion = np.exp(np.asarray(log_dispersion, dtype=np.float64))
    inverse_dispersion = 1.0 / dispersion
    # Release the likelihood temporaries before allocating the digamma work set.
    likelihood_score = _cox_reid_likelihood_score(dispersion, inverse_dispersion, y, mu)
    if lookup is None:
        digamma_score = np.sum(_scaled_digamma_difference(dispersion, y), axis=1)
    else:
        counts, indices = lookup
        values = _scaled_digamma_difference(dispersion, counts)
        # Gather in cell order to preserve the float64 reduction exactly.
        digamma_score = np.sum(values.ravel()[indices], axis=1)

    if (
        type(mu) is np.ndarray
        and mu.dtype == np.float64
        and mu.ndim == 2
        and mu.flags.c_contiguous
        and mu.flags.aligned
        and dispersion.shape == (mu.shape[0],)
    ):
        weights = dispersion[:, None] * mu
        np.add(1.0, weights, out=weights)
        np.divide(mu, weights, out=weights)
    else:
        weights = mu / (1.0 + dispersion[:, None] * mu)
    adjustment = (
        0.5
        * dispersion
        * _COX_REID_CORRECTION
        * np.sum(weights * weights, axis=1, dtype=np.float64)
        / (np.sum(weights, axis=1, dtype=np.float64) + 1.0e-6)
    )
    return likelihood_score - digamma_score + adjustment


def fit_cox_reid_offset_batch(y: np.ndarray, exposure: np.ndarray) -> list[GeneFit]:
    """Fit a dense gene block with batched safeguarded dispersion roots."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != exposure.size:
        raise ValueError("batched counts must be genes by exposure-sized cells")
    means = np.mean(y, axis=1, dtype=np.float64)
    if np.any(means == 0.0):
        raise ValueError("batched Cox-Reid rows must contain at least one count")
    variances = np.var(y, axis=1, ddof=1, dtype=np.float64)
    initial_dispersion = np.maximum(
        (variances - means / float(np.mean(exposure))) / means**2, 0.0
    )
    preliminary = [
        offset_intercept(row, exposure, float(dispersion))
        for row, dispersion in zip(y, initial_dispersion, strict=True)
    ]
    intercept = np.asarray([value[0] for value in preliminary])
    intercept_iterations = np.asarray([value[1] for value in preliminary])
    mu = np.exp(intercept[:, None]) * exposure[None, :]

    lower = np.full(y.shape[0], np.log(_DISPERSION_FLOOR), dtype=np.float64)
    lower_score = _cox_reid_score_batch(lower, y, mu)
    poisson = lower_score < 0.0
    upper_dispersion = np.minimum(
        np.maximum(initial_dispersion, _DISPERSION_FLOOR * 4.0),
        _DISPERSION_CEILING,
    )
    upper_score = _cox_reid_score_batch(np.log(upper_dispersion), y, mu)
    expansion_iterations = np.zeros(y.shape[0], dtype=np.int64)
    expanding = (
        (~poisson) & (upper_score > 0.0) & (upper_dispersion < _DISPERSION_CEILING)
    )
    while np.any(expanding):
        upper_dispersion[expanding] = np.minimum(
            upper_dispersion[expanding] * 4.0, _DISPERSION_CEILING
        )
        expanding_indices = np.flatnonzero(expanding)
        upper_score[expanding_indices] = _cox_reid_score_batch(
            np.log(upper_dispersion[expanding_indices]),
            y[expanding_indices],
            mu[expanding_indices],
        )
        expansion_iterations[expanding_indices] += 1
        expanding = (
            (~poisson) & (upper_score > 0.0) & (upper_dispersion < _DISPERSION_CEILING)
        )

    ceiling = (~poisson) & (upper_score > 0.0)
    bracketed = ~(poisson | ceiling)
    upper = np.log(upper_dispersion)
    root_iterations = np.zeros(y.shape[0], dtype=np.int64)
    if np.any(bracketed):
        counts, means = y[bracketed], mu[bracketed]
        lookup = _digamma_lookup(counts)
        lo, hi = lower[bracketed], upper[bracketed]
        bisections = 48
        for _ in range(bisections):
            midpoint = 0.5 * (lo + hi)
            score = _cox_reid_score_batch(midpoint, counts, means, lookup=lookup)
            positive = score > 0.0
            lo[positive] = midpoint[positive]
            hi[~positive] = midpoint[~positive]
        lower[bracketed], upper[bracketed] = lo, hi
        root_iterations[bracketed] = bisections

    dispersion = np.exp(0.5 * (lower + upper))
    dispersion[poisson] = 0.0
    dispersion[ceiling] = _DISPERSION_CEILING
    theta = np.divide(
        1.0,
        dispersion,
        out=np.full_like(dispersion, np.inf),
        where=dispersion != 0.0,
    )
    output: list[GeneFit] = []
    log_exposure = np.log(exposure)
    for index in range(y.shape[0]):
        objective = _cox_reid_objective(
            y[index], mu[index], intercept[index], theta[index], log_exposure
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


def fit_cox_reid_offset(y: np.ndarray, exposure: np.ndarray) -> GeneFit:
    """Estimate an offset NB2 model with Cox--Reid adjusted dispersion."""
    mean = float(np.mean(y))
    if mean == 0.0:
        return GeneFit(
            intercept=-np.inf,
            theta=np.inf,
            converged=True,
            objective=0.0,
            iterations=0,
            message="all-zero offset fit",
        )
    variance = float(np.var(y, ddof=1))
    initial_dispersion = max(
        (variance - mean / float(np.mean(exposure))) / mean**2,
        0.0,
    )
    preliminary_intercept, beta_iterations = offset_intercept(
        y,
        exposure,
        initial_dispersion,
    )
    mu = np.exp(preliminary_intercept) * exposure

    lower = float(np.log(_DISPERSION_FLOOR))
    lower_score = _cox_reid_score(lower, y, mu)
    dispersion_iterations = 0
    if lower_score < 0.0:
        dispersion = 0.0
    else:
        upper_dispersion = min(
            max(initial_dispersion, _DISPERSION_FLOOR * 4.0),
            _DISPERSION_CEILING,
        )
        upper_score = _cox_reid_score(np.log(upper_dispersion), y, mu)
        while upper_score > 0.0 and upper_dispersion < _DISPERSION_CEILING:
            upper_dispersion = min(upper_dispersion * 4.0, _DISPERSION_CEILING)
            upper_score = _cox_reid_score(np.log(upper_dispersion), y, mu)
            dispersion_iterations += 1
        if upper_score > 0.0:
            dispersion = _DISPERSION_CEILING
        else:
            root, result = brentq(
                _cox_reid_score,
                lower,
                np.log(upper_dispersion),
                args=(y, mu),
                xtol=1.0e-10,
                rtol=1.0e-14,
                full_output=True,
            )
            dispersion = float(np.exp(root))
            dispersion_iterations += int(result.iterations)

    theta = np.inf if dispersion == 0.0 else 1.0 / dispersion
    objective = _cox_reid_objective(
        y, mu, preliminary_intercept, theta, np.log(exposure)
    )
    return GeneFit(
        intercept=preliminary_intercept,
        theta=float(theta),
        converged=True,
        objective=objective,
        iterations=beta_iterations + dispersion_iterations,
        message="Cox-Reid adjusted dispersion fit",
    )


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values, kind="stable")
    sorted_weights = weights[order]
    index = np.searchsorted(
        np.cumsum(sorted_weights), np.sum(sorted_weights) / 2.0, side="left"
    )
    return float(values[order[index]])


def local_median_dispersion_trend(
    abundance: np.ndarray,
    dispersion: np.ndarray,
    *,
    points: float | None = None,
    gene_bin_size: int | None = None,
) -> np.ndarray:
    """Fit the abundance-local weighted-median dispersion trend."""
    size = abundance.size
    if size == 0:
        return np.empty(0, dtype=np.float64)
    if gene_bin_size is not None:
        if gene_bin_size < 1:
            raise ValueError("gene_bin_size must be positive or None")
        if size > gene_bin_size:
            output = np.empty(size, dtype=np.float64)
            for start in range(0, size, gene_bin_size):
                stop = min(start + gene_bin_size, size)
                output[start:stop] = local_median_dispersion_trend(
                    abundance[start:stop],
                    dispersion[start:stop],
                    points=points,
                )
            return output
    points = max(100.0, 0.1 * size) if points is None else points
    points = min(size, max(1.0, points))
    half = int(np.floor(points / 2.0))
    order = np.argsort(abundance, kind="stable")
    sorted_dispersion = dispersion[order]
    trend = np.empty(size, dtype=np.float64)
    if size - half <= half:
        weights = np.exp(-0.5 * np.linspace(-3.0, 3.0, size) ** 2)
        trend.fill(_weighted_median(sorted_dispersion, weights))
    else:
        weights = np.exp(-0.5 * np.linspace(-3.0, 3.0, 2 * half + 1) ** 2)
        for center in range(half, size - half):
            trend[center] = _weighted_median(
                sorted_dispersion[center - half : center + half + 1], weights
            )
        trend[:half] = trend[half]
        trend[size - half :] = trend[size - half - 1]
    output = np.empty(size, dtype=np.float64)
    output[order] = trend
    return output
