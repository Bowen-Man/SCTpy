from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.optimize import brentq

# R's public ksmooth contract places Gaussian quartiles at +/- 0.25 * bandwidth.
# A standard normal has quartiles +/- 0.67448975..., hence sigma = bandwidth / this.
_NORMAL_BANDWIDTH_TO_SIGMA = 4.0 * 0.6744897501960817
_NORMAL_KERNEL_ROUGHNESS = 1.0 / (2.0 * np.sqrt(np.pi))
_LOG_10 = np.log(10.0)

DispersionRegularization = Literal["native", "sct_v2"]
RegularizationMethod = Literal["native", "r_stats"]
RegularizationSupport = Literal["extrapolate", "clamp"]


def _normal_derivative_functional(
    x: np.ndarray,
    *,
    bandwidth: float,
    order: int,
    block_size: int = 256,
) -> float:
    """Evaluate the diagonal-in Gaussian derivative functional.

    This is the double-sum estimator defined by Sheather and Jones (1991),
    equations 12--13.  Blocking limits the temporary working set without
    changing the mathematical estimator.
    """
    if order not in (4, 6):
        raise ValueError("only fourth and sixth derivatives are supported")
    if not np.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("bandwidth must be finite and positive")

    total = 0.0
    normalizer = 1.0 / np.sqrt(2.0 * np.pi)
    # Form terms in cache-sized tiles but sum the same complete blocks.
    tile = max(1, (1 << 15) // max(1, x.size))
    terms = np.empty((min(block_size, x.size), x.size), dtype=np.float64)
    for start in range(0, x.size, block_size):
        stop = min(start + block_size, x.size)
        for first in range(start, stop, tile):
            last = min(first + tile, stop)
            squared = (x[first:last, None] - x[None, :]) / bandwidth
            np.square(squared, out=squared)
            density = normalizer * np.exp(-0.5 * squared)
            if order == 4:
                polynomial = squared * squared - 6.0 * squared + 3.0
            else:
                polynomial = (
                    squared * squared * squared
                    - 15.0 * squared * squared
                    + 45.0 * squared
                    - 15.0
                )
            np.multiply(polynomial, density, out=terms[first - start : last - start])
        total += float(np.sum(terms[: stop - start], dtype=np.float64))

    denominator = x.size * (x.size - 1) * bandwidth ** (order + 1)
    value = total / denominator
    return value if order == 4 else -value


def sheather_jones_bandwidth(x: np.ndarray, *, adjust: float) -> float:
    """Solve the Sheather--Jones Gaussian-kernel bandwidth equation.

    The implementation follows the published solve-the-equation definition,
    including the diagonal terms.  It is intentionally expressed in NumPy
    rather than through an R-math compatibility layer.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("x must be one-dimensional")
    if x.size < 3:
        return robust_bandwidth(x, adjust=adjust)

    q25, q75 = np.percentile(x, [25.0, 75.0])
    interquartile_range = float(q75 - q25)
    if not np.isfinite(interquartile_range) or interquartile_range <= 0.0:
        return robust_bandwidth(x, adjust=adjust)

    n = float(x.size)
    pilot_a = 0.920 * interquartile_range * n ** (-1.0 / 7.0)
    pilot_b = 0.912 * interquartile_range * n ** (-1.0 / 9.0)
    second_derivative_roughness = _normal_derivative_functional(
        x, bandwidth=pilot_a, order=4
    )
    third_derivative_roughness = _normal_derivative_functional(
        x, bandwidth=pilot_b, order=6
    )
    if (
        not np.isfinite(second_derivative_roughness)
        or not np.isfinite(third_derivative_roughness)
        or second_derivative_roughness <= 0.0
        or third_derivative_roughness <= 0.0
    ):
        return robust_bandwidth(x, adjust=adjust)

    pilot_ratio = 1.357 * (
        second_derivative_roughness / third_derivative_roughness
    ) ** (1.0 / 7.0)

    def equation(bandwidth: float) -> float:
        alpha = pilot_ratio * bandwidth ** (5.0 / 7.0)
        roughness = _normal_derivative_functional(x, bandwidth=alpha, order=4)
        if not np.isfinite(roughness) or roughness <= 0.0:
            return np.inf
        estimate = (_NORMAL_KERNEL_ROUGHNESS / (n * roughness)) ** 0.2
        return float(estimate - bandwidth)

    initial = robust_bandwidth(x, adjust=1.0)
    lower = max(initial * 0.1, np.finfo(np.float64).eps)
    upper = initial * 2.0
    lower_value = equation(lower)
    upper_value = equation(upper)
    for _ in range(20):
        if np.signbit(lower_value) != np.signbit(upper_value):
            break
        if lower_value < 0.0:
            lower *= 0.5
            lower_value = equation(lower)
        else:
            upper *= 2.0
            upper_value = equation(upper)
    else:
        return initial * adjust

    def bracketed_equation(point: float) -> float:
        # Reuse the two quadratic-cost evaluations already made above.
        if point == lower:
            return lower_value
        if point == upper:
            return upper_value
        return equation(point)

    root = brentq(bracketed_equation, lower, upper, xtol=max(lower * 1.0e-6, 1.0e-12))
    return float(root * adjust)


def _r_stats_pair_counts(
    x: np.ndarray, *, bins: int = 1000
) -> tuple[float, np.ndarray]:
    width = float(np.ptp(x)) * 1.01 / bins
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError("x must contain at least two distinct finite values")

    if x.size > bins // 2:
        locations = np.trunc(np.abs(x) / width) * np.sign(x)
        locations = locations.astype(np.int64)
        locations -= np.min(locations)
        frequencies = np.bincount(locations, minlength=bins)[:bins]
        counts = np.zeros(bins, dtype=np.float64)
        counts[0] = np.sum(frequencies * (frequencies - 1), dtype=np.float64) / 2.0
        last = int(np.max(locations))
        for lag in range(1, last + 1):
            counts[lag] = np.dot(frequencies[lag:], frequencies[:-lag])
        return width, counts

    integer_limit = np.iinfo(np.int32)
    if np.min(x) / width < integer_limit.min or np.max(x) / width > integer_limit.max:
        locations = np.trunc((x - np.min(x)) / width).astype(np.int64)
    else:
        locations = np.trunc(x / width).astype(np.int64)
    distances = np.abs(locations[:, None] - locations[None, :])
    lower_triangle = distances[np.tril_indices(x.size, k=-1)]
    counts = np.bincount(lower_triangle, minlength=bins)[:bins].astype(np.float64)
    return width, counts


def _r_stats_derivative_functional(
    counts: np.ndarray,
    *,
    sample_size: int,
    bin_width: float,
    bandwidth: float,
    order: int,
) -> float:
    squared = (np.arange(counts.size, dtype=np.float64) * bin_width / bandwidth) ** 2
    keep = squared < 1000.0
    squared = squared[keep]
    if order == 4:
        polynomial = squared**2 - 6.0 * squared + 3.0
        diagonal = 3.0 * sample_size
    elif order == 6:
        polynomial = squared**3 - 15.0 * squared**2 + 45.0 * squared - 15.0
        diagonal = -15.0 * sample_size
    else:
        raise ValueError("only fourth and sixth derivatives are supported")
    pair_sum = np.sum(
        np.exp(-0.5 * squared) * polynomial * counts[keep], dtype=np.float64
    )
    numerator = 2.0 * pair_sum + diagonal
    denominator = (
        sample_size
        * (sample_size - 1)
        * bandwidth ** (order + 1)
        * np.sqrt(2.0 * np.pi)
    )
    return float(numerator / denominator)


def r_stats_sj_bandwidth(x: np.ndarray, *, adjust: float) -> float:
    """Return the public ``stats::bw.SJ(method="ste")`` bandwidth semantics."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("x must be one-dimensional")
    if x.size < 3 or not np.all(np.isfinite(x)) or np.ptp(x) <= 0.0:
        return robust_bandwidth(x, adjust=adjust)

    n = x.size
    q25, q75 = np.percentile(x, [25.0, 75.0])
    scale = min(float(np.std(x, ddof=1)), float((q75 - q25) / 1.349))
    if not np.isfinite(scale) or scale <= 0.0:
        return robust_bandwidth(x, adjust=adjust)

    bin_width, counts = _r_stats_pair_counts(x)

    def functional(bandwidth: float, order: int) -> float:
        return _r_stats_derivative_functional(
            counts,
            sample_size=n,
            bin_width=bin_width,
            bandwidth=bandwidth,
            order=order,
        )

    pilot_a = 1.24 * scale * n ** (-1.0 / 7.0)
    pilot_b = 1.23 * scale * n ** (-1.0 / 9.0)
    third_derivative = -functional(pilot_b, 6)
    second_derivative = functional(pilot_a, 4)
    if third_derivative <= 0.0 or second_derivative <= 0.0:
        return robust_bandwidth(x, adjust=adjust)

    alpha = 1.357 * (second_derivative / third_derivative) ** (1.0 / 7.0)
    constant = 1.0 / (2.0 * np.sqrt(np.pi) * n)

    def equation(bandwidth: float) -> float:
        roughness = functional(alpha * bandwidth ** (5.0 / 7.0), 4)
        if not np.isfinite(roughness) or roughness <= 0.0:
            return np.inf
        return float((constant / roughness) ** 0.2 - bandwidth)

    upper = 1.144 * scale * n ** (-0.2)
    lower = 0.1 * upper
    lower_value = equation(lower)
    upper_value = equation(upper)
    for attempt in range(1, 100):
        if np.signbit(lower_value) != np.signbit(upper_value):
            break
        if attempt % 2:
            upper *= 1.2
            upper_value = equation(upper)
        else:
            lower /= 1.2
            lower_value = equation(lower)
    else:
        return robust_bandwidth(x, adjust=adjust)

    root = brentq(
        equation,
        lower,
        upper,
        xtol=max(0.1 * lower, np.finfo(np.float64).eps),
        rtol=4.0 * np.finfo(np.float64).eps,
    )
    return float(root * adjust)


def robust_bandwidth(x: np.ndarray, *, adjust: float) -> float:
    """Silverman-style robust bandwidth for a Gaussian kernel smoother."""
    if x.size < 2:
        return 1.0
    standard_deviation = float(np.std(x, ddof=1))
    q25, q75 = np.percentile(x, [25.0, 75.0])
    robust_scale = float((q75 - q25) / 1.349)
    candidates = [value for value in (standard_deviation, robust_scale) if value > 0]
    scale = min(candidates) if candidates else float(np.ptp(x))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = max(float(np.max(np.abs(x))), 1.0) * np.finfo(np.float64).eps
    bandwidth = 0.9 * scale * x.size ** (-0.2) * adjust
    floor = max(float(np.max(np.abs(x))), 1.0) * np.sqrt(np.finfo(np.float64).eps)
    return max(float(bandwidth), floor)


def gaussian_nadaraya_watson(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_predict: np.ndarray,
    *,
    bandwidth: float,
    block_size: int = 512,
) -> np.ndarray:
    return _gaussian_curves(
        x_train, x_predict, y_train, bandwidth=bandwidth, block_size=block_size
    )[0]


def _gaussian_curves(
    x_train: np.ndarray,
    x_predict: np.ndarray,
    *curves: np.ndarray,
    bandwidth: float,
    block_size: int = 512,
) -> tuple[np.ndarray, ...]:
    """Share Gaussian weights while keeping each matrix-vector product separate."""
    sigma = bandwidth / _NORMAL_BANDWIDTH_TO_SIGMA
    outputs = tuple(np.empty_like(x_predict, dtype=np.float64) for _ in curves)
    for start in range(0, x_predict.size, block_size):
        stop = min(start + block_size, x_predict.size)
        weights = (x_predict[start:stop, None] - x_train[None, :]) / sigma
        np.square(weights, out=weights)
        weights *= -0.5
        weights -= np.max(weights, axis=1, keepdims=True)
        np.exp(weights, out=weights)
        totals = weights.sum(axis=1)
        for curve, output in zip(curves, outputs, strict=True):
            output[start:stop] = (weights @ curve) / totals
    return outputs


def r_stats_ksmooth_normal(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_predict: np.ndarray,
    *,
    bandwidth: float,
) -> np.ndarray:
    """Evaluate the public normal-kernel ``stats::ksmooth`` convention."""
    (output,) = _r_stats_ksmooth_normal_curves(
        x_train, x_predict, y_train, bandwidth=bandwidth
    )
    return output


def _r_stats_ksmooth_normal_curves(
    x_train: np.ndarray,
    x_predict: np.ndarray,
    *curves: np.ndarray,
    bandwidth: float,
) -> tuple[np.ndarray, ...]:
    if not np.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("bandwidth must be finite and positive")
    if len(curves) > 1:
        limits = np.finfo(np.float64)
        # Keep per-curve floating-point error order outside the shared path.
        if (
            np.geterr()["under"] != "ignore"
            or not limits.tiny * 4.0 <= bandwidth <= limits.max / 4.0
            or not all(
                x.dtype == np.float64 and np.all(np.abs(x) <= limits.max / 4.0)
                for x in (x_train, x_predict)
            )
            or not all(np.all(np.isfinite(y)) for y in curves)
        ):
            return tuple(
                r_stats_ksmooth_normal(x_train, y, x_predict, bandwidth=bandwidth)
                for y in curves
            )
    if (
        len(curves) == 2
        and all(
            type(values) is np.ndarray
            and values.ndim == 1
            and values.dtype == np.float64
            for values in (x_train, x_predict, *curves)
        )
        and x_predict.size > 1
        and all(y.shape == x_train.shape for y in curves)
        and type(bandwidth) in (float, np.float64)
        and np.geterr()
        == {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
    ):
        # Group by bits to keep the two signed zeros distinct.
        _, first, inverse = np.unique(
            x_predict.view(np.uint64), return_index=True, return_inverse=True
        )
        if first.size < x_predict.size:
            order = np.argsort(first)
            try:
                with np.errstate(divide="raise", invalid="raise", over="raise"):
                    predicted = _r_stats_ksmooth_normal_predict(
                        x_train,
                        x_predict[first[order]],
                        curves,
                        bandwidth=bandwidth,
                        batch_bounds=True,
                    )
            except FloatingPointError:
                # Replay in the caller's error mode and original order.
                pass
            else:
                positions = np.empty_like(order)
                positions[order] = np.arange(order.size, dtype=order.dtype)
                restore = positions[inverse]
                return tuple(y[restore] for y in predicted)
    return _r_stats_ksmooth_normal_predict(
        x_train, x_predict, curves, bandwidth=bandwidth
    )


def _r_stats_ksmooth_normal_predict(
    x_train: np.ndarray,
    x_predict: np.ndarray,
    curves: tuple[np.ndarray, ...],
    *,
    bandwidth: float,
    batch_bounds: bool = False,
) -> tuple[np.ndarray, ...]:
    order = np.argsort(x_train, kind="stable")
    x_sorted = np.asarray(x_train, dtype=np.float64)[order]
    sorted_curves = tuple(np.asarray(y, dtype=np.float64)[order] for y in curves)
    outputs = tuple(np.empty_like(x_predict, dtype=np.float64) for _ in curves)
    curve_outputs = tuple(zip(sorted_curves, outputs, strict=True))
    sigma = bandwidth * 0.3706506
    cutoff = 4.0 * sigma
    bounds = None
    if batch_bounds:
        bounds = (
            np.searchsorted(x_sorted, x_predict - cutoff, side="left"),
            np.searchsorted(x_sorted, x_predict + cutoff, side="right"),
        )
    for index, point in enumerate(x_predict):
        if bounds is None:
            start = int(np.searchsorted(x_sorted, point - cutoff, side="left"))
            stop = int(np.searchsorted(x_sorted, point + cutoff, side="right"))
        else:
            start, stop = int(bounds[0][index]), int(bounds[1][index])
        if start == stop:
            for output in outputs:
                output[index] = np.nan
            continue
        distance = (x_sorted[start:stop] - point) / sigma
        weights = np.exp(-0.5 * distance**2)
        weight_sum = None
        for y_sorted, output in curve_outputs:
            weighted_sum = np.dot(weights, y_sorted[start:stop])
            if weight_sum is None:
                weight_sum = np.sum(weights)
            output[index] = weighted_sum / weight_sum
    return outputs


def _mad_outliers(residual: np.ndarray, *, threshold: float) -> np.ndarray:
    center = float(np.median(residual))
    scale = 1.4826 * float(np.median(np.abs(residual - center)))
    if not np.isfinite(scale) or scale <= np.finfo(np.float64).eps:
        return np.zeros(residual.shape, dtype=bool)
    return np.abs(residual - center) > threshold * scale


def _robust_scale_by_bin(
    values: np.ndarray, coordinates: np.ndarray, breaks: np.ndarray
) -> np.ndarray:
    bin_index = np.searchsorted(breaks, coordinates, side="left") - 1
    scores = np.zeros(values.shape, dtype=np.float64)
    for index in np.unique(bin_index):
        members = bin_index == index
        local = values[members]
        center = float(np.median(local))
        scale = 1.4826 * float(np.median(np.abs(local - center)))
        scores[members] = (local - center) / (scale + np.finfo(np.float64).eps)
    return scores


def r_stats_binned_outliers(
    coordinates: np.ndarray,
    values: np.ndarray,
    *,
    threshold: float,
) -> np.ndarray:
    """Apply the two-grid, abundance-local robust-score outlier rule."""
    base_bandwidth = r_stats_sj_bandwidth(coordinates, adjust=1.0)
    bin_width = float(np.ptp(coordinates)) * base_bandwidth / 2.0
    if not np.isfinite(bin_width) or bin_width <= 0.0:
        return np.zeros(values.shape, dtype=bool)
    epsilon = 10.0 * np.finfo(np.float64).eps
    low = float(np.min(coordinates)) - epsilon
    high = float(np.max(coordinates)) + bin_width
    first_breaks = np.arange(low, high + epsilon, bin_width)
    second_breaks = np.arange(low - bin_width / 2.0, high + epsilon, bin_width)
    first = _robust_scale_by_bin(values, coordinates, first_breaks)
    second = _robust_scale_by_bin(values, coordinates, second_breaks)
    return np.minimum(np.abs(first), np.abs(second)) > threshold


def _dispersion_target(
    gene_mean: np.ndarray,
    geometric_mean: np.ndarray,
    theta: np.ndarray,
    *,
    mode: DispersionRegularization,
) -> np.ndarray:
    if mode == "native":
        return np.log10(gene_mean / theta)
    if mode == "sct_v2":
        return np.log1p(geometric_mean / theta) / _LOG_10
    raise ValueError(f"unknown dispersion regularization mode: {mode}")


def _theta_from_dispersion(
    gene_mean: np.ndarray,
    geometric_mean: np.ndarray,
    dispersion: np.ndarray,
    *,
    mode: DispersionRegularization,
) -> np.ndarray:
    if mode == "native":
        return gene_mean / np.power(10.0, dispersion)
    if mode == "sct_v2":
        denominator = np.expm1(_LOG_10 * dispersion)
        theta = np.full(dispersion.shape, np.inf, dtype=np.float64)
        np.divide(geometric_mean, denominator, out=theta, where=denominator > 0.0)
        return theta
    raise ValueError(f"unknown dispersion regularization mode: {mode}")


def _regularization_prediction_points(
    x_train: np.ndarray,
    x_predict: np.ndarray,
    *,
    support: RegularizationSupport,
) -> np.ndarray:
    if support == "extrapolate":
        return x_predict
    if support == "clamp":
        return np.clip(x_predict, np.min(x_train), np.max(x_train))
    raise ValueError(f"unknown regularization support policy: {support}")


def regularize_parameters(
    *,
    gene_mean: np.ndarray,
    geometric_mean: np.ndarray,
    raw_intercept: np.ndarray,
    raw_theta: np.ndarray,
    training_mask: np.ndarray,
    outlier_evaluation_mask: np.ndarray,
    prediction_mask: np.ndarray,
    bandwidth_adjust: float,
    outlier_mad_threshold: float,
    theta_min: float,
    theta_max: float,
    dispersion_regularization: DispersionRegularization,
    regularization_method: RegularizationMethod,
    regularization_support: RegularizationSupport,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    train_indices = np.flatnonzero(training_mask)
    predict_indices = np.flatnonzero(prediction_mask)
    if train_indices.size == 0:
        raise RuntimeError("no converged non-Poisson genes are available to regularize")

    x_train = np.log10(np.maximum(geometric_mean[train_indices], np.finfo(float).tiny))
    intercept_train = raw_intercept[train_indices]
    od_train = _dispersion_target(
        gene_mean[train_indices],
        geometric_mean[train_indices],
        raw_theta[train_indices],
        mode=dispersion_regularization,
    )
    if regularization_method == "native":
        bandwidth_selector = sheather_jones_bandwidth
    elif regularization_method == "r_stats":
        bandwidth_selector = r_stats_sj_bandwidth
    else:
        raise ValueError(f"unknown regularization method: {regularization_method}")
    bandwidth = bandwidth_selector(x_train, adjust=bandwidth_adjust)

    outlier = np.zeros(raw_intercept.shape, dtype=bool)
    if train_indices.size >= 4:
        if regularization_method == "r_stats":
            evaluation_indices = np.flatnonzero(outlier_evaluation_mask)
            evaluation_x = np.log10(
                np.maximum(geometric_mean[evaluation_indices], np.finfo(float).tiny)
            )
            evaluation_intercept = raw_intercept[evaluation_indices]
            evaluation_od = _dispersion_target(
                gene_mean[evaluation_indices],
                geometric_mean[evaluation_indices],
                raw_theta[evaluation_indices],
                mode=dispersion_regularization,
            )
            finite = (
                np.isfinite(evaluation_x)
                & np.isfinite(evaluation_intercept)
                & np.isfinite(evaluation_od)
            )
            evaluation_indices = evaluation_indices[finite]
            evaluation_x = evaluation_x[finite]
            evaluation_intercept = evaluation_intercept[finite]
            evaluation_od = evaluation_od[finite]
            local_outlier = r_stats_binned_outliers(
                evaluation_x,
                evaluation_intercept,
                threshold=outlier_mad_threshold,
            ) | r_stats_binned_outliers(
                evaluation_x, evaluation_od, threshold=outlier_mad_threshold
            )
            outlier[evaluation_indices[local_outlier]] = True
        else:
            initial_intercept, initial_od = _gaussian_curves(
                x_train, x_train, intercept_train, od_train, bandwidth=bandwidth
            )
            local_outlier = _mad_outliers(
                intercept_train - initial_intercept, threshold=outlier_mad_threshold
            ) | _mad_outliers(od_train - initial_od, threshold=outlier_mad_threshold)
            outlier[train_indices[local_outlier]] = True
        retained = ~outlier[train_indices]
        if np.count_nonzero(retained) >= 3:
            x_train = x_train[retained]
            intercept_train = intercept_train[retained]
            od_train = od_train[retained]
            bandwidth = bandwidth_selector(x_train, adjust=bandwidth_adjust)

    x_predict = np.log10(
        np.maximum(geometric_mean[predict_indices], np.finfo(float).tiny)
    )
    x_predict = _regularization_prediction_points(
        x_train, x_predict, support=regularization_support
    )
    regularized_intercept = np.full(raw_intercept.shape, np.nan, dtype=np.float64)
    regularized_theta = np.full(raw_theta.shape, np.nan, dtype=np.float64)
    if regularization_method == "r_stats":
        intercept_predict, od_predict = _r_stats_ksmooth_normal_curves(
            x_train, x_predict, intercept_train, od_train, bandwidth=bandwidth
        )
    else:
        intercept_predict, od_predict = _gaussian_curves(
            x_train, x_predict, intercept_train, od_train, bandwidth=bandwidth
        )
    regularized_intercept[predict_indices] = intercept_predict
    theta = _theta_from_dispersion(
        gene_mean[predict_indices],
        geometric_mean[predict_indices],
        od_predict,
        mode=dispersion_regularization,
    )
    regularized_theta[predict_indices] = np.clip(theta, theta_min, theta_max)
    return regularized_intercept, regularized_theta, outlier, bandwidth
