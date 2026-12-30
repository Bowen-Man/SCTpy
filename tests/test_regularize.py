import numpy as np
import pytest

from sctpy._regularize import (
    _dispersion_target,
    _gaussian_curves,
    _normal_derivative_functional,
    _regularization_prediction_points,
    _theta_from_dispersion,
    r_stats_binned_outliers,
    r_stats_ksmooth_normal,
    r_stats_sj_bandwidth,
    sheather_jones_bandwidth,
)


@pytest.mark.parametrize("order", [4, 6])
def test_gaussian_derivative_tiles_retain_block_reduction(order: int) -> None:
    x = np.linspace(-3.0, 2.0, 503) ** 3
    bandwidth = 0.65
    total = 0.0
    for start in range(0, len(x), 256):
        u = (x[start : start + 256, None] - x[None, :]) / bandwidth
        z = u * u
        density = (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * z)
        if order == 4:
            polynomial = z * z - 6.0 * z + 3.0
        else:
            polynomial = z * z * z - 15.0 * z * z + 45.0 * z - 15.0
        total += float(np.sum(polynomial * density))
    expected = total / (x.size * (x.size - 1) * bandwidth ** (order + 1))
    actual = _normal_derivative_functional(x, bandwidth=bandwidth, order=order)
    assert actual == (expected if order == 4 else -expected)


@pytest.mark.parametrize("bandwidth", [0.004, 0.75, 25.0])
def test_shared_kernel_matches_independent_gaussian_curves(bandwidth: float) -> None:
    x = np.repeat(np.linspace(-2.0, 2.0, 23), 3)
    points = np.linspace(-4.0, 5.0, 53)
    curves = (np.cos(x), np.arange(x.size, dtype=np.float64)[::-1])
    actual = _gaussian_curves(x, points, *curves, bandwidth=bandwidth, block_size=16)
    sigma = bandwidth / (4.0 * 0.6744897501960817)
    for curve, result in zip(curves, actual, strict=True):
        for start in range(0, points.size, 16):
            block = points[start : start + 16]
            log_weights = -0.5 * ((block[:, None] - x[None, :]) / sigma) ** 2
            weights = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
            expected = (weights @ curve) / weights.sum(axis=1)
            np.testing.assert_array_equal(result[start : start + 16], expected)


def test_sheather_jones_bandwidth_is_affine_equivariant() -> None:
    x = np.linspace(-1.5, 2.0, 48) + 0.15 * np.sin(np.arange(48))
    bandwidth = sheather_jones_bandwidth(x, adjust=1.0)
    transformed = sheather_jones_bandwidth(4.5 * x + 7.0, adjust=1.0)
    assert bandwidth > 0.0
    assert transformed == pytest.approx(4.5 * bandwidth, rel=1.0e-8)


def test_sheather_jones_adjustment_is_explicit_multiplier() -> None:
    x = np.linspace(-2.0, 1.0, 32) ** 3
    base = sheather_jones_bandwidth(x, adjust=1.0)
    adjusted = sheather_jones_bandwidth(x, adjust=3.0)
    assert adjusted == pytest.approx(3.0 * base, rel=1.0e-12)


def test_r_stats_sj_matches_external_golden_values() -> None:
    small = np.array([-1.4, -0.8, -0.2, 0.1, 0.4, 0.9, 1.5, 2.2])
    large = np.linspace(-2.0, 3.0, 600) + 0.03 * np.sin(np.arange(1, 601))

    assert r_stats_sj_bandwidth(small, adjust=1.0) == pytest.approx(
        1.0067421200429481, rel=1.0e-14
    )
    assert r_stats_sj_bandwidth(large, adjust=1.0) == pytest.approx(
        0.28201580646256219, rel=1.0e-14
    )


def test_r_stats_ksmooth_matches_external_golden_values() -> None:
    x = np.array([-1.4, -0.8, -0.2, 0.1, 0.4, 0.9, 1.5, 2.2])
    y = np.array([0.2, -0.1, 0.5, 1.2, -0.4, 0.8, 1.5, -0.2])
    points = np.array([-1.0, 0.0, 0.7, 1.8])
    expected = np.array(
        [
            0.012414897251106066,
            0.631289142672135761,
            0.382229507017641301,
            0.816812664492320595,
        ]
    )

    actual = r_stats_ksmooth_normal(x, y, points, bandwidth=0.8)

    np.testing.assert_allclose(actual, expected, rtol=2.0e-15, atol=1.0e-15)


def test_r_stats_binned_outliers_matches_external_golden_mask() -> None:
    coordinates = np.linspace(-1.0, 1.0, 40)
    values = 0.2 * coordinates + np.sin(np.arange(1, 41)) / 100.0
    values[[7, 30]] = [3.0, -4.0]

    actual = r_stats_binned_outliers(coordinates, values, threshold=10.0)

    np.testing.assert_array_equal(np.flatnonzero(actual), np.array([7, 30]))


@pytest.mark.parametrize("mode", ["native", "sct_v2"])
def test_dispersion_transform_round_trips_theta(mode: str) -> None:
    gene_mean = np.array([0.03, 0.15, 1.3, 6.0, 24.0])
    geometric_mean = np.array([0.02, 0.1, 1.0, 5.0, 20.0])
    theta = np.array([0.2, 0.5, 2.0, 10.0, 100.0])

    dispersion = _dispersion_target(gene_mean, geometric_mean, theta, mode=mode)
    reconstructed = _theta_from_dispersion(
        gene_mean, geometric_mean, dispersion, mode=mode
    )

    np.testing.assert_allclose(reconstructed, theta, rtol=2.0e-15)


def test_regularization_support_policy_is_explicit() -> None:
    x_train = np.array([-1.0, 0.0, 2.0])
    x_predict = np.array([-3.0, 0.5, 4.0])

    extrapolated = _regularization_prediction_points(
        x_train, x_predict, support="extrapolate"
    )
    clamped = _regularization_prediction_points(x_train, x_predict, support="clamp")

    np.testing.assert_array_equal(extrapolated, x_predict)
    np.testing.assert_array_equal(clamped, np.array([-1.0, 0.5, 2.0]))
