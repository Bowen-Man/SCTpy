import numpy as np
import pytest
from scipy.special import digamma, gammaln

from sctpy import _fit


@pytest.mark.parametrize("theta", [1e-4, 2.75, 1e8])
def test_native_count_lookup_preserves_objective_and_gradient_bits(theta):
    y = np.resize([1.0, 0.0, 7.0, 0.0, 3.0, 22.0, 0.0], 127)
    log_exposure = np.linspace(-2.0, 13.0, y.size)
    parameters = np.array([-5.3, np.log(theta)])
    lookup = _fit._nb_count_lookup(y)
    assert lookup is not None
    value, gradient = _fit._negative_log_likelihood_and_gradient(
        parameters, y, log_exposure, lookup
    )

    intercept, log_theta = parameters
    theta = float(np.exp(log_theta))
    log_mu = intercept + log_exposure
    mu = np.exp(log_mu)
    log_total = np.logaddexp(log_mu, log_theta)
    expected = -np.sum(
        gammaln(y + theta)
        - gammaln(theta)
        - gammaln(y + 1.0)
        + theta * log_theta
        + y * log_mu
        - (y + theta) * log_total
    )
    score = np.sum(
        digamma(y + theta)
        - digamma(theta)
        + log_theta
        + 1.0
        - log_total
        - (y + theta) / (mu + theta)
    )
    slope = np.sum(theta * (y - mu) / (mu + theta))
    assert np.float64(value).tobytes() == expected.tobytes()
    assert gradient.tobytes() == (-np.array([slope, theta * score])).tobytes()


def test_native_count_lookup_preserves_optimizer_result(monkeypatch):
    y = np.resize([0.0, 2.0, 0.0, 9.0, 1.0], 512)
    exposure = np.geomspace(100.0, 3000.0, y.size)
    y.flags.writeable = exposure.flags.writeable = False
    options = dict(theta_min=1e-4, theta_max=1e8, maxiter=200, ftol=1e-10, gtol=1e-6)
    actual = _fit.fit_nb_offset(y, exposure, **options)
    monkeypatch.setattr(_fit, "_nb_count_lookup", lambda y: None)
    assert actual == _fit.fit_nb_offset(y, exposure, **options)


def test_native_count_lookup_skips_unsuitable_rows():
    assert _fit._nb_count_lookup(np.zeros(32)) is None
    assert _fit._nb_count_lookup(np.ones(128, dtype=np.float32)) is None
    assert _fit._nb_count_lookup(np.arange(128.0)) is None
    for value in (-1.0, 1.5, np.nan, np.inf, 2.0**40):
        y = np.zeros(128)
        y[1] = value
        assert _fit._nb_count_lookup(y) is None


def test_compact_digamma_preserves_score_at_branch_boundaries():
    cutoff = (6.0 * np.finfo(np.float64).eps) ** (1.0 / 13.0)
    phi = np.array(
        [1e-8, np.nextafter(cutoff, 0), cutoff, np.nextafter(cutoff, 1), 1e16]
    )
    counts = np.resize([0.0, 1.0, 3.0, 100.0, 7.0, 1.0], (len(phi), 97))
    counts[0, 1] = 2.0**40
    counts[1, :] = 1
    mu = np.broadcast_to(np.geomspace(1e-6, 1e6, 97), counts.shape).copy()
    lookup = _fit._digamma_lookup(counts)
    assert lookup is not None
    table, indices = lookup
    assert table.shape == (len(phi), 6)
    np.testing.assert_array_equal(table.ravel()[indices], counts)
    direct = _fit._scaled_digamma_difference(phi, counts)
    compact = _fit._scaled_digamma_difference(phi, table)
    np.testing.assert_array_equal(compact.ravel()[indices], direct)
    np.testing.assert_array_equal(
        _fit._cox_reid_score_batch(np.log(phi), counts, mu, lookup=lookup),
        _fit._cox_reid_score_batch(np.log(phi), counts, mu),
    )


@pytest.mark.parametrize("cells", [65, 384])
def test_compact_bisection_keeps_row_identity_and_fit_fields(monkeypatch, cells):
    counts = np.resize([0.0, 0.0, 5.0, 1.0, 7.0], (7, cells))
    counts[1::2] = 1.0
    counts[4, 3] = 127.0
    exposure = np.linspace(1.0, 1.5, cells)
    counts.flags.writeable = exposure.flags.writeable = False

    actual = _fit.fit_cox_reid_offset_batch(counts, exposure)
    assert np.isfinite(actual[0].theta) and np.isinf(actual[1].theta)
    monkeypatch.setattr(_fit, "_digamma_lookup", lambda y: None)
    assert actual == _fit.fit_cox_reid_offset_batch(counts, exposure)


def test_digamma_lookup_skips_unprofitable_blocks():
    assert _fit._digamma_lookup(np.arange(128.0)[None, :]) is None
    assert _fit._digamma_lookup(np.ones((3, 12))) is None
    assert _fit._digamma_lookup(np.ones((3, 192))[:, ::2]) is None
