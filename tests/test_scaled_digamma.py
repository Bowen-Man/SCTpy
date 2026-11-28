import math

import numpy as np
import pytest

from sctpy._fit import _scaled_digamma_difference


@pytest.mark.parametrize("regime", ["small", "large", "mixed"])
def test_scaled_digamma_matches_integer_recurrence(regime):
    cutoff = (6.0 * np.finfo(np.float64).eps) ** (1.0 / 13.0)
    groups = {
        "small": [1e-12, 1e-8, cutoff / 2, cutoff],
        "large": [np.nextafter(cutoff, np.inf), 0.5, 2.0, 1e6],
    }
    values = groups.get(regime, groups["small"] + groups["large"])
    dispersion = np.asarray(values)
    counts = np.tile([0, 1, 2, 5, 12, 64, 128], (len(values), 1))[:, ::-1]
    expected = np.array(
        [
            [math.fsum(1.0 / (1.0 + phi * k) for k in range(y)) for y in row]
            for phi, row in zip(dispersion, counts, strict=True)
        ]
    )
    actual = _scaled_digamma_difference(dispersion, counts)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
    np.testing.assert_array_equal(actual[:, -1], np.zeros(len(values)))
