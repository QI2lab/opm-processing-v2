"""Probability metrics for independent photon counts."""

import pytest

from opm_processing.simulation.backend import xp
from opm_processing.simulation.metrics import poisson_log_ratio_moments

pytestmark = pytest.mark.unit


def test_poisson_log_ratio_moments(exposure_ms):
    """Check each rate assignment and their joint result at both exposures."""
    rates = xp.asarray([24, 240], dtype=xp.float64)
    low, high = rates
    difference = high - low
    log_ratio = xp.log(high / low)
    precision = xp.finfo(rates.dtype).resolution

    # The additive rate difference cancels only for the two pixels together.
    forward = (difference - low * log_ratio, low * log_ratio**2)
    reverse = (high * log_ratio - difference, high * log_ratio**2)
    combined = (difference * log_ratio, (high + low) * log_ratio**2)
    for truth, prediction, expected in (
        (low, high, forward),
        (high, low, reverse),
        (rates, rates[::-1], combined),
    ):
        baseline = xp.asarray(poisson_log_ratio_moments(truth, prediction))
        assert xp.all(baseline > 0)
        xp.testing.assert_allclose(baseline, xp.stack(expected), rtol=precision)
        measured = poisson_log_ratio_moments(
            truth * exposure_ms, prediction * exposure_ms
        )
        xp.testing.assert_allclose(
            xp.asarray(measured), baseline * exposure_ms, rtol=precision
        )
