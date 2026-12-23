"""Probability metrics for independent photon counts."""

import pytest

from opm_processing.simulation.backend import xp
from opm_processing.simulation.metrics import poisson_log_ratio_moments

pytestmark = pytest.mark.unit


def test_poisson_log_ratio_moments(exposure_ms):
    """Mean and variance scale linearly with the common exposure time."""
    rates = xp.asarray([24, 240], dtype=xp.float64)
    alternative = rates[::-1]
    baseline = xp.asarray(poisson_log_ratio_moments(rates, alternative))
    assert xp.all(baseline > 0)
    # Swapping the rates makes the log ratio proportional to the count difference.
    low, high = rates
    log_ratio = xp.log(high / low)
    xp.testing.assert_allclose(
        baseline,
        xp.stack(((high - low) * log_ratio, (high + low) * log_ratio**2)),
        rtol=xp.finfo(rates.dtype).resolution,
    )
    moments = poisson_log_ratio_moments(rates * exposure_ms, alternative * exposure_ms)
    xp.testing.assert_allclose(
        xp.asarray(moments),
        exposure_ms * baseline,
        rtol=xp.finfo(rates.dtype).resolution,
    )
