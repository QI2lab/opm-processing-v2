"""Camera probabilities in raw ADU at the configured gain and read noise."""

import pytest

from opm_processing.simulation.backend import special, xp
from opm_processing.simulation.camera_likelihood import (
    camera_log_likelihood,
    read_noise_moments,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.parametrize(("photons", "mean_adu"), [(24, 200), (240, 1100)]),
]


def test_read_noise_moments(camera_calibration, camera_codes, photons, mean_adu):
    """At an integer ADC center the symmetric readout has zero mean error."""
    camera = camera_calibration
    codes = camera_codes.ravel()
    probability, mse, mean, variance = read_noise_moments(codes, codes, photons, camera)
    precision = xp.finfo(probability.dtype).resolution
    xp.testing.assert_allclose(probability.sum(), 1, rtol=precision)
    xp.testing.assert_allclose(mean, mean_adu, rtol=precision)
    xp.testing.assert_allclose(variance, mse, rtol=precision)

    # Gaussian probability between the two edges of the central ADC code.
    half_bin = camera.electrons_per_adu / 2
    mass = special.erf(half_bin / (xp.sqrt(2) * camera.read_noise_e))
    xp.testing.assert_allclose(probability[mean_adu], mass, atol=precision, rtol=0)


def test_camera_log_likelihood(camera_calibration, camera_codes, photons, mean_adu):
    """Integrate the Poisson–Gaussian likelihood over every 16-bit ADC code."""
    codes = camera_codes.ravel()
    tail_probability = 1e-13
    log_probability = camera_log_likelihood(
        codes, photons, camera_calibration, tail_probability=tail_probability
    )
    probability = xp.exp(log_probability)
    xp.testing.assert_allclose(probability.sum(), 1, atol=tail_probability, rtol=0)
    mean = xp.average(codes, weights=probability)
    xp.testing.assert_allclose(mean, mean_adu, rtol=tail_probability)

    # At these two levels the extra variance is shot noise in ADU².
    _, _, _, read_variance = read_noise_moments(
        codes, codes, photons, camera_calibration
    )
    variance = xp.average((codes - mean) ** 2, weights=probability)
    xp.testing.assert_allclose(
        variance - read_variance,
        photons / camera_calibration.electrons_per_adu**2,
        rtol=tail_probability,
    )
