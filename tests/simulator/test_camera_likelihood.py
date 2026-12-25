"""Raw ADC probabilities for fixed charge and for Poisson photon arrivals."""

from dataclasses import replace

import pytest

from opm_processing.simulation.backend import special, xp
from opm_processing.simulation.camera_likelihood import (
    camera_log_likelihood,
    read_noise_moments,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.parametrize("photons", [24, 240]),
]


def test_read_noise_moments(camera_calibration, camera_codes, photons):
    """Fixed charge centers the Gaussian readout on one calibrated ADC code."""
    camera = camera_calibration
    probability, mse, mean, variance = read_noise_moments(
        camera_codes, camera_codes, photons, camera
    )
    center = camera.offset_adu + photons / camera.electrons_per_adu
    precision = xp.finfo(probability.dtype).resolution
    xp.testing.assert_allclose(probability.sum(), 1, rtol=precision)
    xp.testing.assert_allclose(mean, center, rtol=precision)
    xp.testing.assert_allclose(variance, mse, rtol=precision)

    # The central ADC bin spans half a code on either side of its mean.
    sigma_adu = camera.read_noise_e / camera.electrons_per_adu
    central_mass = special.erf(0.5 / (xp.sqrt(2) * sigma_adu))
    xp.testing.assert_allclose(
        probability[round(center)], central_mass, rtol=0, atol=precision
    )


@pytest.mark.parametrize("variable_gain", [False, True], ids=["uniform", "column-gain"])
def test_camera_log_likelihood(
    camera_calibration, camera_codes, camera_gain_profile, photons, variable_gain
):
    """Column gain scales the Poisson signal before the fixed readout noise."""
    camera = camera_calibration
    if variable_gain:
        camera = replace(
            camera,
            shape_yx=(camera_codes.size, 2),
            detector_gain_x=camera_gain_profile[[0, -1]],
        )
    gain = camera.detector_gain_x if variable_gain else 1.0
    codes = camera_codes[:, None]
    tail = 1e-13
    log_p = camera_log_likelihood(codes, photons, camera, tail_probability=tail)
    probability = xp.exp(log_p)
    xp.testing.assert_allclose(probability.sum(axis=0), 1, rtol=0, atol=tail)

    codes = xp.broadcast_to(codes, probability.shape)
    mean = xp.average(codes, weights=probability, axis=0)
    variance = xp.average((codes - mean) ** 2, weights=probability, axis=0)
    adu_per_photon = gain / camera.electrons_per_adu
    xp.testing.assert_allclose(
        mean, camera.offset_adu + photons * adu_per_photon, rtol=tail
    )
    _, _, _, readout = read_noise_moments(
        camera_codes, camera_codes, photons, camera_calibration
    )
    xp.testing.assert_allclose(
        variance - readout, photons * adu_per_photon**2, rtol=tail
    )
