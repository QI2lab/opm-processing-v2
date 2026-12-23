"""Camera probabilities in raw ADU at the configured gain and read noise."""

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
    """At an integer ADC center the symmetric readout has zero mean error."""
    camera = camera_calibration
    codes = camera_codes
    mean_adu = camera.offset_adu + photons / camera.electrons_per_adu
    probability, mse, mean, variance = read_noise_moments(codes, codes, photons, camera)
    precision = xp.finfo(probability.dtype).resolution
    xp.testing.assert_allclose(probability.sum(), 1, rtol=precision)
    xp.testing.assert_allclose(mean, mean_adu, rtol=precision)
    xp.testing.assert_allclose(variance, mse, rtol=precision)

    # Gaussian probability between the two edges of the central ADC code.
    half_bin = camera.electrons_per_adu / 2
    mass = special.erf(half_bin / (xp.sqrt(2) * camera.read_noise_e))
    xp.testing.assert_allclose(
        probability[round(mean_adu)], mass, atol=precision, rtol=0
    )


@pytest.mark.parametrize("variable_gain", [False, True], ids=["uniform", "column-gain"])
def test_camera_log_likelihood(
    camera_calibration,
    camera_codes,
    camera_gain_profile,
    photons,
    variable_gain,
):
    """Check total probability, mean and variance over all ADC codes per column."""
    camera = camera_calibration
    codes = camera_codes
    gain = 1.0
    if variable_gain:
        camera = replace(
            camera,
            shape_yx=(camera_codes.size, 2),
            detector_gain_x=camera_gain_profile[[0, -1]],
        )
        gain = camera.detector_gain_x
        codes = xp.broadcast_to(camera_codes[:, None], camera.shape_yx)
    mean_adu = camera.offset_adu + photons * gain / camera.electrons_per_adu
    tail_probability = 1e-13
    log_probability = camera_log_likelihood(
        codes, photons, camera, tail_probability=tail_probability
    )
    probability = xp.exp(log_probability)
    xp.testing.assert_allclose(
        probability.sum(axis=0), 1, atol=tail_probability, rtol=0
    )
    mean = xp.average(codes, weights=probability, axis=0)
    xp.testing.assert_allclose(mean, mean_adu, rtol=tail_probability)

    # The column gain scales shot noise. Read noise is added afterwards.
    _, _, _, read_variance = read_noise_moments(
        camera_codes, camera_codes, photons, camera_calibration
    )
    variance = xp.average((codes - mean) ** 2, weights=probability, axis=0)
    xp.testing.assert_allclose(
        variance - read_variance,
        photons * gain**2 / camera.electrons_per_adu**2,
        rtol=tail_probability,
    )
