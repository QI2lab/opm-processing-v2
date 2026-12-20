"""Camera pixel binning and calibrated raw digitization."""

from dataclasses import replace

import pytest

from opm_processing.simulation.backend import xp
from opm_processing.simulation.camera import bin_sensor_pixels, digitize, pixel_weights

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("fine_size", "pixels", "fraction"),
    [(589, 256, 77 / 256), (4370, 1900, 3 / 10)],
    ids=["row", "x"],
)
def test_pixel_weights(fine_size, pixels, fraction):
    """The first sensor boundary splits cell 2. Every fine cell contributes once."""
    weights = pixel_weights(fine_size, pixels)
    xp.testing.assert_array_equal(xp.asarray(weights.sum(axis=0)), 1)
    xp.testing.assert_allclose(
        weights[:2, 2:3].toarray().ravel(),
        [fraction, 1 - fraction],
        rtol=0,
        atol=xp.finfo(xp.float64).eps,
    )


def test_sensor_photon_sums(camera_calibration):
    """A 4×4 bin collects 1,600 photons from 16 pixels with 100 photons each."""
    camera = replace(camera_calibration, shape_yx=(16, 16))
    sensor = bin_sensor_pixels(xp.full((64, 64), 100.0), camera)
    assert sensor.shape == (16, 16)
    xp.testing.assert_allclose(sensor.mean(), 1600, rtol=0.02)


@pytest.mark.parametrize(("photons", "mean_adu"), [(24, 200), (240, 1100)])
def test_digitize(camera_calibration, photons, mean_adu):
    """Check the raw ADC mean and variance of 40,000 independent measurements."""
    camera = camera_calibration
    raw = digitize(xp.full(40_000, photons, dtype=xp.float64), camera, seed=0)
    # Shot and read noise in ADU², plus rounding to the nearest ADU.
    variance = (photons + camera.read_noise_e**2) / camera.electrons_per_adu**2 + 1 / 12

    assert raw.dtype == xp.uint16
    xp.testing.assert_allclose(raw.mean(), mean_adu, rtol=0.01)
    xp.testing.assert_allclose(raw.var(), variance, rtol=0.05)
