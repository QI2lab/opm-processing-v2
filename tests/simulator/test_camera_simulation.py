"""Camera pixel binning and capture at known photon rates."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from opm_processing.simulation.backend import xp
from opm_processing.simulation.camera import bin_sensor_pixels, capture

pytestmark = pytest.mark.unit


def test_sensor_photon_sums(camera_calibration):
    """A 4×4 bin collects 1,600 photons from 16 pixels with 100 photons each."""
    camera = replace(camera_calibration, shape_yx=(16, 16))
    sensor = bin_sensor_pixels(xp.full((64, 64), 100.0), camera)
    assert sensor.shape == (16, 16)
    xp.testing.assert_allclose(sensor.mean(), 1600, rtol=0.02)


@pytest.mark.parametrize(("photons", "mean_adu"), [(24, 200), (240, 1100)])
def test_capture(camera_calibration, exposure_ms, photons, mean_adu):
    """Check the raw ADC mean and variance of a uniformly exposed 200×200 sensor."""
    camera = replace(camera_calibration, shape_yx=(200, 200))
    rates = xp.full(camera.shape_yx, photons / exposure_ms)
    plane = SimpleNamespace(photons_per_ms=rates)
    raw = capture(plane, camera, exposure_ms=exposure_ms, rng=xp.random.default_rng(0))
    # Shot and read noise in ADU², plus rounding to the nearest ADU.
    variance = (photons + camera.read_noise_e**2) / camera.electrons_per_adu**2 + 1 / 12

    assert raw.shape == camera.shape_yx
    assert raw.dtype == xp.uint16
    xp.testing.assert_allclose(raw.mean(), mean_adu, rtol=0.01)
    xp.testing.assert_allclose(raw.var(), variance, rtol=0.05)
