"""Camera pixel binning and capture at known photon rates."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from opm_processing.simulation.backend import xp
from opm_processing.simulation.camera import bin_sensor_pixels, capture, digitize

pytestmark = pytest.mark.unit


def test_sensor_photon_sums(camera_calibration):
    """A 4×4 bin collects the sum of photons from its input pixels."""
    camera = replace(camera_calibration, shape_yx=(16, 16))
    fine = xp.full((64, 64), 100.0)
    sensor = bin_sensor_pixels(fine, camera)
    assert sensor.shape == camera.shape_yx
    xp.testing.assert_allclose(sensor.mean(), fine.sum() / sensor.size, rtol=0.02)


@pytest.mark.parametrize("photons", [24, 240])
def test_capture(camera_calibration, exposure_ms, photons):
    """Check the raw ADC mean and variance of a uniformly exposed 200×200 sensor."""
    camera = replace(camera_calibration, shape_yx=(200, 200))
    rates = xp.full(camera.shape_yx, photons / exposure_ms)
    plane = SimpleNamespace(photons_per_ms=rates)
    raw = capture(plane, camera, exposure_ms=exposure_ms, rng=xp.random.default_rng(0))
    mean_adu = camera.offset_adu + photons / camera.electrons_per_adu
    # Shot and read noise in ADU², plus rounding to the nearest ADU.
    variance = (photons + camera.read_noise_e**2) / camera.electrons_per_adu**2 + 1 / 12

    assert raw.shape == camera.shape_yx
    assert raw.dtype == xp.uint16
    xp.testing.assert_allclose(raw.mean(), mean_adu, rtol=0.01)
    xp.testing.assert_allclose(raw.var(), variance, rtol=0.05)


@pytest.mark.parametrize("photons", [24, 240])
def test_column_gain(camera_calibration, camera_gain_profile, photons):
    """Check 40,000 raw samples each at the lowest and highest column gains."""
    gain = camera_gain_profile[[0, -1]]
    camera = replace(
        camera_calibration, shape_yx=(40_000, gain.size), detector_gain_x=gain
    )
    raw = digitize(xp.full(camera.shape_yx, photons), camera)

    # Only the photon variance scales with the square of the column gain.
    mean = camera.offset_adu + photons * gain / camera.electrons_per_adu
    variance = (
        photons * gain**2 + camera.read_noise_e**2
    ) / camera.electrons_per_adu**2 + 1 / 12
    xp.testing.assert_allclose(raw.mean(axis=0), mean, rtol=0.01)
    xp.testing.assert_allclose(raw.var(axis=0), variance, rtol=0.05)
