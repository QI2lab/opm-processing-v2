"""Camera pixel binning and capture at known photon rates."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from opm_processing.simulation.backend import xp
from opm_processing.simulation.camera import bin_sensor_pixels, capture, digitize

pytestmark = pytest.mark.unit


def test_column_gain_width(camera_calibration, camera_gain_profile):
    """Require one gain for every recorded detector column."""
    with pytest.raises(ValueError, match="one finite positive gain per camera column"):
        replace(camera_calibration, detector_gain_x=camera_gain_profile[:-1])


@pytest.mark.parametrize("value", [0, -1, xp.nan, xp.inf])
def test_invalid_column_gain(camera_calibration, camera_gain_profile, value):
    """Reject a single invalid entry in an otherwise valid column profile."""
    camera_gain_profile[0] = value
    with pytest.raises(ValueError, match="one finite positive gain per camera column"):
        replace(camera_calibration, detector_gain_x=camera_gain_profile)


@pytest.mark.parametrize(
    "field, value",
    [
        ("electrons_per_adu", 0),
        ("read_noise_e", -1),
        ("bit_depth", 0),
        ("bit_depth", 17),
    ],
)
def test_invalid_camera_calibration(camera_calibration, field, value):
    """Reject invalid readout settings before generating ADC codes."""
    camera = replace(camera_calibration, **{field: value})
    photons = xp.full(camera.shape_yx, 24)
    with pytest.raises(
        ValueError, match="nonnegative means/noise and positive camera gain"
    ):
        digitize(photons, camera)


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
