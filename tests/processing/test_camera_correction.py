"""Camera correction of simulated exposures in detected photon units."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from opm_processing.imageprocessing.camera import camera_correct
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.camera import capture

pytestmark = pytest.mark.unit


@pytest.fixture
def corrected_exposure(camera_calibration, exposure_ms, photons):
    """Simulate one uniform exposure and correct it with the recorded calibration."""
    camera = replace(camera_calibration, shape_yx=(200, 200))
    rates = xp.full(camera.shape_yx, photons / exposure_ms)
    plane = SimpleNamespace(photons_per_ms=rates)
    raw = capture(plane, camera, exposure_ms=exposure_ms, rng=xp.random.default_rng(0))
    corrected = xp.asarray(
        camera_correct(to_host(raw), camera.offset_adu, camera.electrons_per_adu)
    )
    return raw, corrected


@pytest.mark.parametrize("photons", [24, 240])
def test_camera_correction(corrected_exposure, camera_calibration, photons):
    """Check the mean and variance of the full clipped image, including zeros."""
    raw, corrected = corrected_exposure
    camera = camera_calibration
    # Shot noise, read noise and ADC rounding in detected photon units.
    variance = photons + camera.read_noise_e**2 + camera.electrons_per_adu**2 / 12
    assert corrected.shape == raw.shape == (200, 200)
    assert corrected.dtype == xp.float32
    assert xp.all(corrected >= 0)
    xp.testing.assert_allclose(corrected.mean(), photons, rtol=0.01)
    xp.testing.assert_allclose(corrected.var(), variance, rtol=0.05)


@pytest.mark.parametrize("photons", [1])
def test_camera_clipping(corrected_exposure, camera_calibration):
    """A dim exposure must clip every reading at or below the electronic offset."""
    raw, corrected = corrected_exposure
    offset = camera_calibration.offset_adu
    assert xp.any(raw < offset)
    xp.testing.assert_array_equal(corrected == 0, raw <= offset)
