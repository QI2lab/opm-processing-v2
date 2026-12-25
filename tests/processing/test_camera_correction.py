"""Camera correction of simulated exposures in detected photon units."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from opm_processing.imageprocessing.camera import (
    camera_correct,
    estimate_detector_gain_x,
)
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.camera import capture_scan, digitize

pytestmark = pytest.mark.unit


@pytest.fixture
def corrected_exposure(camera_calibration, exposure_ms, photons):
    """Convert a simulated camera plane or stack with its recorded calibration."""
    camera = replace(camera_calibration, shape_yx=(200, 200))
    planes = (
        SimpleNamespace(photons_per_ms=xp.full(camera.shape_yx, count / exposure_ms))
        for count in photons
    )
    raw = capture_scan(planes, camera, exposure_ms=exposure_ms, seed=0)
    if len(photons) == 1:
        raw = raw[0]
    corrected = xp.asarray(
        camera_correct(to_host(raw), camera.offset_adu, camera.electrons_per_adu)
    )
    return raw, corrected


@pytest.mark.parametrize(
    "photons", [(24,), (240,), (24, 240)], ids=["24", "240", "stack"]
)
def test_camera_correction(corrected_exposure, camera_calibration, photons):
    """Check 40,000 clipped pixels per plane at the prescribed photon levels."""
    raw, corrected = corrected_exposure
    camera = camera_calibration
    # Shot noise, read noise and ADC rounding in detected photon units.
    mean = xp.asarray(photons)
    variance = mean + camera.read_noise_e**2 + camera.electrons_per_adu**2 / 12
    assert corrected.shape == raw.shape
    assert corrected.shape[-2:] == (200, 200)
    assert corrected.dtype == xp.float32
    assert xp.all(corrected >= 0)
    samples = corrected.reshape(len(photons), -1)
    xp.testing.assert_allclose(samples.mean(axis=1), mean, rtol=0.01)
    xp.testing.assert_allclose(samples.var(axis=1), variance, rtol=0.05)


@pytest.mark.parametrize("photons", [(1,), (1, 1)], ids=["plane", "stack"])
def test_camera_clipping(corrected_exposure, camera_calibration):
    """A dim exposure must clip every reading at or below the electronic offset."""
    raw, corrected = corrected_exposure
    offset = camera_calibration.offset_adu
    assert xp.any((raw < offset) & (corrected == 0))
    xp.testing.assert_array_equal(corrected == 0, raw <= offset)


def test_estimate_detector_gain_x(camera_calibration, camera_gain_profile):
    """Recover column gain from 200 uniform exposures of varying brightness."""
    camera = replace(
        camera_calibration,
        shape_yx=(200, camera_gain_profile.size),
        detector_gain_x=camera_gain_profile,
    )
    levels = xp.linspace(24, 240, 200)
    photons = xp.broadcast_to(levels[:, None, None], (levels.size, *camera.shape_yx))
    raw = digitize(photons, camera)
    estimated = xp.asarray(estimate_detector_gain_x(to_host(raw), camera.offset_adu))
    xp.testing.assert_allclose(estimated.mean(), 1.0)
    xp.testing.assert_allclose(estimated, camera_gain_profile, rtol=0.01)
