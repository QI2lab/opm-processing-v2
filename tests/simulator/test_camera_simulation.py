"""Photon collection and raw ADU from the calibrated simulator camera."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from opm_processing.simulation.backend import xp
from opm_processing.simulation.camera import bin_sensor_pixels, capture, digitize
from opm_processing.simulation.camera_likelihood import camera_log_likelihood
from opm_processing.simulation.scan import sensor_axes

pytestmark = pytest.mark.unit


def test_sensor_photon_sums(camera_calibration):
    """Every 4 × 4 block of 100-photon cells contributes 1,600 photons."""
    camera = replace(camera_calibration, shape_yx=(16, 16))
    binned = bin_sensor_pixels(xp.full((64, 64), 100.0), camera)
    assert binned.shape == camera.shape_yx
    xp.testing.assert_allclose(binned, 4 * 4 * 100.0, rtol=0.02)


def test_fractional_pixel_overlap(camera_calibration, simulation_parameters):
    """Split a fine cell straddling the first row and column boundaries."""
    rows, columns = sensor_axes(simulation_parameters)
    height, width = camera_calibration.shape_yx
    row_edge, col_edge = len(rows) / height, len(columns) / width
    i, j = int(row_edge), int(col_edge)
    fine = xp.zeros((len(rows), len(columns)))
    fine[i, j] = 100
    image = bin_sensor_pixels(fine, camera_calibration)

    top, left = row_edge - i, col_edge - j
    expected = 100 * xp.outer(xp.asarray([top, 1 - top]), xp.asarray([left, 1 - left]))
    precision = xp.finfo(image.dtype).resolution
    xp.testing.assert_allclose(image[:2, :2], expected, rtol=precision)
    xp.testing.assert_allclose(image.sum(), fine[i, j], rtol=precision)


def _check_raw_moments(samples, camera, codes, photons):
    """Compare measured ADU moments with the full digitized camera likelihood."""
    codes = codes[:, None]
    probability = xp.exp(camera_log_likelihood(codes, photons, camera))
    mean = (probability * codes).sum(axis=0)
    variance = (probability * (codes - mean) ** 2).sum(axis=0)
    xp.testing.assert_allclose(samples.mean(axis=0), mean, rtol=0.01)
    xp.testing.assert_allclose(samples.var(axis=0), variance, rtol=0.05)


@pytest.mark.parametrize("photons", [24, 240])
def test_capture(camera_calibration, camera_codes, exposure_ms, photons):
    """Collect 40,000 independent pixels at the chosen dose and exposure."""
    camera = replace(camera_calibration, shape_yx=(200, 200))
    plane = SimpleNamespace(
        photons_per_ms=xp.full(camera.shape_yx, photons / exposure_ms)
    )
    raw = capture(plane, camera, exposure_ms=exposure_ms, rng=xp.random.default_rng(0))
    assert raw.shape == camera.shape_yx
    assert raw.dtype == xp.uint16
    _check_raw_moments(raw.reshape(-1, 1), camera, camera_codes, photons)


@pytest.mark.parametrize("photons", [24, 240])
def test_column_gain(camera_calibration, camera_codes, camera_gain_profile, photons):
    """Compare 40,000 draws per column at the two calibrated gain extremes."""
    gains = camera_gain_profile[[0, -1]]
    camera = replace(camera_calibration, shape_yx=(40_000, 2), detector_gain_x=gains)
    charge = xp.full(camera.shape_yx, photons, dtype=xp.float64)
    _check_raw_moments(digitize(charge, camera), camera, camera_codes, photons)
