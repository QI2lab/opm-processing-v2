"""Fine-grid illumination, oblique detection and complete optical scans."""

import numpy as np
import pytest

from tests.fixtures.optics import CHANNELS_NM
from tests.simulation.optics import (
    detection_psf,
    illumination_profile,
    light_sheet,
    oblique_psf,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("nm", CHANNELS_NM)
def test_oblique_psf(simulation_parameters, nm):
    """Check the focus and an off-axis section against the Cartesian PSF."""
    axes, psf = oblique_psf(simulation_parameters, nm)
    for axis in axes:
        np.testing.assert_allclose(np.diff(axis), 0.05)
    s, r, c = (len(a) // 2 for a in axes)
    assert np.unravel_index(psf.argmax(), psf.shape) == (s, r, c)
    assert 0 < psf[s, r, c + 1] < psf[s, r, c]
    (z, y, _), cartesian = detection_psf(simulation_parameters, nm)
    k, j = len(z) // 2, len(y) // 2
    assert cartesian[k].sum() * 0.05**2 == pytest.approx(1)
    np.testing.assert_array_equal(psf[s, r], cartesian[k, j])
    # Two rows at 30 degrees advance one Z sample and sqrt(3) Y samples.
    fraction = np.sqrt(3) - 1
    expected = (1 - fraction) * cartesian[k + 1, j] + fraction * cartesian[k + 1, j + 1]
    np.testing.assert_allclose(
        psf[s - 1, r + 2], expected, rtol=np.finfo(psf.dtype).eps
    )


@pytest.mark.parametrize("nm", CHANNELS_NM)
def test_moving_gaussian_sheet(simulation_parameters, nm):
    """Check the waist, transverse intensity radius and one Rayleigh length."""
    waist = nm / 1000 / (np.pi * 0.3)
    rayleigh = np.pi * 1.4 * waist**2 / (nm / 1000)
    scan = 1.2
    y = np.array([0, -waist / 2, rayleigh * np.sqrt(3) / 2]) + scan
    z = np.array([0, waist * np.sqrt(3) / 2, rayleigh / 2])
    power = light_sheet(y, z, scan, nm, simulation_parameters)
    np.testing.assert_allclose(power, [1, np.exp(-2), 1 / np.sqrt(2)])


def test_lateral_illumination(simulation_parameters):
    """Check both edges, the waist and the two half-depth points of the dip."""
    width = 1900 * 0.115
    x = np.array([-0.5, -0.1, 0, 0.1, 0.5]) * width
    uniform = illumination_profile(x, width, "uniform", simulation_parameters)
    taper = illumination_profile(x, width, "edge-taper", simulation_parameters)
    dip = illumination_profile(x, width, "edge-taper-dip", simulation_parameters)
    np.testing.assert_array_equal(uniform, 1)
    np.testing.assert_allclose(taper[::2], [0.25, 1, 0.25])
    np.testing.assert_allclose((dip / taper)[1:4], [0.75, 0.5, 0.75])


def test_optical_volume(optical_volume, optical_settings, scene_roi, lab_scene_factory):
    """Cover the full specimen and verify the fine-grid rates in every plane."""
    step, _, _ = optical_settings
    scans = np.asarray([plane.scan_um for plane in optical_volume])
    np.testing.assert_allclose(np.diff(scans), step)
    assert scans[len(scans) // 2 + 1] == step
    assert scans[0] == -scans[-1]
    name, _ = scene_roi
    scene = lab_scene_factory(name)
    assert (
        scans[-1]
        >= scene.axes_zyx_um[1][-1] + optical_volume[0].row_um[-1] * np.sqrt(3) / 2
    )
    for plane in optical_volume:
        rate = plane.photons_per_ms
        assert rate.shape == (589, 4370)
        assert np.isfinite(rate).all() and rate.min() >= 0
    assert any(plane.photons_per_ms.any() for plane in optical_volume)
    if name == "points":
        _check_point_spread(scene, optical_volume, scans, step)


def _check_point_spread(scene, planes, scans, step):
    """Locate the emitter nearest the central sheet and measure lateral spread."""
    _, y, z = scene.centers_xyz_um.T
    crossings = y - np.sqrt(3) * z
    nearest = np.argmin(abs(crossings))
    point = scene.centers_xyz_um[nearest]
    peaks = []
    for plane in planes:
        # Isolate the point within the lateral PSF support.
        columns = abs(plane.x_um - point[0]) <= 1.2
        patch = plane.photons_per_ms[:, columns]
        peaks.append(patch.max())
        if plane.scan_um == 0:
            i, j = np.unravel_index(patch.argmax(), patch.shape)
            r = plane.row_um[i]
            xyz = [plane.x_um[columns][j], r * np.sqrt(3) / 2, r / 2]
            np.testing.assert_allclose(xyz, point, atol=0.05 / 2, rtol=0)
            # A point occupies at most two adjacent columns before optical blur.
            assert 0 < patch[i, j + 3] < patch[i, j]
    assert scans[0] < crossings.min() and scans[-1] > crossings.max()
    assert scans[np.argmax(peaks)] == pytest.approx(crossings[nearest], abs=step / 2)
