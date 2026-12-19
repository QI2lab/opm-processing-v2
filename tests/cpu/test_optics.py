"""Fine-grid illumination, oblique detection and photon statistics."""

import numpy as np
import pytest
from scipy.fft import set_workers

from tests.simulation.lab_scene import make_lab_scene
from tests.simulation.optics import (
    detection_psf,
    illumination_profile,
    light_sheet,
    oblique_psf,
    optical_scan,
)

pytestmark = pytest.mark.unit
CHANNELS_NM = (405, 488, 561, 637, 730)
SCAN_STEPS_UM = (0.4, 0.8, 1.2)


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


@pytest.mark.parametrize("nm", CHANNELS_NM)
@pytest.mark.parametrize("profile", ["uniform", "edge-taper", "edge-taper-dip"])
@pytest.mark.parametrize("step", SCAN_STEPS_UM)
def test_optical_exposure(optical_scene, simulation_parameters, nm, profile, step):
    """Render one full field one step off center and verify a single Poisson draw."""
    with set_workers(4):
        plane = next(
            optical_scan(
                optical_scene,
                simulation_parameters,
                excitation_nm=nm,
                emission_nm=nm,
                profile=profile,
                scan_step_um=step,
                scan_indices=(1,),
                dose=10_000,
                rng=np.random.default_rng(51),
            )
        )
    assert plane.scan_um == step
    assert plane.mean_photons.shape == (589, 4370)
    assert plane.photons.any()
    np.testing.assert_array_equal(
        plane.photons, np.random.default_rng(51).poisson(plane.mean_photons)
    )


@pytest.mark.parametrize("step", SCAN_STEPS_UM)
def test_scan_of_distributed_points(simulation_parameters, step):
    """Locate the emitter nearest the central sheet and measure lateral spread."""
    scene = make_lab_scene("points", simulation_parameters)
    _, y, z = scene.centers_xyz_um.T
    crossings = y - np.sqrt(3) * z
    nearest = np.argmin(abs(crossings))
    point = scene.centers_xyz_um[nearest]
    scans, peaks = [], []
    for plane in optical_scan(
        scene,
        simulation_parameters,
        excitation_nm=488,
        emission_nm=488,
        profile="edge-taper-dip",
        scan_step_um=step,
        dose=10_000,
        rng=np.random.default_rng(51),
    ):
        scans.append(plane.scan_um)
        # Isolate the point within the lateral PSF support.
        columns = abs(plane.x_um - point[0]) <= 1.2
        patch = plane.mean_photons[:, columns]
        peaks.append(patch.max())
        if plane.scan_um == 0:
            i, j = np.unravel_index(patch.argmax(), patch.shape)
            r = plane.row_um[i]
            xyz = [plane.x_um[columns][j], r * np.sqrt(3) / 2, r / 2]
            np.testing.assert_allclose(xyz, point, atol=0.05 / 2, rtol=0)
            # A point occupies at most two adjacent columns before optical blur.
            assert 0 < patch[i, j + 3] < patch[i, j]
    np.testing.assert_allclose(np.diff(scans), step)
    assert scans[0] < crossings.min() and scans[-1] > crossings.max()
    assert scans[np.argmax(peaks)] == pytest.approx(crossings[nearest], abs=step / 2)
