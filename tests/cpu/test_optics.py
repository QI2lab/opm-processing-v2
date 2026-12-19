"""Fine-grid illumination, oblique detection and complete optical scans."""

import pytest

from opm_processing.simulation.backend import xp
from opm_processing.simulation.optics import (
    detection_psf,
    illumination_profile,
    light_sheet,
    oblique_psf,
    point_photon_rates,
)
from tests.fixtures.optics import CHANNELS_NM

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("nm", CHANNELS_NM)
def test_oblique_psf(simulation_parameters, nm):
    """Check the focus and an off-axis section against the Cartesian PSF."""
    axes, psf = oblique_psf(simulation_parameters, nm)
    for axis in axes:
        xp.testing.assert_allclose(xp.diff(axis), 0.05)
    s, r, c = (len(a) // 2 for a in axes)
    assert xp.unravel_index(psf.argmax(), psf.shape) == (s, r, c)
    assert 0 < psf[s, r, c + 1] < psf[s, r, c]
    (z, y, _), cartesian = detection_psf(simulation_parameters, nm)
    k, j = len(z) // 2, len(y) // 2
    assert cartesian[k].sum().item() * 0.05**2 == pytest.approx(1)
    xp.testing.assert_array_equal(psf[s, r], cartesian[k, j])
    # Two rows at 30 degrees advance one Z sample and sqrt(3) Y samples.
    fraction = float(xp.sqrt(3)) - 1
    expected = (1 - fraction) * cartesian[k + 1, j] + fraction * cartesian[k + 1, j + 1]
    xp.testing.assert_allclose(
        psf[s - 1, r + 2], expected, rtol=xp.finfo(psf.dtype).eps
    )


@pytest.mark.parametrize("nm", CHANNELS_NM)
def test_moving_gaussian_sheet(simulation_parameters, nm):
    """Check the waist, transverse intensity radius and one Rayleigh length."""
    waist = nm / 1000 / (xp.pi * 0.3)
    rayleigh = xp.pi * 1.4 * waist**2 / (nm / 1000)
    scan = 1.2
    y = xp.array([0, -waist / 2, rayleigh * float(xp.sqrt(3)) / 2]) + scan
    z = xp.array([0, waist * float(xp.sqrt(3)) / 2, rayleigh / 2])
    power = light_sheet(y, z, scan, nm, simulation_parameters)
    xp.testing.assert_allclose(power, [1, float(xp.exp(-2)), 1 / float(xp.sqrt(2))])


def test_lateral_illumination(simulation_parameters):
    """Check both edges, the waist and the two half-depth points of the dip."""
    width = 1900 * 0.115
    x = xp.array([-0.5, -0.1, 0, 0.1, 0.5]) * width
    uniform = illumination_profile(x, width, "uniform", simulation_parameters)
    taper = illumination_profile(x, width, "edge-taper", simulation_parameters)
    dip = illumination_profile(x, width, "edge-taper-dip", simulation_parameters)
    xp.testing.assert_array_equal(uniform, 1)
    xp.testing.assert_allclose(taper[::2], [0.25, 1, 0.25])
    xp.testing.assert_allclose((dip / taper)[1:4], [0.75, 0.5, 0.75])


def test_optical_volume(
    optical_volume,
    optical_settings,
    scene_roi,
    lab_scene_factory,
    simulation_parameters,
):
    """Cover the full specimen and verify the fine-grid rates in every plane."""
    step, profile, nm = optical_settings
    scans = xp.stack([xp.asarray(plane.scan_um) for plane in optical_volume])
    xp.testing.assert_allclose(xp.diff(scans), step)
    assert scans[len(scans) // 2 + 1] == step
    assert scans[0] == -scans[-1]
    name, _ = scene_roi
    scene = lab_scene_factory(name)
    assert (
        scans[-1]
        >= scene.axes_zyx_um[1][-1] + optical_volume[0].row_um[-1] * xp.sqrt(3) / 2
    )
    for plane in optical_volume:
        rate = plane.photons_per_ms
        assert rate.shape == (589, 4370)
        assert xp.isfinite(rate).all() and rate.min() >= 0
    assert any(plane.photons_per_ms.any() for plane in optical_volume)
    if name == "points":
        rates = point_photon_rates(scene, simulation_parameters, step, profile, nm)
        _check_photon_distribution(optical_volume, list(rates))


def _check_photon_distribution(planes, emitters):
    """Compare the captured photon distribution and each emitter's share."""
    measured = xp.stack([plane.photons_per_ms for plane in planes])
    predicted = xp.zeros_like(measured, dtype=xp.float64)
    for indices, rate in emitters:
        predicted[indices] += rate

    # Both the full distribution and the emitter shares are dimensionless.
    precision = xp.finfo(measured.dtype).resolution
    total = predicted.sum(dtype=xp.float64)
    detected = measured.sum(dtype=xp.float64)
    xp.testing.assert_allclose(detected, total, rtol=precision, atol=0)
    measured /= detected
    predicted /= total
    variation = xp.abs(measured - predicted).sum(dtype=xp.float64) / 2
    assert variation <= precision

    for indices, rate in emitters:
        # P(emitter i | sample q) = rate_i(q) / sum_j rate_j(q).
        illuminated = rate > 0
        joint = rate[illuminated] / total
        origin = joint / predicted[indices][illuminated]
        share = (origin * measured[indices][illuminated]).sum()
        xp.testing.assert_allclose(share, joint.sum(), rtol=precision, atol=0)
