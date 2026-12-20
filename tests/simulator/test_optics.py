"""Illumination and detection on the fine oblique grid."""

from dataclasses import replace

import pytest
from tests.fixtures.optics import CHANNELS_NM, SCAN_STEPS_UM

from opm_processing.simulation.backend import xp
from opm_processing.simulation.lab_scene import point_sources
from opm_processing.simulation.optics import (
    detection_psf,
    light_sheet,
    oblique_psf,
    render_scan,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("nm", CHANNELS_NM)
@pytest.mark.parametrize("scan_um", SCAN_STEPS_UM)
def test_moving_light_sheet(simulation_parameters, nm, scan_um):
    """Check the axis and local 1/e² radius at the waist and one Rayleigh length."""
    wavelength = nm / 1000
    waist = wavelength / (xp.pi * simulation_parameters["optics"]["illumination_na"])
    index = dict(simulation_parameters["microscope"]["psf_parameters"])["ns"]
    rayleigh = xp.pi * index * waist**2 / wavelength
    cosine = float(xp.sqrt(3)) / 2
    root_two = float(xp.sqrt(2))
    along = xp.asarray([0, 0, rayleigh, rayleigh])
    across = xp.asarray([0, waist, 0, waist * root_two])
    y = scan_um + along * cosine - across / 2
    z = along / 2 + across * cosine
    power = light_sheet(y, z, scan_um, nm, simulation_parameters)
    edge = float(xp.exp(-2))
    xp.testing.assert_allclose(power, [1, edge, 1 / root_two, edge / root_two])


@pytest.mark.parametrize("nm", CHANNELS_NM)
def test_oblique_psf_is_centered(simulation_parameters, nm):
    """The detection peak is at the physical origin on all three oblique axes."""
    axes, psf = oblique_psf(simulation_parameters, nm)
    peak = xp.unravel_index(xp.argmax(psf), psf.shape)
    for axis, index in zip(axes, peak, strict=True):
        assert len(axis) == 2 * index + 1
        assert axis[index] == 0
    xp.testing.assert_allclose(psf, psf[..., ::-1], atol=1e-5 * float(psf.max()))


@pytest.mark.parametrize("nm", CHANNELS_NM)
def test_psf_normalization_independent_of_width(simulation_parameters, nm):
    """A narrower field collects less light at the same peak intensity."""
    p = simulation_parameters["microscope"]
    pitch = p["fine_spacing_um"]

    def focal_plane(width):
        half = (width // 2) * pitch
        extent = (p["psf_half_extent_zyx_um"][0], half, half)
        microscope = dict(p, psf_half_extent_zyx_um=extent)
        config = dict(simulation_parameters, microscope=microscope)
        (_, rows, _), psf = oblique_psf(config, nm)
        # At tilted row zero the scan and X axes span the Cartesian focal plane.
        return psf[:, len(rows) // 2, :]

    small, large = focal_plane(15), focal_plane(101)
    xp.testing.assert_allclose(small.max(), large.max(), rtol=1e-6)
    assert small.sum() < large.sum()
    assert large.sum() * pitch**2 <= 1


@pytest.fixture(scope="module")
def centered_point(lab_scene_factory):
    """Place one unit-mass point at the origin of the existing laboratory grid."""
    scene = lab_scene_factory("points")
    origin = xp.zeros((1, 3))
    return replace(
        scene,
        centers_xyz_um=origin,
        density=point_sources(scene.axes_zyx_um, origin),
    )


def test_centered_point_image(centered_point, simulation_parameters, optical_settings):
    """Check point placement, lateral symmetry and absolute photon rate at focus."""
    step, profile, nm = optical_settings
    config = simulation_parameters
    scan = render_scan(
        centered_point, config, wavelength_nm=nm, profile=profile, scan_step_um=step
    )
    peaks = xp.stack([plane.photons_per_ms.max() for plane in scan])
    focus = scan[int(xp.argmax(peaks))]
    assert focus.scan_um == 0
    row = len(focus.row_um) // 2
    line = focus.photons_per_ms[row]
    mid = len(line) // 2
    # The even-width field straddles the origin with two central X samples.
    central = line[mid - 1 : mid + 1]
    assert central.max() == peaks.max()
    xp.testing.assert_allclose(line, line[::-1], atol=1e-5 * float(peaks.max()))

    (z, y, x), psf = detection_psf(config, nm)
    pitch = config["microscope"]["fine_spacing_um"]
    response = xp.interp(
        xp.asarray([-0.5, 0.5]) * pitch, x, psf[len(z) // 2, len(y) // 2]
    )
    optics = config["optics"]
    power = 1 - optics["dip_depth"] if profile == "edge-taper-dip" else 1
    expected = optics["source_rate_per_ms"] * power * response * pitch**2
    xp.testing.assert_allclose(central, expected, rtol=1e-3)
