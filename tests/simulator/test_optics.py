"""Illumination and detection on the fine oblique grid."""

from dataclasses import replace

import pytest
from tests.fixtures.optics import CHANNELS_NM, PROFILES, SCAN_STEPS_UM

from opm_processing.simulation.backend import xp
from opm_processing.simulation.lab_scene import centered_axis, point_sources
from opm_processing.simulation.optics import (
    _source_blocks,
    detection_psf,
    illumination_profile,
    light_sheet,
    oblique_psf,
    photon_origin_probabilities,
    point_photon_rates,
    render_scan,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("profile", PROFILES)
def test_illumination_profile(simulation_parameters, profile):
    """Check symmetry, cosine taper and the central dip at half depth."""
    config = simulation_parameters
    width = config["camera_shape_yx"][1] * config["microscope"]["pixel_size_um"]
    optics = config["optics"]
    x = width * xp.asarray([0, optics["dip_fwhm_fraction"] / 2, 0.25, 0.5])
    power = illumination_profile(x, width, profile, config)
    xp.testing.assert_array_equal(
        power, illumination_profile(-x, width, profile, config)
    )

    if profile == "uniform":
        xp.testing.assert_array_equal(power, 1)
    elif profile == "edge-taper":
        edge = optics["edge_fraction"]
        xp.testing.assert_allclose(power[[0, 2, 3]], [1, (1 + edge) / 2, edge])
    else:
        taper = illumination_profile(x, width, "edge-taper", config)
        depth = optics["dip_depth"]
        xp.testing.assert_allclose(power[:2] / taper[:2], [1 - depth, 1 - depth / 2])


@pytest.mark.parametrize("profile", PROFILES)
def test_illumination_application(lab_scene_factory, simulation_parameters, profile):
    """Check the illuminated point density before sheet excitation and blur."""
    scene = lab_scene_factory("points")
    p = simulation_parameters["microscope"]
    support = tuple(
        centered_axis(h, p["fine_spacing_um"]) for h in p["psf_half_extent_zyx_um"]
    )
    z, y, x = scene.axes_zyx_um
    illuminated = xp.zeros_like(scene.density)
    for (bz, by, bx), block in _source_blocks(
        scene, (0, 0), support, simulation_parameters, profile
    ):
        indices = xp.ix_(z.searchsorted(bz), y.searchsorted(by), x.searchsorted(bx))
        illuminated[indices] = block

    field = illumination_profile(
        x, scene.roi_size_zx_um[1], profile, simulation_parameters
    )
    xp.testing.assert_array_equal(illuminated, scene.density * field)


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


@pytest.mark.parametrize(
    "scene_roi", [("points", (0, 0))], indirect=True, ids=["points"]
)
def test_detection_psf_application(
    lab_scene, optical_volume, optical_settings, simulation_parameters
):
    """Compare convolution with the sum of the illuminated, shifted point PSFs."""
    step, profile, nm = optical_settings
    measured = xp.stack([plane.photons_per_ms for plane in optical_volume])
    predicted = xp.zeros_like(measured, dtype=xp.float64)
    emitters = list(
        point_photon_rates(lab_scene, simulation_parameters, step, profile, nm)
    )
    for indices, rate in emitters:
        predicted[indices] += rate

    precision = xp.finfo(measured.dtype).resolution
    detected = measured.sum(dtype=xp.float64)
    total = predicted.sum()
    xp.testing.assert_allclose(detected, total, rtol=precision, atol=0)

    measured /= detected
    for indices, rate in emitters:
        origin = photon_origin_probabilities(rate, predicted[indices])
        share = (origin * measured[indices]).sum()
        xp.testing.assert_allclose(share, rate.sum() / total, rtol=precision, atol=0)

    # Total variation over all sampled planes, including overlapping PSFs.
    predicted /= total
    assert xp.abs(measured - predicted).sum() / 2 <= precision
