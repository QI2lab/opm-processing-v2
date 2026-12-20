"""Illumination and detection on the fine oblique grid."""

import pytest
from tests.fixtures.optics import CHANNELS_NM, PROFILES, SCAN_STEPS_UM

from opm_processing.simulation.backend import xp
from opm_processing.simulation.lab_scene import centered_axis
from opm_processing.simulation.optics import (
    _source_blocks,
    illumination_profile,
    light_sheet,
    photon_origin_probabilities,
    point_photon_rates,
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
    """Sample the waist, one transverse radius and one Rayleigh length at 30°."""
    wavelength = nm / 1000
    waist = wavelength / (xp.pi * simulation_parameters["optics"]["illumination_na"])
    index = dict(simulation_parameters["microscope"]["psf_parameters"])["ns"]
    rayleigh = xp.pi * index * waist**2 / wavelength
    cosine = float(xp.sqrt(3)) / 2
    y = scan_um + xp.asarray([0, -waist / 2, rayleigh * cosine])
    z = xp.asarray([0, waist * cosine, rayleigh / 2])
    power = light_sheet(y, z, scan_um, nm, simulation_parameters)
    xp.testing.assert_allclose(power, [1, float(xp.exp(-2)), 1 / float(xp.sqrt(2))])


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
