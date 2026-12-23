"""Illumination and detection on oblique and Cartesian grids."""

from dataclasses import replace

import pytest
from tests.fixtures.optics import CHANNELS_NM, PROFILES, SCAN_STEPS_UM

from opm_processing.simulation.backend import ndimage, xp
from opm_processing.simulation.fields import relay_psf
from opm_processing.simulation.lab_scene import centered_axis, point_sources
from opm_processing.simulation.optics import (
    _source_blocks,
    cartesian_scan,
    detection_psf,
    illumination_profile,
    light_sheet,
    oblique_psf,
    point_photon_rates,
    render_scan,
    sheet_geometry,
    sum_projection,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("profile", PROFILES)
def test_lateral_illumination(simulation_parameters, illumination_fields, profile):
    """Check the field center, half-depth of the dip, quarter width and edge."""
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

    field = illumination_fields[profile]
    if profile == "uniform":
        xp.testing.assert_array_equal(field, 1)
    else:
        assert xp.all(field[:, [0, -1]] < field.max())
    if profile == "edge-taper-dip":
        assert xp.all(field[:, field.shape[1] // 2] < field.max())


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
    p = simulation_parameters["microscope"]
    wavelength = nm / 1000
    waist = wavelength / (xp.pi * simulation_parameters["optics"]["illumination_na"])
    index = dict(p["psf_parameters"])["ns"]
    rayleigh = xp.pi * index * waist**2 / wavelength
    theta = xp.deg2rad(p["angle_deg"])
    sine, cosine = xp.sin(theta), xp.cos(theta)
    root_two = float(xp.sqrt(2))
    along = xp.asarray([0, 0, rayleigh, rayleigh])
    across = xp.asarray([0, waist, 0, waist * root_two])
    y = scan_um + along * cosine - across * sine
    z = along * sine + across * cosine
    power = light_sheet(y, z, scan_um, nm, simulation_parameters)
    edge = float(xp.exp(-2))
    expected = [1, edge, 1 / root_two, edge / root_two]
    xp.testing.assert_allclose(power, expected)
    # Moving the sample by -scan_um through a fixed sheet gives the same excitation.
    fixed = light_sheet(y - scan_um, z, 0, nm, simulation_parameters)
    xp.testing.assert_allclose(fixed, expected)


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
    """Check oblique point placement, symmetry and the full 3D photon response."""
    step, profile, nm = optical_settings
    config = simulation_parameters
    pitch = config["microscope"]["fine_spacing_um"]
    # An emitter at the origin samples the relay at the recorded scan positions.
    response = relay_psf(config, nm, scan_stride=round(step / pitch))
    scan = render_scan(
        centered_point,
        config,
        wavelength_nm=nm,
        profile=profile,
        scan_step_um=step,
        response=response,
    )
    peaks = xp.stack([plane.photons_per_ms.max() for plane in scan])
    focus = scan[int(xp.argmax(peaks))]
    assert focus.scan_um == 0
    # An even-length axis has two samples equidistant from the origin.
    rows = abs(focus.row_um) == abs(focus.row_um).min()
    cols = abs(focus.x_um) == abs(focus.x_um).min()
    lines = focus.photons_per_ms[rows]
    central = lines[:, cols]
    assert central.max() == peaks.max()
    xp.testing.assert_allclose(lines, lines[:, ::-1], atol=1e-5 * float(peaks.max()))

    # The relay already returns the tilted O3 focal image per fine cell.
    _, psf = response
    focal = psf[len(psf) // 2]
    r, x = xp.meshgrid(focus.row_um[rows], focus.x_um[cols], indexing="ij")
    origin = xp.asarray(focal.shape) // 2
    peak = ndimage.map_coordinates(
        focal, origin[:, None, None] + xp.stack((r, x)) / pitch, order=1
    )
    optics = config["optics"]
    power = 1 - optics["dip_depth"] if profile == "edge-taper-dip" else 1
    expected = optics["source_rate_per_ms"] * power * peak
    xp.testing.assert_allclose(central, expected, rtol=1e-3)

    (point,) = point_photon_rates(
        centered_point, config, step, profile, nm, response=response
    )
    (planes, rows, columns), rates = point
    errors = []
    for i, plane in enumerate(scan):
        on_plane = planes[:, 0] == i
        reference = xp.zeros_like(plane.photons_per_ms, dtype=rates.dtype)
        reference[rows[on_plane], columns] = rates[on_plane]
        errors.append(xp.abs(plane.photons_per_ms - reference).max())

    assert xp.stack(errors).max() < 1e-3 * rates.max()


@pytest.mark.parametrize("nm", CHANNELS_NM)
def test_cartesian_point_image(
    centered_point, simulation_parameters, cartesian_z_um, nm
):
    """Compare the full Cartesian scan to the PSF weighted by the sheet at its waist."""
    config = simulation_parameters
    pitch = config["microscope"]["fine_spacing_um"]
    optics = config["optics"]
    waist = (nm / 1000) / (xp.pi * optics["illumination_na"])
    (hz, hy, hx), psf = detection_psf(config, nm)
    psf = psf.astype(xp.float64)
    scan = cartesian_scan(centered_point, config, wavelength_nm=nm, z_um=cartesian_z_um)

    peaks, errors = [], []
    for z, plane in zip(cartesian_z_um, scan, strict=True):
        coordinates = xp.broadcast_arrays(
            (z - hz[0]) / pitch,
            (plane.row_um[:, None] - hy[0]) / pitch,
            (plane.x_um - hx[0]) / pitch,
        )
        response = ndimage.map_coordinates(
            psf, xp.stack(coordinates), order=1, mode="grid-constant", prefilter=False
        )
        sheet = xp.exp(-2 * (z / waist) ** 2)
        expected = optics["source_rate_per_ms"] * pitch**2 * sheet * response
        peaks.append(expected.max())
        errors.append(xp.abs(plane.photons_per_ms - expected).max())

    assert xp.stack(errors).max() < 1e-3 * xp.stack(peaks).max()


@pytest.fixture(scope="package")
def emitter_reference(
    lab_scene_factory, simulation_parameters, optical_settings, relay_response
):
    """Store the oblique projections and each isolated PSF peak before rendering."""
    scene = lab_scene_factory("points")
    x, y, z = scene.centers_xyz_um.T
    theta = xp.deg2rad(simulation_parameters["microscope"]["angle_deg"])
    # Project onto the sheet normal before dividing so crossings at zero stay zero.
    scan = (y * xp.sin(theta) - z * xp.cos(theta)) / xp.sin(theta)
    positions = xp.column_stack((scan, z / xp.sin(theta), x))
    step, profile, nm = optical_settings
    peaks = [
        (indices, rate.argmax())
        for indices, rate in point_photon_rates(
            scene, simulation_parameters, step, profile, nm, response=relay_response
        )
    ]
    return positions, peaks


@pytest.mark.parametrize(
    "scene_roi", [("points", (0, 0))], indirect=True, ids=["points"]
)
class TestDistributedPoints:
    """Check the recorded grid and each sampled point in the same scan."""

    def test_sum_projection(self, optical_volume, simulation_parameters):
        """Shearing along Y must preserve each X column's total photon rate."""
        angle = simulation_parameters["microscope"]["angle_deg"]
        # Y = r cos(theta) + s. Allow the full scan displacement on both sides.
        rows = optical_volume[0].row_um
        pitch = rows[1] - rows[0]
        pad = int(xp.ceil(optical_volume[-1].scan_um / pitch))
        extended_rows = rows[0] + xp.arange(-pad, len(rows) + pad) * pitch
        padded = [
            replace(
                plane,
                row_um=extended_rows,
                photons_per_ms=xp.pad(plane.photons_per_ms, ((pad, pad), (0, 0))),
            )
            for plane in optical_volume
        ]
        projection = sum_projection(padded, angle)
        columns = xp.stack(
            [p.photons_per_ms.sum(axis=0, dtype=xp.float64) for p in optical_volume]
        )
        xp.testing.assert_allclose(
            projection.photons_per_ms.sum(axis=0),
            columns.sum(axis=0),
            rtol=xp.finfo(optical_volume[0].photons_per_ms.dtype).eps,
        )

    def test_oblique_geometry(
        self,
        emitter_reference,
        lab_scene,
        optical_volume,
        optical_settings,
        simulation_parameters,
    ):
        """The sheet crosses each point at s = y − z cot θ."""
        step, _, nm = optical_settings
        scans = xp.stack([plane.scan_um for plane in optical_volume])
        rows, x = optical_volume[0].row_um, optical_volume[0].x_um
        pitch = simulation_parameters["microscope"]["fine_spacing_um"]
        for axis, spacing in ((scans, step), (rows, pitch), (x, pitch)):
            xp.testing.assert_allclose(xp.diff(axis), spacing)
            xp.testing.assert_array_equal(axis, -axis[::-1])

        positions, _ = emitter_reference
        _, y, z = lab_scene.centers_xyz_um.T
        distance, _, _ = sheet_geometry(y, z, scans[:, None], nm, simulation_parameters)
        theta = xp.deg2rad(simulation_parameters["microscope"]["angle_deg"])
        xp.testing.assert_allclose(
            distance, (scans[:, None] - positions[:, 0]) * xp.sin(theta)
        )

    def test_sampled_emitter_positions(self, emitter_reference, optical_volume):
        """Locate each emitter in its own PSF window on the recorded grid."""
        positions, peaks = emitter_reference
        volume = xp.stack([plane.photons_per_ms for plane in optical_volume])
        for center, (indices, expected) in zip(positions, peaks, strict=True):
            observed = volume[indices]
            assert observed.argmax() == expected, f"Emitter at {center} µm"
