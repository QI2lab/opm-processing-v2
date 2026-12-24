"""Illumination and detection on oblique and Cartesian grids."""

from dataclasses import replace

import pytest
from tests.fixtures.optics import (
    CHANNELS_NM,
    PROFILES,
    SCAN_STEPS_UM,
    point_roi,
    projection_settings,
)

from opm_processing.simulation import fields
from opm_processing.simulation.backend import xp
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX
from opm_processing.simulation.fields import (
    _o3_focal_grid,
    _o3_plane,
    _o3_shape,
    o3_psf,
)
from opm_processing.simulation.lab_scene import centered_axis, point_sources
from opm_processing.simulation.optics import (
    _illuminated_roi,
    _response_axes,
    _sample_cartesian,
    cartesian_scan,
    detection_psf,
    illumination_profile,
    light_sheet,
    point_photon_rates,
    render_scan,
    scan_axes,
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
    radius_zx = tuple(
        centered_axis(h, p["fine_spacing_um"])[-1]
        for h in p["psf_half_extent_zyx_um"][::2]
    )
    z, y, x = scene.axes_zyx_um
    illuminated = xp.zeros_like(scene.density)
    (bz, by, bx), volume = _illuminated_roi(
        scene, (0, 0, 0), radius_zx, simulation_parameters, profile
    )
    indices = xp.ix_(z.searchsorted(bz), y.searchsorted(by), x.searchsorted(bx))
    illuminated[indices] = volume

    field = illumination_profile(
        x, scene.roi_size_zyx_um[2], profile, simulation_parameters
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


@pytest.fixture(scope="module", params=CHANNELS_NM)
def point_psf(request, simulation_parameters):
    """Use the full oblique point support at both channel wavelengths."""
    p = simulation_parameters["microscope"]
    scans, rows, _ = _response_axes(p)
    grid = ObliqueSRX(scans, rows, rows)
    origin = CartesianZYX(*(xp.zeros(1) for _ in range(3)))
    shape = _o3_shape(origin, grid, p)
    volume, total = o3_psf(simulation_parameters, request.param, shape)
    focus = _o3_focal_grid(volume.shape, p)
    return grid, volume, total, _o3_plane(volume, focus, p) / total


def test_oblique_psf_is_centered(simulation_parameters, point_psf):
    """The relay peaks at the origin and its full in-focus O3 image sums to one."""
    p = simulation_parameters["microscope"]
    axes, volume, total, focus = point_psf
    scans, rows, _ = axes
    psf = (
        xp.stack(
            [_o3_plane(volume, ObliqueSRX(s, rows[:, None], rows), p) for s in scans]
        )
        / total
    )
    peak = xp.unravel_index(xp.argmax(psf), psf.shape)
    for axis, index in zip(axes, peak, strict=True):
        assert len(axis) == 2 * index + 1
        assert axis[index] == 0
    assert xp.allclose(psf, psf[..., ::-1], rtol=1e-7, atol=1e-5 * psf.max())
    xp.testing.assert_allclose(focus.sum(), 1, rtol=1e-6)


def test_psf_normalization_independent_of_width(simulation_parameters, point_psf):
    """Cropping the O3 image at focus collects less light at the same peak."""
    p = simulation_parameters["microscope"]
    _, volume, total, large = point_psf
    focus = _o3_focal_grid(volume.shape, p)
    small = _o3_plane(volume, focus._replace(x=_response_axes(p).x), p) / total
    xp.testing.assert_allclose(small.max(), large.max(), rtol=1e-6)
    assert small.sum() < large.sum()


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


def _point_scan(scene, config, optical_settings):
    """Keep the real scan PSF for direct sampling without a second propagation."""
    step, profile, nm = optical_settings
    response = None

    def capture(parameters, emission_nm, shape_1, dm_zernike_um):
        nonlocal response
        grid = scan_axes(scene, config, step)
        assert shape_1 == _o3_shape(scene.axes_zyx_um, grid, config["microscope"])
        assert emission_nm == nm
        assert dm_zernike_um is None
        response = o3_psf(parameters, emission_nm, shape_1, dm_zernike_um)
        return response

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fields, "o3_psf", capture)
        scan = render_scan(
            scene, config, wavelength_nm=nm, profile=profile, scan_step_um=step
        )
    return scan, response


def test_centered_point_image(centered_point, simulation_parameters, optical_settings):
    """Check oblique point placement, symmetry and the full 3D photon response."""
    _, profile, nm = optical_settings
    config = simulation_parameters
    p = config["microscope"]
    scan, (psf, total) = _point_scan(centered_point, config, optical_settings)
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

    # Sample the point response directly, independently of the specimen FFT.
    grid = ObliqueSRX(0.0, focus.row_um[rows, None], focus.x_um[cols])
    peak = _o3_plane(psf, grid, p) / total
    optics = config["optics"]
    power = 1 - optics["dip_depth"] if profile == "edge-taper-dip" else 1
    expected = optics["source_rate_per_ms"] * power * peak
    xp.testing.assert_allclose(central, expected, rtol=1e-3)

    errors = []
    for plane in scan:
        grid = ObliqueSRX(plane.scan_um, plane.row_um[:, None], plane.x_um)
        sheet = light_sheet(0.0, 0.0, plane.scan_um, nm, config)
        reference = _o3_plane(psf, grid, p) * (
            sheet * power * optics["source_rate_per_ms"] / total
        )
        errors.append(xp.abs(plane.photons_per_ms - reference).max())

    assert xp.stack(errors).max() < 1e-3 * expected.max()


@pytest.mark.parametrize("nm", CHANNELS_NM)
def test_cartesian_point_image(
    centered_point, simulation_parameters, cartesian_z_um, nm
):
    """Compare the full Cartesian scan to the PSF weighted by the sheet at its waist."""
    config = simulation_parameters
    pitch = config["microscope"]["fine_spacing_um"]
    optics = config["optics"]
    waist = (nm / 1000) / (xp.pi * optics["illumination_na"])
    axes, psf = detection_psf(config, nm)
    psf = psf.astype(xp.float64)
    scan = cartesian_scan(centered_point, config, wavelength_nm=nm, z_um=cartesian_z_um)

    peaks, errors = [], []
    for z, plane in zip(cartesian_z_um, scan, strict=True):
        points = CartesianZYX(z, plane.y_um[:, None], plane.x_um)
        response = _sample_cartesian(psf, axes, points, pitch)
        sheet = xp.exp(-2 * (z / waist) ** 2)
        expected = optics["source_rate_per_ms"] * pitch**2 * sheet * response
        peaks.append(expected.max())
        errors.append(xp.abs(plane.photons_per_ms - expected).max())

    assert xp.stack(errors).max() < 1e-3 * xp.stack(peaks).max()


@pytest.fixture(scope="module")
def emitter_positions(lab_scene, simulation_parameters):
    """Project the known emitter coordinates independently of the rendered image."""
    x, y, z = lab_scene.centers_xyz_um.T
    theta = xp.deg2rad(simulation_parameters["microscope"]["angle_deg"])
    return xp.column_stack(CartesianZYX(z, y, x).to_oblique(theta))


@pytest.fixture(scope="module")
def distributed_scan(lab_scene, simulation_parameters, optical_settings):
    """Share the distributed point scan and its response across the point checks."""
    return _point_scan(lab_scene, simulation_parameters, optical_settings)


@pytest.fixture
def emitter_peaks(lab_scene, simulation_parameters, optical_settings, distributed_scan):
    """Locate isolated peaks before stacking the scan on the GPU."""
    _, response = distributed_scan
    rates = point_photon_rates(
        lab_scene, simulation_parameters, *optical_settings, response=response
    )
    return [(indices, rate.argmax()) for indices, rate in rates]


@point_roi
class TestDistributedPoints:
    """Check the recorded grid and each sampled point in the same scan."""

    @projection_settings
    def test_sum_projection(self, distributed_scan, simulation_parameters):
        """Shearing along Y must preserve each X column's total photon rate."""
        optical_volume, _ = distributed_scan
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
            rtol=1e-8,
        )

    def test_oblique_geometry(
        self,
        emitter_positions,
        lab_scene,
        distributed_scan,
        optical_settings,
        simulation_parameters,
    ):
        """The sheet crosses each point at s = y − z cot θ."""
        optical_volume, _ = distributed_scan
        step, _, nm = optical_settings
        scans = xp.asarray([plane.scan_um for plane in optical_volume])
        rows, x = optical_volume[0].row_um, optical_volume[0].x_um
        pitch = simulation_parameters["microscope"]["fine_spacing_um"]
        for axis, spacing in ((scans, step), (rows, pitch), (x, pitch)):
            xp.testing.assert_allclose(xp.diff(axis), spacing)
            xp.testing.assert_array_equal(axis, -axis[::-1])

        _, y, z = lab_scene.centers_xyz_um.T
        distance, _, _ = sheet_geometry(y, z, scans[:, None], nm, simulation_parameters)
        theta = xp.deg2rad(simulation_parameters["microscope"]["angle_deg"])
        xp.testing.assert_allclose(
            distance, (scans[:, None] - emitter_positions[:, 0]) * xp.sin(theta)
        )

    def test_sampled_emitter_positions(
        self, emitter_positions, emitter_peaks, distributed_scan
    ):
        """Locate each emitter in its own PSF window on the recorded grid."""
        optical_volume, _ = distributed_scan
        volume = xp.stack([plane.photons_per_ms for plane in optical_volume])
        for center, (indices, expected) in zip(
            emitter_positions, emitter_peaks, strict=True
        ):
            observed = volume[indices]
            assert observed.argmax() == expected, f"Emitter at {center} µm"
