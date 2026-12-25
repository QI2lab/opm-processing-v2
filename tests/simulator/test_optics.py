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

from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX
from opm_processing.simulation.fields import _o3_plane, o3_psf
from opm_processing.simulation.lab_scene import centered_axis, point_sources
from opm_processing.simulation.optics import (
    _response_axes,
    cartesian_scan,
    detection_psf,
    illuminated_point,
    point_photon_rates,
    render_scan,
    sum_projection,
)
from opm_processing.simulation.scan import (
    apply_lateral_profile,
    illumination_profile,
    light_sheet,
    sample_cartesian,
    scan_axes,
    sheet_geometry,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("profile", PROFILES)
def test_lateral_illumination(simulation_parameters, illumination_fields, profile):
    """Check symmetry and the configured taper and dip at their physical landmarks."""
    config = simulation_parameters
    width = config["camera_shape_yx"][1] * config["microscope"]["pixel_size_um"]
    optics = config["optics"]
    half_dip = optics["dip_fwhm_fraction"] / 2
    x = width * xp.asarray([0, half_dip, 0.25, 0.5])
    left, right = illumination_profile(xp.stack((-x, x)), width, profile, config)
    xp.testing.assert_array_equal(left, right)

    field = illumination_fields[profile]
    if profile == "uniform":
        xp.testing.assert_array_equal(right, 1)
        xp.testing.assert_array_equal(field, 1)
        return

    assert xp.all(field[:, [0, -1]] < field.max())
    if profile == "edge-taper":
        edge = optics["edge_fraction"]
        xp.testing.assert_allclose(right[[0, 2, 3]], [1, (1 + edge) / 2, edge])
    else:
        taper = illumination_profile(x[:2], width, "edge-taper", config)
        depth = optics["dip_depth"]
        xp.testing.assert_allclose(right[:2] / taper, [1 - depth, 1 - depth / 2])
        assert xp.all(field[:, field.shape[1] // 2] < field.max())


@pytest.mark.parametrize("profile", PROFILES)
def test_illumination_application(lab_scene_factory, simulation_parameters, profile):
    """Each Cartesian voxel receives the profile at its own X coordinate."""
    scene = lab_scene_factory("points")
    radius = simulation_parameters["microscope"]["opm_response_half_extent_um"]
    axes, illuminated = apply_lateral_profile(
        scene, (0, 0, 0), (radius, radius), simulation_parameters, profile
    )
    for actual, expected in zip(axes, scene.axes_zyx_um, strict=True):
        xp.testing.assert_array_equal(actual, expected)
    lateral = illumination_profile(
        axes.x, scene.roi_size_zyx_um[2], profile, simulation_parameters
    )
    xp.testing.assert_array_equal(illuminated, xp.asarray(scene.density) * lateral)


@pytest.mark.parametrize("nm", CHANNELS_NM)
@pytest.mark.parametrize("scan_um", SCAN_STEPS_UM)
def test_moving_light_sheet(simulation_parameters, nm, scan_um):
    """Evaluate the beam axis and one local radius at the waist and Rayleigh length."""
    p = simulation_parameters["microscope"]
    wavelength = nm / 1000
    waist = wavelength / (xp.pi * simulation_parameters["optics"]["illumination_na"])
    rayleigh = xp.pi * p["refractive_index"] * waist**2 / wavelength

    # Rows select propagation distance. Columns select the axis and 1/e² radius.
    expansion = xp.sqrt(xp.asarray([1.0, 2.0]))[:, None]
    along = xp.asarray([0.0, rayleigh])[:, None]
    normal = expansion * xp.asarray([0.0, waist])
    angle = xp.deg2rad(p["angle_deg"])
    y = along * xp.cos(angle) - normal * xp.sin(angle)
    z = along * xp.sin(angle) + normal * xp.cos(angle)
    expected = xp.exp(xp.asarray([0.0, -2.0])) / expansion
    moving = light_sheet(y + scan_um, z, scan_um, nm, simulation_parameters)
    fixed = light_sheet(y, z, 0.0, nm, simulation_parameters)
    xp.testing.assert_allclose(moving, expected)
    xp.testing.assert_allclose(fixed, expected)


@pytest.fixture(scope="module")
def centered_point(lab_scene_factory):
    """Deposit one unit of fluorescence at the origin of the point scene."""
    scene = lab_scene_factory("points")
    origin = xp.zeros((1, 3))
    density = point_sources(scene.axes_zyx_um, origin)
    return replace(scene, centers_xyz_um=origin, density=to_host(density))


@pytest.mark.parametrize("nm", CHANNELS_NM)
def test_oblique_psf_is_centered(simulation_parameters, nm):
    """Check the flat-mirror response on the complete tilted grid."""
    p = simulation_parameters["microscope"]
    response = o3_psf(simulation_parameters, nm)
    axis = centered_axis(p["opm_response_half_extent_um"], p["fine_spacing_um"])
    assert response.intensity_zyx.shape == (len(axis),) * 3
    grid = _response_axes(p, response.axis_um)
    psf = (
        xp.stack(
            [
                _o3_plane(
                    response.intensity_zyx, ObliqueSRX(s, grid.r[:, None], grid.x), p
                )
                for s in grid.s
            ]
        )
        / response.focal_sum
    )

    peak = xp.unravel_index(psf.argmax(), psf.shape)
    for coordinates, i in zip(grid, peak, strict=True):
        assert len(coordinates) == 2 * i + 1
        assert coordinates[i] == 0
    assert xp.allclose(psf, psf[..., ::-1], rtol=1e-7, atol=1e-5 * psf.max())
    focus = psf[len(grid.s) // 2]
    xp.testing.assert_allclose(focus.sum(dtype=xp.float64), 1, rtol=1e-6)


@pytest.mark.parametrize("nm", CHANNELS_NM)
def test_psf_normalization_independent_of_width(
    centered_point, simulation_parameters, nm
):
    """A narrower detector collects less fluorescence at the same peak rate."""
    p = simulation_parameters["microscope"]
    height, width = simulation_parameters["camera_shape_yx"]
    # The narrow detector spans one response radius, centered on the same point.
    narrow = round(p["opm_response_half_extent_um"] / p["pixel_size_um"])
    images = []
    for columns in (narrow, width):
        config = dict(simulation_parameters, camera_shape_yx=(height, columns))
        (focus,) = render_scan(centered_point, config, wavelength_nm=nm)
        images.append(focus.photons_per_ms)

    small, full = images
    xp.testing.assert_allclose(small.max(), full.max(), rtol=1e-6)
    assert small.sum(dtype=xp.float64) < full.sum(dtype=xp.float64)


def test_centered_point_image(centered_point, simulation_parameters, optical_settings):
    """Compare the entire OPM scan to a directly sampled, illuminated O3 response."""
    step, profile, nm = optical_settings
    config = simulation_parameters
    p = config["microscope"]
    grid = scan_axes(centered_point, config, step)
    scan = render_scan(
        centered_point, config, wavelength_nm=nm, profile=profile, grid=grid
    )
    response = o3_psf(config, nm)
    power = illumination_profile(
        xp.asarray(0.0), centered_point.roi_size_zyx_um[2], profile, config
    )
    scale = config["optics"]["source_rate_per_ms"] * power / response.focal_sum

    scans, peaks, errors = [], [], []
    for s, plane in zip(grid.s, scan, strict=True):
        samples = ObliqueSRX(s, grid.r[:, None], grid.x)
        blur = _o3_plane(response.intensity_zyx, samples, p)
        expected = scale * illuminated_point(blur, 0.0, 0.0, s, nm, config)
        measured = plane.photons_per_ms
        scans.append(plane.scan_um)
        peaks.append(measured.max())
        errors.append(xp.abs(measured - expected).max())
        if s == 0:
            focus = plane
            reference = expected

    # An even detector has two equally close samples on each axis.
    peaks = xp.stack(peaks)
    assert scans[int(peaks.argmax())] == 0
    rows = abs(focus.row_um) == abs(focus.row_um).min()
    cols = abs(focus.x_um) == abs(focus.x_um).min()
    lines = focus.photons_per_ms[rows]
    center = lines[:, cols]
    expected_center = reference[rows][:, cols]
    assert center.max() == peaks.max()
    xp.testing.assert_allclose(lines, lines[:, ::-1], atol=1e-5 * float(peaks.max()))
    xp.testing.assert_allclose(center, expected_center, rtol=1e-3)
    assert xp.stack(errors).max() < 1e-3 * expected_center.max()


@pytest.mark.parametrize("nm", CHANNELS_NM)
def test_cartesian_point_image(
    centered_point, simulation_parameters, cartesian_z_um, nm
):
    """Compare every Cartesian sample to the untilted O1 point and its XY sheet."""
    p = simulation_parameters["microscope"]
    config = dict(simulation_parameters, microscope=dict(p, angle_deg=0.0))
    pitch = p["fine_spacing_um"]
    scale = config["optics"]["source_rate_per_ms"] * pitch**2
    _, psf = detection_psf(config, nm)
    psf = psf.astype(xp.float64)
    scan = cartesian_scan(
        centered_point, simulation_parameters, wavelength_nm=nm, z_um=cartesian_z_um
    )
    peaks, errors = [], []
    for depth, plane in zip(cartesian_z_um, scan, strict=True):
        samples = CartesianZYX(depth, plane.y_um[:, None], plane.x_um)
        blur = sample_cartesian(psf, None, samples, pitch)
        expected = scale * illuminated_point(blur, 0.0, -depth, 0.0, nm, config)
        peaks.append(expected.max())
        errors.append(xp.abs(plane.photons_per_ms - expected).max())

    assert xp.stack(errors).max() < 1e-3 * xp.stack(peaks).max()


@pytest.fixture(scope="module")
def emitter_positions(lab_scene, simulation_parameters):
    """Project the recorded Cartesian centers onto the oblique axes."""
    x, y, z = lab_scene.centers_xyz_um.T
    theta = xp.deg2rad(simulation_parameters["microscope"]["angle_deg"])
    return CartesianZYX(z, y, x).to_oblique(theta)


@point_roi
class TestDistributedPoints:
    """Measure the original emitters in one optical scan for each setting."""

    @projection_settings
    def test_sum_projection(self, optical_volume, simulation_parameters):
        """Allow the whole shear and conserve the photon rate in every X column."""
        angle = simulation_parameters["microscope"]["angle_deg"]
        rows = optical_volume[0].row_um
        pitch = rows[1] - rows[0]
        # Lab Y = r cos(θ) + s. Leave room for the largest scan displacement.
        pad = int(xp.ceil(optical_volume[-1].scan_um / pitch))
        extended = rows[0] + xp.arange(-pad, len(rows) + pad) * pitch
        padded = (
            replace(
                plane,
                row_um=extended,
                photons_per_ms=xp.pad(plane.photons_per_ms, ((pad, pad), (0, 0))),
            )
            for plane in optical_volume
        )
        projection = sum_projection(padded, angle)
        columns = xp.stack(
            [
                plane.photons_per_ms.sum(axis=0, dtype=xp.float64)
                for plane in optical_volume
            ]
        )
        xp.testing.assert_allclose(
            projection.photons_per_ms.sum(axis=0), columns.sum(axis=0), rtol=1e-8
        )

    def test_oblique_geometry(
        self,
        emitter_positions,
        lab_scene,
        optical_volume,
        optical_settings,
        simulation_parameters,
    ):
        """Measure the normal distance to each emitter from its known crossing."""
        step, _, nm = optical_settings
        p = simulation_parameters["microscope"]
        scans = xp.asarray([plane.scan_um for plane in optical_volume])
        rows, columns = optical_volume[0].row_um, optical_volume[0].x_um
        for axis, spacing in zip(
            (scans, rows, columns),
            (step, p["fine_spacing_um"], p["fine_spacing_um"]),
            strict=True,
        ):
            xp.testing.assert_allclose(xp.diff(axis), spacing)
            xp.testing.assert_array_equal(axis, -axis[::-1])

        _, y, z = lab_scene.centers_xyz_um.T
        distance, _, _ = sheet_geometry(y, z, scans[:, None], nm, simulation_parameters)
        expected = (scans[:, None] - emitter_positions.s) * xp.sin(
            xp.deg2rad(p["angle_deg"])
        )
        xp.testing.assert_allclose(distance, expected)

    def test_sampled_emitter_positions(
        self,
        emitter_positions,
        lab_scene,
        optical_volume,
        optical_settings,
        simulation_parameters,
    ):
        """Compare each recorded peak to that emitter's sampled O3 response."""
        response = o3_psf(simulation_parameters, optical_settings[2])
        rates = point_photon_rates(
            lab_scene, simulation_parameters, *optical_settings, response=response
        )
        measured = xp.stack([plane.photons_per_ms for plane in optical_volume])
        for center, (indices, expected) in zip(
            xp.column_stack(emitter_positions), rates, strict=True
        ):
            assert measured[indices].argmax() == expected.argmax(), (
                f"Emitter at {center} µm"
            )
