"""Generated optical kernels must retain their declared physical coordinates."""

from dataclasses import replace

import numpy as np
import pytest

from opm_processing.imageprocessing.opmpsf import (
    camera_grid_center,
    centered_sensor_axes,
    create_psf_silicone_100x,
    generate_proj_psf,
    generate_skewed_psf,
    get_skewed_coords,
    get_skewed_roi_size,
    integrate_camera_pixels,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("step_um", (0.4, 1.2))
def test_camera_grid_center_matches_oblique_landmarks(microscope_parameters, step_um):
    """Anchor the emitter coordinates used by ROI tests to physical sensor corners."""
    pitch = microscope_parameters.pixel_size_um
    shape = (4, 3, 5)
    # Two row intervals at 30 degrees span one pitch in Z and sqrt(3) pitches in Y.
    far_xyz = (4 * pitch, 3 * step_um + np.sqrt(3) * pitch, pitch)
    axes = get_skewed_coords(shape, pitch, step_um, np.pi / 6)
    # The longest mean combines 12 scan-row coordinates and their projections.
    roundoff = 16 * np.finfo(np.float64).eps
    np.testing.assert_array_equal([axis.flat[0] for axis in axes], 0)
    np.testing.assert_allclose(
        [axis.flat[-1] for axis in axes], far_xyz, rtol=roundoff, atol=0
    )
    center_zyx = camera_grid_center(shape, pitch, step_um, 30)
    np.testing.assert_allclose(
        center_zyx, np.array(far_xyz[::-1]) / 2, rtol=roundoff, atol=0
    )


@pytest.mark.parametrize("geometry", ["cartesian", "projection"])
def test_lateral_taper_preserves_optical_reflection_symmetry(
    microscope_parameters, production_psf_parameters, geometry
):
    """A centered isotropic pupil and radial taper have no preferred lateral side."""
    microscope = microscope_parameters
    if geometry == "cartesian":
        kernel = create_psf_silicone_100x(
            microscope.pixel_size_um,
            microscope.fine_spacing_um,
            15,
            3,
            microscope.wavelength_um,
            0,
            parameters=production_psf_parameters,
        )
    else:
        kernel = generate_proj_psf(
            microscope.wavelength_um,
            microscope.pixel_size_um,
            parameters=production_psf_parameters,
        )
    np.testing.assert_allclose(kernel, kernel[..., ::-1], rtol=2e-12, atol=1e-15)
    np.testing.assert_allclose(kernel, kernel[..., ::-1, :], rtol=2e-12, atol=1e-15)


@pytest.mark.parametrize("step", [0.115, 0.4, 1.2])
def test_skewed_support_rounds_a_dimensionless_scan_count(microscope_parameters, step):
    """The minimum scan count is a ceiling of physical extent divided by spacing."""
    theta = np.deg2rad(microscope_parameters.angle_deg)
    pitch = microscope_parameters.pixel_size_um
    extent = (0.8, 0.7, 0.6)
    scans, rows, columns = get_skewed_roi_size(extent, theta, pitch, step, False)
    scan_extent = 0.5 * (rows + 1) * pitch * np.cos(theta) + extent[1]
    assert (scans - 1) * step < scan_extent <= scans * step
    assert rows * pitch * np.sin(theta) >= extent[0]
    assert columns * pitch >= extent[2]


@pytest.mark.parametrize("missing", ["NA", "ng", "ni0"])
def test_missing_lens_calibration_cannot_select_package_defaults(
    production_psf_parameters, microscope_parameters, missing
):
    """Theoretical optics require the acquisition's lens, sample and glass data."""
    parameters = dict(
        production_psf_parameters, lens=dict(production_psf_parameters["lens"])
    )
    parameters["lens"].pop(missing)
    microscope = microscope_parameters
    with pytest.raises(ValueError, match=missing):
        generate_skewed_psf(
            microscope.wavelength_um,
            microscope.pixel_size_um,
            microscope.scan_step_um,
            microscope.angle_deg,
            parameters=parameters,
        )


@pytest.mark.parametrize("geometry", ("oblique", "cartesian"))
@pytest.mark.parametrize("pixel_samples", (1, 3, 5, 9))
def test_tilted_sensor_integrates_area_instead_of_point_sampling(
    geometry, pixel_samples, quadratic_camera_field, microscope_parameters
):
    """Known quadratic irradiance gives exact midpoint error proportional to n^-2."""
    p = replace(microscope_parameters, pixel_samples=pixel_samples)
    case = quadratic_camera_field
    actual = integrate_camera_pixels(
        case.field,
        case.axes,
        centered_sensor_axes(
            case.shape, (p.scan_step_um, p.pixel_size_um, p.pixel_size_um)
        ),
        pixel_size_um=p.pixel_size_um,
        theta_deg=p.angle_deg,
        samples=p.pixel_samples,
        geometry=geometry,
    ).item()
    # Rotation preserves y²+z². The exact pixel integral of 10+2x²+y²+z² is
    # 10*p²+p^4/4; n midpoint samples undercount it by exactly p^4/(4*n²).
    pitch = p.pixel_size_um
    integral = 10 * pitch**2 + pitch**4 / 4
    midpoint_error = pitch**4 / (4 * pixel_samples**2)
    # Linear interpolation of a*x² over spacing h errs by at most a*h²/4.
    # The three coefficients sum to four. Convex trilinear weights retain this
    # bound; 32 float64 operations per quadrature point cover accumulation.
    spacing = case.axes[0][1] - case.axes[0][0]
    interpolation_error = pitch**2 * spacing**2
    operations = 32 * pixel_samples**2
    gamma = operations * np.finfo(np.float64).eps
    gamma /= 1 - gamma
    roundoff = gamma * case.field.max() * pitch**2
    assert integral - actual == pytest.approx(
        midpoint_error, abs=interpolation_error + roundoff
    )


@pytest.mark.parametrize("angle", [30, 38])
@pytest.mark.parametrize("step", [0.2, 0.4, 0.8])
def test_oblique_pixel_coordinates_match_linear_field(
    linear_camera_field, angle, step, microscope_parameters
):
    """A known concentration ramp gives exact values at tilted pixel centers."""
    case = linear_camera_field
    p = replace(
        microscope_parameters,
        pixel_size_um=0.13,
        angle_deg=angle,
        scan_step_um=step,
        pixel_samples=1,
    )
    theta = np.deg2rad(angle)
    shifts = (
        case.center[1] - case.center[2] / np.tan(theta),
        case.center[2] / np.sin(theta),
        case.center[0],
    )
    sensor_axes = tuple(
        axis + offset
        for axis, offset in zip(
            centered_sensor_axes(case.shape, (step, 0.13, 0.13)), shifts, strict=True
        )
    )
    actual = integrate_camera_pixels(
        case.field,
        case.axes,
        sensor_axes,
        pixel_size_um=p.pixel_size_um,
        theta_deg=p.angle_deg,
        samples=p.pixel_samples,
        area_integral=False,
    )
    expected = np.empty(case.shape)
    for s, r, c in np.ndindex(case.shape):
        row = (r - 5.5) * 0.13
        xyz = (
            (c - 4) * 0.13 + case.center[0],
            (s - 3) * step + row * np.cos(theta) + case.center[1],
            row * np.sin(theta) + case.center[2],
        )
        expected[s, r, c] = 100 + np.dot((2, 3, 5), xyz)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
