"""Sensor coordinates, scan extent and lens parameter validation."""

import numpy as np
import pytest

from opm_processing.imageprocessing.opmpsf import (
    camera_grid_center,
    generate_skewed_psf,
    get_skewed_coords,
    get_skewed_roi_size,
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
