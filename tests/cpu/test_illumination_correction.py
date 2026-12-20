"""Illumination correction on a single uniform detector plane."""

from typing import get_args

import pytest

from opm_processing.imageprocessing.camera import illumination_correct
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.optics import Profile, illumination_profile


@pytest.mark.unit
@pytest.mark.parametrize("profile", get_args(Profile))
def test_illumination_correction(profile, simulation_parameters, camera_calibration):
    """Recover the uniform input across the entire field, including dim regions."""
    shape = camera_calibration.shape_yx
    width = shape[1]
    pitch = simulation_parameters["microscope"]["pixel_size_um"]
    x_um = (xp.arange(width) - (width - 1) / 2) * pitch
    field = illumination_profile(x_um, width * pitch, profile, simulation_parameters)
    field = xp.broadcast_to(field, shape)

    # A power of two scales the float32 profile exactly.
    uniform = xp.full(shape, 1024, dtype=xp.float32)
    illuminated = uniform * field
    if profile == "uniform":
        xp.testing.assert_array_equal(illuminated, uniform)
    else:
        assert xp.all(illuminated[:, [0, -1]] < illuminated.max())
    if profile == "edge-taper-dip":
        assert xp.all(illuminated[:, width // 2] < illuminated.max())

    corrected = illumination_correct(to_host(illuminated), to_host(field))
    xp.testing.assert_array_equal(xp.asarray(corrected), uniform)
