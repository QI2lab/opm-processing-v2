"""Residual detector gain estimation and correction with known illumination."""

from dataclasses import replace

import pytest
from tests.fixtures.optics import PROFILES

from opm_processing.imageprocessing.flatfield import (
    apply_flatfield,
    estimate_residual_detector_gain,
)
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.camera import digitize

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("per_plane", [False, True], ids=["shared", "mirror"])
def test_residual_detector_gain(
    camera_calibration, camera_gain_profile, illumination_fields, per_plane
):
    """Recover two different column profiles under shared or plane-specific light."""
    height, width = 200, camera_gain_profile.size
    taper = illumination_fields["edge-taper"][0]
    fields = xp.broadcast_to(taper, (10 if per_plane else 1, 2, height, width)).copy()
    if per_plane:
        fields[1::2] = 1

    # The second channel has a one-column step at the center of the detector.
    gains = xp.stack((camera_gain_profile, xp.roll(camera_gain_profile, width // 2)))
    levels = xp.linspace(24, 240, 200).reshape(20, 10, 1, 1)
    raw = xp.empty((1, 20, 2, 10, height, width), dtype=xp.uint16)
    for c, gain in enumerate(gains):
        camera = replace(
            camera_calibration, shape_yx=(height, width), detector_gain_x=gain
        )
        raw[0, :, c] = digitize(levels * fields[:, c], camera, seed=c)

    estimated = estimate_residual_detector_gain(
        to_host(raw),
        to_host(fields),
        camera_calibration.offset_adu,
        camera_calibration.electrons_per_adu,
    )
    xp.testing.assert_allclose(xp.asarray(estimated), gains, rtol=0.01)


@pytest.mark.parametrize("profile", PROFILES)
def test_residual_column_correction(profile, illumination_fields, camera_gain_profile):
    """Remove the known column response only when the residual gain is supplied."""
    field = illumination_fields[profile]
    levels = xp.asarray([512, 1024], dtype=xp.float32)
    uniform = xp.broadcast_to(levels[:, None, None], (len(levels), *field.shape))
    with_gain = uniform * camera_gain_profile
    calibrated = to_host(with_gain * field)

    illuminated = apply_flatfield(calibrated, to_host(field))
    corrected = apply_flatfield(
        calibrated, to_host(field), to_host(camera_gain_profile)
    )
    precision = xp.finfo(uniform.dtype).resolution
    xp.testing.assert_allclose(xp.asarray(illuminated), with_gain, rtol=precision)
    xp.testing.assert_allclose(xp.asarray(corrected), uniform, rtol=precision)
