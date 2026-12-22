"""Residual detector gain estimation and correction with known illumination."""

from dataclasses import replace

import pytest
from tests.fixtures.optics import PROFILES

from opm_processing.imageprocessing.camera import camera_correct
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
def test_residual_column_correction(
    profile, illumination_fields, camera_calibration, camera_gain_profile
):
    """The column response remains after illumination correction and is removed last."""
    camera = replace(camera_calibration, detector_gain_x=camera_gain_profile)
    levels = xp.linspace(24, 240, 200, dtype=xp.float32)
    signal = levels[:, None, None] * illumination_fields[profile]
    field = to_host(illumination_fields[profile])
    samples = to_host(digitize(signal, camera, seed=0))
    (residual,) = estimate_residual_detector_gain(
        samples.reshape(1, 20, 1, 10, *camera.shape_yx),
        field[None, None],
        camera.offset_adu,
        camera.electrons_per_adu,
    )
    raw = digitize(signal, camera, seed=1)
    calibrated = camera_correct(
        to_host(raw), camera.offset_adu, camera.electrons_per_adu
    )

    illuminated = apply_flatfield(calibrated, field)
    corrected = apply_flatfield(calibrated, field, residual)
    xp.testing.assert_allclose(
        xp.asarray(illuminated).mean(axis=(0, 1), dtype=xp.float64),
        levels.mean() * camera_gain_profile,
        rtol=0.01,
    )
    xp.testing.assert_allclose(
        xp.asarray(corrected).mean(axis=(0, 1), dtype=xp.float64),
        levels.mean(),
        rtol=0.01,
    )
