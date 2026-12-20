"""Camera offset, readout noise, gain and clipping."""

from dataclasses import replace

import pytest
from numpy import shares_memory

from opm_processing.imageprocessing.camera import (
    camera_correct,
    qi2lab_stage_scan_camera_gain,
)
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.camera_likelihood import read_noise_moments

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("offset", [100, 1000])
@pytest.mark.parametrize("qe", [1.0, 0.9])
def test_camera_calibration_transforms_read_noise_units(
    camera_codes, camera_calibration, offset, qe
):
    """Check the calibrated mean and read noise at 96 fixed photoelectrons."""
    camera = replace(camera_calibration, offset_adu=offset)
    conversion = camera.electrons_per_adu / qe
    observed = camera_correct(to_host(camera_codes), offset, conversion)
    probability, adc_variance, mean, variance = read_noise_moments(
        camera_codes, xp.asarray(observed), signal_e=96.0, camera=camera
    )
    eps = xp.finfo(xp.float32).eps
    xp.testing.assert_allclose(probability.sum(), 1, atol=2e-15, rtol=0)
    xp.testing.assert_allclose(mean, 96.0 / qe, rtol=2 * eps)
    xp.testing.assert_allclose(variance, adc_variance * conversion**2, rtol=32 * eps)


@pytest.mark.parametrize(
    ("conversion", "anchor_counts"),
    [
        (0.24, (0, 0, 0, 0.18, 0.42, 0.66, 95.94, 96.18, 215.94, 15704.34)),
        (
            0.24 / 0.9,
            (
                0,
                0,
                0,
                1 / 5,
                7 / 15,
                11 / 15,
                533 / 5,
                1603 / 15,
                3599 / 15,
                261739 / 15,
            ),
        ),
    ],
)
def test_camera_transfer_dark_saturation_and_rounding(
    camera_codes, conversion, anchor_counts
):
    """Cover dark subtraction, saturation and rounding of every uint16 code."""
    raw = to_host(camera_codes)
    corrected = camera_correct(raw, 100.25, conversion)
    # Check the original host buffers before any device copy.
    assert not shares_memory(corrected, raw)
    actual = xp.asarray(corrected).ravel()
    # Prescribed photon counts provide independent transfer anchors. Checking
    # every remaining ADC increment needs no copy of the calibration function.
    anchors = (0, 99, 100, 101, 102, 103, 500, 501, 1000, 65535)
    xp.testing.assert_allclose(
        actual[list(anchors)],
        anchor_counts,
        rtol=2 * xp.finfo(xp.float32).eps,
        atol=0,
    )
    # Two float32 operations bound each sample's error by gamma_2 times the
    # full ADC-range signal; adjacent errors add in the first difference.
    error = 2 * xp.finfo(xp.float32).eps
    roundoff = error / (1 - error) * 65536 * conversion
    xp.testing.assert_allclose(
        xp.diff(actual[101:].astype(xp.float64)),
        conversion,
        rtol=0,
        atol=2 * roundoff,
    )
    assert xp.all(actual[:101] == 0)
    assert actual[-1] > 0


def test_camera_gain_correction(camera_gain_profile):
    """Apply the recorded response at the matching detector columns."""
    raw = xp.full((2, 3, 1900), 110, dtype=xp.uint16)
    corrected = camera_correct(
        to_host(raw), 100.0, 1.0, detector_gain_x=to_host(camera_gain_profile)
    )
    assert corrected.dtype == xp.float32
    for column in (100, 1079):
        xp.testing.assert_allclose(
            corrected[..., column], 10.0 / camera_gain_profile[column]
        )


@pytest.mark.parametrize(
    "origin,width",
    [(0, 1900), (201, 1900), (251, 1900), (1290, 80), (1330, 20), (1355, 80)],
)
def test_stage_gain_retains_measured_sensor_coordinates(origin, width):
    """Recover fixed calibrated sensor samples through full and partial camera ROIs."""
    gain = qi2lab_stage_scan_camera_gain(width, origin)
    assert gain.shape == (width,) and gain.dtype == xp.float32
    raw = xp.full((2, 3, width), 1100, xp.uint16)
    corrected = camera_correct(to_host(raw), 100, 0.24, detector_gain_x=gain)
    for sensor, expected in (
        (1296, 1),
        (1297, 0.998620),
        (1330, 0.717388),
        (1354, 0.992173),
        (1355, 1),
    ):
        column = sensor - origin
        if 0 <= column < width:
            assert gain[column] == xp.float32(expected)
            xp.testing.assert_allclose(
                corrected[..., column], 240 / expected, rtol=2e-7
            )


@pytest.mark.parametrize(
    "profile,offset,message",
    [
        ([1, 1], -1, "crop is outside"),
        ([1, 1], 1, "crop is outside"),
        ([[1, 1]], 0, "crop is outside"),
        ([1, 0], 0, "finite and positive"),
        ([1, -1], 0, "finite and positive"),
        ([1, xp.nan], 0, "finite and positive"),
        ([1, xp.inf], 0, "finite and positive"),
    ],
)
def test_detector_calibration_rejects_invalid_gain_and_crop(
    camera_codes, profile, offset, message
):
    """Reject unusable detector calibration before correcting camera values."""
    with pytest.raises(ValueError, match=message):
        camera_correct(
            to_host(camera_codes[:1, :1, :2]),
            100,
            0.24,
            detector_gain_x=to_host(xp.asarray(profile)),
            detector_x_offset=offset,
        )


@pytest.mark.parametrize("shape", [(5, 8), (2, 3, 5, 8)])
def test_camera_images(shape):
    """Apply the same camera transfer across the leading image axes."""
    raw = to_host(xp.full(shape, 110, xp.uint16))
    actual = camera_correct(raw, 100, 0.25)
    xp.testing.assert_array_equal(actual, xp.full(shape, 2.5, xp.float32))
    xp.testing.assert_array_equal(raw, 110)
