"""Camera offset, readout noise, gain and clipping."""

import numpy as np
import pytest
from scipy.stats import norm

from opm_processing.imageprocessing.camera import (
    camera_correct,
    qi2lab_stage_scan_camera_gain,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("offset", [100, 1000])
@pytest.mark.parametrize("qe", [1.0, 0.9])
def test_camera_calibration_transforms_read_noise_units(camera_codes, offset, qe):
    """Gain scales noise RMS; subtracting offset does not, including ADC rounding.

    Isolate Gaussian read noise around 96 fixed photoelectrons so clipping and
    shot noise cannot conceal a units error. Integrate exact normal ADC-bin
    probabilities rather than approximate quantization noise as uniform.
    """
    electrons_per_adu, sigma_e, signal_e = 0.24, 1.6, 96.0
    sigma_adu = sigma_e / electrons_per_adu
    relative_code = (
        camera_codes.astype(np.float64) - offset - signal_e / electrons_per_adu
    )
    probability = norm.cdf((relative_code + 0.5) / sigma_adu) - norm.cdf(
        (relative_code - 0.5) / sigma_adu
    )
    np.testing.assert_allclose(probability.sum(), 1, atol=2e-15, rtol=0)
    observed = camera_correct(camera_codes, offset, electrons_per_adu / qe).astype(
        np.float64
    )
    mean = np.sum(observed * probability)
    variance = np.sum((observed - mean) ** 2 * probability)
    adc_variance = np.sum(relative_code**2 * probability)
    np.testing.assert_allclose(mean, signal_e / qe, rtol=2 * np.finfo(np.float32).eps)
    np.testing.assert_allclose(
        variance,
        adc_variance * (electrons_per_adu / qe) ** 2,
        rtol=32 * np.finfo(np.float32).eps,
    )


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
    raw = camera_codes
    actual = camera_correct(raw, 100.25, conversion)
    # Prescribed photon counts provide independent transfer anchors. Checking
    # every remaining ADC increment needs no copy of the calibration function.
    anchors = (0, 99, 100, 101, 102, 103, 500, 501, 1000, 65535)
    np.testing.assert_allclose(
        actual.ravel()[list(anchors)],
        anchor_counts,
        rtol=2 * np.finfo(np.float32).eps,
        atol=0,
    )
    # Two float32 operations bound each sample's error by gamma_2 times the
    # full ADC-range signal; adjacent errors add in the first difference.
    error = 2 * np.finfo(np.float32).eps
    roundoff = error / (1 - error) * 65536 * conversion
    np.testing.assert_allclose(
        np.diff(actual.ravel()[101:].astype(np.float64)),
        conversion,
        rtol=0,
        atol=2 * roundoff,
    )
    assert np.all(actual.ravel()[:101] == 0)
    assert actual.ravel()[-1] > 0
    assert not np.shares_memory(actual, raw)


def test_camera_gain_correction(camera_gain_profile):
    """Apply the recorded response at the matching detector columns."""
    raw = np.full((2, 3, 1900), 110, dtype=np.uint16)
    corrected = camera_correct(raw, 100.0, 1.0, detector_gain_x=camera_gain_profile)
    assert corrected.dtype == np.float32
    for column in (100, 1079):
        np.testing.assert_allclose(
            corrected[..., column], 10.0 / camera_gain_profile[column]
        )


@pytest.mark.parametrize(
    "origin,width",
    [(0, 1900), (201, 1900), (251, 1900), (1290, 80), (1330, 20), (1355, 80)],
)
def test_stage_gain_retains_measured_sensor_coordinates(origin, width):
    """Recover fixed calibrated sensor samples through full and partial camera ROIs."""
    gain = qi2lab_stage_scan_camera_gain(width, origin)
    assert gain.shape == (width,) and gain.dtype == np.float32
    raw = np.full((2, 3, width), 1100, np.uint16)
    corrected = camera_correct(raw, 100, 0.24, detector_gain_x=gain)
    for sensor, expected in (
        (1296, 1),
        (1297, 0.998620),
        (1330, 0.717388),
        (1354, 0.992173),
        (1355, 1),
    ):
        column = sensor - origin
        if 0 <= column < width:
            assert gain[column] == np.float32(expected)
            np.testing.assert_allclose(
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
        ([1, np.nan], 0, "finite and positive"),
        ([1, np.inf], 0, "finite and positive"),
    ],
)
def test_detector_calibration_rejects_invalid_gain_and_crop(
    camera_codes, profile, offset, message
):
    """Reject unusable detector calibration before correcting camera values."""
    with pytest.raises(ValueError, match=message):
        camera_correct(
            camera_codes[:1, :1, :2],
            100,
            0.24,
            detector_gain_x=np.asarray(profile),
            detector_x_offset=offset,
        )


@pytest.mark.parametrize("shape", [(5, 8), (2, 3, 5, 8)])
def test_camera_images(shape):
    """Apply the same camera transfer across the leading image axes."""
    raw = np.full(shape, 110, np.uint16)
    actual = camera_correct(raw, 100, 0.25)
    np.testing.assert_array_equal(actual, np.full(shape, 2.5, np.float32))
    np.testing.assert_array_equal(raw, 110)
