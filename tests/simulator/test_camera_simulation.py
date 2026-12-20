"""Sensor integration of point-source scans and calibrated raw digitization."""

import pytest

from opm_processing.simulation.backend import xp
from opm_processing.simulation.camera import bin_photon_rate, digitize, pixel_weights
from opm_processing.simulation.camera_likelihood import read_noise_moments

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("fine_size", "pixels", "fraction"),
    [(589, 256, 77 / 256), (4370, 1900, 3 / 10)],
    ids=["row", "x"],
)
def test_pixel_weights(fine_size, pixels, fraction):
    """The first sensor boundary splits cell 2. Every fine cell contributes once."""
    weights = pixel_weights(fine_size, pixels)
    xp.testing.assert_array_equal(xp.asarray(weights.sum(axis=0)), 1)
    xp.testing.assert_allclose(
        weights[:2, 2:3].toarray().ravel(),
        [fraction, 1 - fraction],
        rtol=0,
        atol=xp.finfo(xp.float64).eps,
    )


@pytest.mark.parametrize(
    "scene_roi", [("points", (0, 0))], indirect=True, ids=["points"]
)
def test_sensor_photon_sums(optical_volume, camera_calibration):
    """Conserve photon rate in each plane and each aligned 1.15 µm strip."""
    for plane in optical_volume:
        fine = plane.photons_per_ms
        sensor = bin_photon_rate(plane, camera_calibration)
        assert sensor.shape == camera_calibration.shape_yx
        total = fine.sum(dtype=xp.float64)
        roundoff = sum(fine.shape) * xp.finfo(xp.float64).eps * total.item()
        xp.testing.assert_allclose(sensor.sum(), total, rtol=0, atol=roundoff)

        # The sensor midline bisects the central fine row.
        mid = len(fine) // 2
        upper = fine[:mid].sum(dtype=xp.float64) + fine[mid].sum(dtype=xp.float64) / 2
        xp.testing.assert_allclose(
            sensor[: len(sensor) // 2].sum(), upper, rtol=0, atol=roundoff
        )

        # Ten camera columns and 23 fine columns span the same physical width.
        xp.testing.assert_allclose(
            sensor.reshape(len(sensor), -1, 10).sum(axis=(0, 2)),
            fine.reshape(len(fine), -1, 23).sum(axis=(0, 2), dtype=xp.float64),
            rtol=0,
            atol=roundoff,
        )


@pytest.mark.parametrize(("photons", "mean_adu"), [(24, 200), (240, 1100)])
def test_digitize(camera_calibration, camera_codes, photons, mean_adu):
    """Check the raw ADC mean and variance of 40,000 independent measurements."""
    camera = camera_calibration
    raw = digitize(xp.full(40_000, photons, dtype=xp.float64), camera, seed=0)
    codes = camera_codes.ravel()
    _, _, _, read_variance = read_noise_moments(codes, codes, photons, camera)
    variance = photons / camera.electrons_per_adu**2 + read_variance

    assert raw.dtype == xp.uint16
    xp.testing.assert_allclose(raw.mean(), mean_adu, rtol=0.01)
    xp.testing.assert_allclose(raw.var(), variance, rtol=0.05)
