"""Sensor integration and raw digitization of point-source scans."""

import pytest

from opm_processing.simulation.backend import xp
from opm_processing.simulation.camera import bin_photon_rate, pixel_weights
from opm_processing.simulation.metrics import camera_draw_statistics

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

        # Ten camera columns and 23 fine columns span the same physical width.
        xp.testing.assert_allclose(
            sensor.reshape(len(sensor), -1, 10).sum(axis=(0, 2)),
            fine.reshape(len(fine), -1, 23).sum(axis=(0, 2), dtype=xp.float64),
            rtol=0,
            atol=roundoff,
        )


@pytest.mark.parametrize(
    "scene_roi", [("points", (0, 0))], indirect=True, ids=["points"]
)
def test_camera_simulation(
    camera_volume,
    camera_draws,
    fluorescent_pixels,
    exposure_ms,
    rms_by_exposure,
    request,
):
    """Measure RMS distances to the pixelwise mode in raw ADU."""
    mask, rates = fluorescent_pixels
    assert rates.size
    assert camera_volume.shape == mask.shape
    assert camera_volume.dtype == xp.uint16

    observed = camera_volume[mask].astype(xp.float64)
    draws = camera_draws.astype(xp.float64)
    _, rms, simulated_rms, _ = camera_draw_statistics(observed, draws)
    rms_by_exposure["ADU", exposure_ms].append((rms, simulated_rms))
    request.node.user_properties.extend(
        [("rms_adu", rms), ("median_rms_adu", simulated_rms)]
    )
