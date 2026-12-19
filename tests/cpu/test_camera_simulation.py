"""Physical pixel integration and digitization of fine oblique planes."""

import numpy as np
import pytest

from tests.simulation.camera import bin_photon_rate, capture

pytestmark = pytest.mark.unit


def test_sensor_photon_sums(optical_plane, camera_calibration):
    """Check photon rate conservation over the field and within aligned strips."""
    _, plane = optical_plane
    fine = plane.photons_per_ms.astype(np.float64)
    sensor = bin_photon_rate(plane, camera_calibration)
    assert sensor.shape == (256, 1900)
    # Bound floating-point accumulation along both integration axes.
    total = fine.sum()
    roundoff = sum(fine.shape) * np.finfo(float).eps * total
    np.testing.assert_allclose(sensor.sum(), total, atol=roundoff, rtol=0)

    # Ten camera columns span 23 fine columns. The midline bisects row 294.
    upper = fine[:294].sum(axis=0) + fine[294] / 2
    expected = upper.reshape(-1, 23).sum(axis=1)
    observed = sensor[:128].sum(axis=0).reshape(-1, 10).sum(axis=1)
    np.testing.assert_allclose(observed, expected, atol=roundoff, rtol=0)


@pytest.mark.parametrize("exposure_ms", [0.5, 10.0])
def test_camera_frame(optical_plane, camera_calibration, exposure_ms):
    """Verify the collected charge and calibrated readout for each exposure."""
    _, plane = optical_plane
    seed = round(exposure_ms * 1000)
    frame = capture(
        plane,
        camera_calibration,
        exposure_ms=exposure_ms,
        rng=np.random.default_rng(seed),
    )
    rng = np.random.default_rng(seed)
    detected = rng.poisson(bin_photon_rate(plane, camera_calibration) * exposure_ms)
    charge = detected + rng.normal(0, 1.6, detected.shape)
    expected = np.clip(np.rint(100 + charge / 0.24), 0, 65535)
    assert frame.dtype == np.uint16
    np.testing.assert_array_equal(frame, expected)
