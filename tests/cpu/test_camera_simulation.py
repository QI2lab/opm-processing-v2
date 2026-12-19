"""Physical pixel integration and digitization of complete oblique scans."""

import pytest

from opm_processing.simulation.backend import xp
from opm_processing.simulation.camera import bin_photon_rate

pytestmark = pytest.mark.unit


def test_sensor_photon_sums(optical_volume, camera_calibration):
    """Check photon rate conservation over the field and within aligned strips."""
    for plane in optical_volume:
        _check_photon_sums(plane, bin_photon_rate(plane, camera_calibration))


def _check_photon_sums(plane, sensor):
    """Compare sensor sums with the same area on the fine grid."""
    fine = plane.photons_per_ms.astype(xp.float64)
    assert sensor.shape == (256, 1900)
    # Bound floating-point accumulation along both integration axes.
    total = fine.sum()
    roundoff = sum(fine.shape) * xp.finfo(float).eps * total.item()
    xp.testing.assert_allclose(sensor.sum(), total, atol=roundoff, rtol=0)

    # Ten camera columns span 23 fine columns. The midline bisects row 294.
    upper = fine[:294].sum(axis=0) + fine[294] / 2
    expected = upper.reshape(-1, 23).sum(axis=1)
    observed = sensor[:128].sum(axis=0).reshape(-1, 10).sum(axis=1)
    xp.testing.assert_allclose(observed, expected, atol=roundoff, rtol=0)


def test_camera_volume(
    optical_volume, camera_volume, camera_calibration, exposure_ms, scan_mode, scene_roi
):
    """Verify exposure, shot noise and calibrated readout in acquisition order."""
    assert camera_volume.shape == (len(optical_volume), 256, 1900)
    assert camera_volume.dtype == xp.uint16
    _, roi_zx = scene_roi
    rng = xp.random.default_rng((round(exposure_ms * 1000), *roi_zx))
    for i, frame in enumerate(camera_volume):
        plane = optical_volume[-1 - i if scan_mode == "stage" else i]
        detected = rng.poisson(bin_photon_rate(plane, camera_calibration) * exposure_ms)
        charge = detected + 1.6 * rng.standard_normal(detected.shape)
        expected = xp.clip(xp.rint(100 + charge / 0.24), 0, 65535)
        assert xp.array_equal(frame, expected)
