"""Camera reference measurements and calibration inputs."""

import numpy as np
import pytest


def expected_camera_charge(planes, camera, roi_zx, exposure_ms, mode):
    """Replay the known Poisson and read-noise draws before ADC conversion."""
    from opm_processing.simulation.backend import xp
    from opm_processing.simulation.camera import bin_photon_rate

    rng = xp.random.default_rng((round(exposure_ms * 1000), *roi_zx))
    for plane in reversed(planes) if mode == "stage" else planes:
        detected = rng.poisson(bin_photon_rate(plane, camera) * exposure_ms)
        yield detected + 1.6 * rng.standard_normal(detected.shape)


@pytest.fixture
def camera_gain_profile():
    """Provide a prescribed nonuniform detector response for calibration tests."""
    return np.linspace(0.7, 1.3, 1900, dtype=np.float32)


@pytest.fixture
def camera_codes():
    """All recorded uint16 values for physical gain, offset and saturation checks."""
    return np.arange(65536, dtype=np.uint16).reshape(16, 16, 256)
