"""Camera calibration and ADC codes for simulator and processing tests."""

import pytest

from opm_processing.simulation.backend import xp


@pytest.fixture(scope="module")
def camera_gain_profile(camera_calibration):
    """Provide a prescribed nonuniform detector response for calibration tests."""
    return xp.linspace(0.7, 1.3, camera_calibration.shape_yx[1], dtype=xp.float32)


@pytest.fixture
def camera_codes(camera_calibration):
    """All ADC codes at the configured bit depth."""
    return xp.arange(2**camera_calibration.bit_depth, dtype=xp.uint16)
