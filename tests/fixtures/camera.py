"""Camera calibration and ADC codes for simulator and processing tests."""

import pytest

from opm_processing.simulation.backend import xp


@pytest.fixture
def camera_gain_profile():
    """Provide a prescribed nonuniform detector response for calibration tests."""
    return xp.linspace(0.7, 1.3, 1900, dtype=xp.float32)


@pytest.fixture
def camera_codes():
    """All recorded uint16 values for physical gain, offset and saturation checks."""
    return xp.arange(65536, dtype=xp.uint16)
