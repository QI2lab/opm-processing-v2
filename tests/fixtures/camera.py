"""ADC codes and gain values for camera correction arithmetic."""

import numpy as np
import pytest


@pytest.fixture
def camera_gain_profile():
    """Provide a prescribed nonuniform detector response for calibration tests."""
    return np.linspace(0.7, 1.3, 1900, dtype=np.float32)


@pytest.fixture
def camera_codes():
    """All recorded uint16 values for physical gain, offset and saturation checks."""
    return np.arange(65536, dtype=np.uint16).reshape(16, 16, 256)
