"""Compare raw point-source scans with independent simulated exposures."""

import pytest

from opm_processing.simulation.backend import xp
from opm_processing.simulation.metrics import camera_draw_statistics


@pytest.mark.unit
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
