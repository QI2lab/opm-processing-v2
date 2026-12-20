"""Compare a corrected exposure with the simulated mode at fluorescent pixels."""

import pytest
import torch

from opm_processing.imageprocessing.camera import camera_correct
from opm_processing.simulation.backend import to_host, xp


@pytest.mark.unit
@pytest.mark.parametrize(
    "scene_roi", [("points", (0, 0))], indirect=True, ids=["points"]
)
def test_camera_correction(
    camera_volume,
    camera_draws,
    fluorescent_pixels,
    camera_calibration,
    request,
):
    """Report the held-out scan's distance to the per-pixel mode in electrons."""
    mask, rates = fluorescent_pixels
    assert rates.size
    calibration = camera_calibration.offset_adu, camera_calibration.electrons_per_adu
    corrected = camera_correct(to_host(camera_volume), *calibration)
    assert corrected.shape == camera_volume.shape
    assert corrected.dtype == xp.float32
    observed = xp.asarray(corrected)[mask]
    assert xp.all(xp.isfinite(observed) & (observed >= 0))

    draws = xp.asarray(camera_correct(camera_draws, *calibration))
    mode = xp.from_dlpack(torch.mode(torch.from_dlpack(draws), dim=0).values)
    rms = xp.sqrt(xp.mean((observed - mode) ** 2, dtype=xp.float64))
    distances = xp.sqrt(xp.mean((draws - mode) ** 2, axis=1, dtype=xp.float64))
    request.node.user_properties.extend(
        [
            ("feature_pixels", rates.size),
            ("draws", len(draws)),
            ("rms_e", float(rms)),
            ("median_rms_e", float(xp.median(distances))),
            ("percentile", float(100 * xp.mean(distances <= rms))),
        ]
    )
