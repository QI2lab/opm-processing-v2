"""Compare a corrected exposure with the simulated mode at fluorescent pixels."""

from collections import defaultdict

import pytest
import torch

from opm_processing.imageprocessing.camera import camera_correct
from opm_processing.simulation.backend import to_host, xp


@pytest.fixture(scope="module")
def rms_by_exposure():
    """Compare medians across optical settings once per exposure."""
    results = defaultdict(list)
    yield results
    for exposure_ms, pairs in results.items():
        observed, simulated = xp.median(xp.asarray(pairs), axis=0)
        xp.testing.assert_allclose(
            observed, simulated, rtol=0.10, atol=0, err_msg=f"{exposure_ms} ms"
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "scene_roi", [("points", (0, 0))], indirect=True, ids=["points"]
)
def test_camera_correction(
    camera_volume,
    camera_draws,
    fluorescent_pixels,
    camera_calibration,
    exposure_ms,
    rms_by_exposure,
    request,
):
    """Report per-pixel modes and held-out measurements in detected photon equivalents."""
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
    simulated_rms = float(xp.median(distances))
    rms_by_exposure[exposure_ms].append((float(rms), simulated_rms))
    request.node.user_properties.extend(
        [
            ("feature_pixels", rates.size),
            ("draws", len(draws)),
            ("pixel_syx", to_host(xp.argwhere(mask)).tolist()),
            ("mode_photons", to_host(mode).tolist()),
            ("observed_photons", to_host(observed).tolist()),
            ("rms_e", float(rms)),
            ("median_rms_e", simulated_rms),
            ("percentile", float(100 * xp.mean(distances <= rms))),
        ]
    )
