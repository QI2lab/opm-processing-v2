"""Calibrated intensities in the reconstruction operator."""

import importlib

import numpy as np
import pytest


@pytest.mark.unit
@pytest.mark.parametrize(
    "scan_factor", [None, 1, 2, 3], ids=["planar", "native", "refined-2x", "refined-3x"]
)
@pytest.mark.parametrize("crop_scan", [None, 2], ids=["full", "chunked"])
def test_calibrated_input_preserves_subcount_intensity(
    cupy_gpu, scan_factor, crop_scan
):
    """Retain calibrated values and acquired-plane coordinates under identity optics."""
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")

    observed = np.broadcast_to(
        np.array((-0.4, 31.9, 64.1, 80000.2), np.float32), (8, 4)
    )
    expected = np.broadcast_to(np.array((0, 31.9, 64.1, 80000.2), np.float32), (8, 4))
    psf = np.ones((1, 1), np.float32)
    if scan_factor is not None:
        # Distinct planes expose a shifted chunk or sampling phase while
        # retaining the original calibrated-count range and float32 bound.
        observed = np.linspace(0.5, 1, 11, dtype=np.float32)[:, None, None] * observed
        target = np.zeros(((observed.shape[0] - 1) * scan_factor + 1, 8, 4), np.float32)
        target[::scan_factor] = np.maximum(observed, 0)
        expected = target
        psf = psf[None]
    actual = solver.rlgc(
        observed,
        psf,
        crop_scan=crop_scan,
        scan_upsample_factor=scan_factor or 1,
        boundary="reflect" if scan_factor is None else "zero",
        gradient_consensus=False,
        max_iterations=1,
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=0.02)
