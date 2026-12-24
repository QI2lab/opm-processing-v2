"""Prepare camera-sampled simulator responses for RLGC."""

from __future__ import annotations

from typing import TYPE_CHECKING

from opm_processing.simulation.backend import to_host, xp

if TYPE_CHECKING:
    import numpy as np


def prepare_rlgc_kernel(psf: xp.ndarray) -> np.ndarray:
    """Crop symmetrically about the central pixel at 0.1% of peak and normalize."""
    bounds = []
    for n, indices in zip(psf.shape, xp.nonzero(psf >= 1e-3 * psf.max()), strict=True):
        center = n // 2
        radius = int(xp.abs(indices - center).max())
        bounds.append(slice(center - radius, center + radius + 1))
    psf = psf[tuple(bounds)]
    # A contour reaching pixel zero on an even sensor needs one trailing zero.
    if any(n % 2 == 0 for n in psf.shape):
        psf = xp.pad(psf, [(0, 1 - n % 2) for n in psf.shape])
    return to_host((psf / psf.sum()).astype(xp.float32))
