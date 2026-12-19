"""Integrate oblique photon rates over sensor pixels and digitize the charge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import PPoly

if TYPE_CHECKING:
    from tests.simulation.optics import OpticalPlane


@dataclass(frozen=True)
class Camera:
    """Sensor geometry, electron-domain read noise and ADC calibration."""

    read_noise_e: float
    electrons_per_adu: float
    offset_adu: float
    bit_depth: int
    shape_yx: tuple[int, int]


def bin_photon_rate(plane: OpticalPlane, camera: Camera) -> np.ndarray:
    """Sum fine-cell rates by fractional overlap with each camera pixel.

    In fine-cell units each cell has width one and constant rate. Differences
    of the integral at sensor edges give the sum over each pixel footprint.
    """
    rate = plane.photons_per_ms
    for size in camera.shape_yx:
        length = rate.shape[0]
        integral = PPoly(rate[None], np.arange(length + 1)).antiderivative()
        edges = np.linspace(0, length, size + 1)
        # Transpose after each axis so the second pass restores row, X order.
        rate = np.diff(integral(edges), axis=0).T
    return rate


def capture(
    plane: OpticalPlane, camera: Camera, *, exposure_ms: float, rng: np.random.Generator
) -> np.ndarray:
    """Sum rates over each pixel, integrate for the shutter interval and digitize."""
    if not np.isfinite(exposure_ms) or exposure_ms <= 0:
        raise ValueError("Camera exposure must be finite and positive")
    expected_electrons = bin_photon_rate(plane, camera) * exposure_ms
    return digitize(expected_electrons, camera, seed=rng)


def digitize(
    expected_electrons: np.ndarray,
    camera: Camera,
    *,
    seed: int | np.random.Generator = 42,
) -> np.ndarray:
    """Apply photon statistics, electron read noise, gain/offset and integer ADC.

    Parameters
    ----------
    expected_electrons
        Expected detected charge in electrons per pixel.
    camera
        Camera calibration and read-noise parameters.
    seed
        Seed or a generator shared across consecutive frames.

    Returns
    -------
    numpy.ndarray
        Unsigned integer ADC pixels. The camera offset remains in the image;
        read noise may produce values below it. No signed image is exported.
    """
    if (
        not np.isfinite(expected_electrons).all()
        or np.any(expected_electrons < 0)
        or camera.electrons_per_adu <= 0
        or camera.read_noise_e < 0
        or not 1 <= camera.bit_depth <= 16
    ):
        raise ValueError("Require nonnegative means/noise and positive camera gain")
    rng = np.random.default_rng(seed)
    detected = rng.poisson(expected_electrons)
    charge = detected + rng.normal(0, camera.read_noise_e, detected.shape)
    raw = np.clip(
        np.rint(camera.offset_adu + charge / camera.electrons_per_adu),
        0,
        2**camera.bit_depth - 1,
    ).astype(np.uint16)
    return raw
