"""Integrate oblique photon rates over sensor pixels and digitize the charge."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal, Self

from opm_processing.simulation.backend import PPoly, sparse, xp

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from opm_processing.simulation.optics import CartesianPlane, OpticalPlane

    SensorPlane = CartesianPlane | OpticalPlane

ScanMode = Literal["mirror", "stage"]
AcquisitionMode = Literal[ScanMode, "projection"]


@dataclass(frozen=True)
class Camera:
    """Sensor geometry, read noise and ADC calibration with optional column gain."""

    read_noise_e: float
    electrons_per_adu: float
    offset_adu: float
    bit_depth: int
    shape_yx: tuple[int, int]
    detector_gain_x: xp.ndarray | None = None

    def __post_init__(self) -> None:
        """Load one positive relative gain per recorded column on the active backend."""
        if self.detector_gain_x is None:
            return
        gain = xp.asarray(self.detector_gain_x, dtype=xp.float64)
        if gain.shape != (self.shape_yx[1],) or not xp.all(
            xp.isfinite(gain) & (gain > 0)
        ):
            raise ValueError("Expected one finite positive gain per camera column")
        object.__setattr__(self, "detector_gain_x", gain)

    @classmethod
    def from_config(cls, config: Mapping) -> Self:
        """Read the detector calibration and sensor region from the simulation settings."""
        return cls(
            **config["microscope"]["camera"], shape_yx=tuple(config["camera_shape_yx"])
        )

    @property
    def max_code(self) -> int:
        """Largest unsigned code recorded by the ADC."""
        return 2**self.bit_depth - 1

    def adc_codes(self, charge: xp.ndarray) -> xp.ndarray:
        """Convert charge after readout to rounded, clipped detector codes."""
        raw = xp.rint(self.offset_adu + charge / self.electrons_per_adu)
        return xp.clip(raw, 0, self.max_code).astype(xp.uint16)


def integrate_cells(rate: xp.ndarray, edges: xp.ndarray) -> xp.ndarray:
    """Sum constant photon rates between fractional cell edges along axis zero."""
    integral = PPoly(rate[None], xp.arange(rate.shape[0] + 1)).antiderivative()
    return xp.diff(integral(edges), axis=0)


@lru_cache(maxsize=2)
def pixel_weights(length: int, size: int) -> sparse.csr_matrix:
    """Apply the same integral to unit cells once per sensor axis."""
    edges = xp.linspace(0, length, size + 1)
    return sparse.csr_matrix(integrate_cells(xp.eye(length), edges))


def bin_sensor_pixels(values: xp.ndarray, camera: Camera) -> xp.ndarray:
    """Sum a fine oblique plane by fractional overlap with each camera pixel.

    In fine-cell units each cell has width one and constant value. Differences
    of the integral at sensor edges give the sum over each pixel footprint.
    """
    values = xp.asarray(values, dtype=xp.float64)
    for size in camera.shape_yx:
        # Transpose after each axis so the second pass restores row, X order.
        values = (pixel_weights(values.shape[0], size) @ values).T
    return values


def bin_photon_rate(plane: SensorPlane, camera: Camera) -> xp.ndarray:
    """Sum the optical photon rates over the sensor pixel footprints."""
    return bin_sensor_pixels(plane.photons_per_ms, camera)


def capture(
    plane: SensorPlane, camera: Camera, *, exposure_ms: float, rng: xp.random.Generator
) -> xp.ndarray:
    """Sum rates over each pixel, integrate for the shutter interval and digitize."""
    if not xp.isfinite(exposure_ms) or exposure_ms <= 0:
        raise ValueError("Camera exposure must be finite and positive")
    expected_electrons = bin_photon_rate(plane, camera) * exposure_ms
    return digitize(expected_electrons, camera, seed=rng)


def capture_scan(
    planes: Iterable[SensorPlane],
    camera: Camera,
    *,
    exposure_ms: float,
    roi_zyx: tuple[int, int, int] = (0, 0, 0),
    seed: int | None = None,
) -> xp.ndarray:
    """Digitize a complete scan with a reproducible noise stream per ROI."""
    if seed is None:
        seed = round(exposure_ms * 1000)
    rng = xp.random.default_rng((seed, *roi_zyx))
    return xp.stack(
        [capture(plane, camera, exposure_ms=exposure_ms, rng=rng) for plane in planes]
    )


def digitize(
    expected_electrons: xp.ndarray,
    camera: Camera,
    *,
    seed: int | xp.random.Generator = 42,
) -> xp.ndarray:
    """Apply photon statistics, column gain, read noise and ADC conversion.

    Parameters
    ----------
    expected_electrons
        Expected detected photons per pixel. The last axis is detector X.
    camera
        Optional detector_gain_x scales the photon counts before read noise
        is added. The ADC offset is independent of column gain.
    seed
        Seed or a generator shared across consecutive frames.

    Returns
    -------
    xp.ndarray
        Unsigned integer ADC pixels. The camera offset remains in the image;
        read noise may produce values below it. No signed image is exported.
    """
    if (
        not xp.isfinite(expected_electrons).all()
        or xp.any(expected_electrons < 0)
        or camera.electrons_per_adu <= 0
        or camera.read_noise_e < 0
        or not 1 <= camera.bit_depth <= 16
    ):
        raise ValueError("Require nonnegative means/noise and positive camera gain")
    rng = xp.random.default_rng(seed)
    detected = rng.poisson(expected_electrons)
    if camera.detector_gain_x is not None:
        detected = detected * camera.detector_gain_x
    charge = detected + camera.read_noise_e * rng.standard_normal(detected.shape)
    return camera.adc_codes(charge)
