"""Integrate oblique photon rates over sensor pixels and digitize the charge."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal, Self

from opm_processing.simulation.backend import PPoly, sparse, xp

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from opm_processing.simulation.optics import CartesianPlane
    from opm_processing.simulation.scan import OpticalPlane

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
        """Validate the camera calibration and load optional column gains once."""
        if self.electrons_per_adu <= 0 or self.read_noise_e < 0:
            raise ValueError("Require positive camera gain and nonnegative read noise")
        if not 1 <= self.bit_depth <= 16:
            raise ValueError("Camera bit depth must be between 1 and 16")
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
    """Return the overlap lengths of fine cells and sensor pixels along one axis."""
    pixels = xp.linspace(0, length, size + 1)
    # Each interval lies in exactly one fine cell and one sensor pixel.
    edges = xp.union1d(xp.arange(length + 1), pixels)
    weights = xp.diff(edges)
    cells = edges[:-1].astype(xp.int32)
    starts = xp.searchsorted(edges, pixels)
    return sparse.csr_matrix((weights, cells, starts), shape=(size, length))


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


def _expose(
    rates: xp.ndarray, camera: Camera, exposure_ms: float, rng: xp.random.Generator
) -> xp.ndarray:
    """Integrate binned photon rates for one exposure and digitize the charge."""
    if not xp.isfinite(exposure_ms) or exposure_ms <= 0:
        raise ValueError("Camera exposure must be finite and positive")
    return digitize(rates * exposure_ms, camera, seed=rng)


def capture(
    plane: SensorPlane, camera: Camera, *, exposure_ms: float, rng: xp.random.Generator
) -> xp.ndarray:
    """Bin one optical plane and expose the camera."""
    rates = bin_sensor_pixels(plane.photons_per_ms, camera)
    return _expose(rates, camera, exposure_ms, rng)


def _scan_rng(
    exposure_ms: float,
    roi_zyx: tuple[int, int, int],
    stream: tuple[int, ...],
    seed: int | None = None,
) -> xp.random.Generator:
    """Combine the acquisition, exposure in µs and ROI unless a seed is specified."""
    if seed is not None:
        return xp.random.default_rng((seed, *roi_zyx))
    return xp.random.default_rng((round(exposure_ms * 1000), *roi_zyx, *stream))


def _capture_frames(
    planes: Iterable[SensorPlane],
    camera: Camera,
    streams: Mapping[float, xp.random.Generator],
) -> Iterator[tuple[float, xp.ndarray]]:
    """Bin each plane once, then expose it with each independent noise stream."""
    for plane in planes:
        rates = bin_sensor_pixels(plane.photons_per_ms, camera)
        for ms, rng in streams.items():
            yield ms, _expose(rates, camera, ms, rng)


def capture_exposures(
    planes: Iterable[SensorPlane],
    camera: Camera,
    exposures_ms: Iterable[float],
    *,
    roi_zyx: tuple[int, int, int],
    stream: tuple[int, ...] = (),
) -> Iterator[tuple[float, xp.ndarray]]:
    """Stream camera frames in plane order for each requested exposure."""
    streams = {ms: _scan_rng(ms, roi_zyx, stream) for ms in exposures_ms}
    yield from _capture_frames(planes, camera, streams)


def capture_scan(
    planes: Iterable[SensorPlane],
    camera: Camera,
    *,
    exposure_ms: float,
    roi_zyx: tuple[int, int, int] = (0, 0, 0),
    seed: int | None = None,
    stream: tuple[int, ...] = (),
) -> xp.ndarray:
    """Digitize a complete scan with a reproducible noise stream per ROI."""
    rng = _scan_rng(exposure_ms, roi_zyx, stream, seed)
    frames = _capture_frames(planes, camera, {exposure_ms: rng})
    return xp.stack([frame for _, frame in frames])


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
    if not xp.isfinite(expected_electrons).all() or xp.any(expected_electrons < 0):
        raise ValueError("Expected photon counts must be finite and nonnegative")
    rng = xp.random.default_rng(seed)
    detected = rng.poisson(expected_electrons)
    if camera.detector_gain_x is not None:
        detected = detected * camera.detector_gain_x
    charge = detected + camera.read_noise_e * rng.standard_normal(detected.shape)
    return camera.adc_codes(charge)
