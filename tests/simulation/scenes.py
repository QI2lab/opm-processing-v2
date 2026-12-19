"""Shared physical specimens, acquisition grids and fixed analysis apertures."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from tests.simulation.forward_model import (
    Microscope,
    emission_psf,
)
from tests.simulation.lab_scene import specimen_density


def freeze_metadata(value):
    """Protect cached physical metadata without sharing mutable lists or mappings."""
    if isinstance(value, dict):
        return MappingProxyType(
            {key: freeze_metadata(item) for key, item in value.items()}
        )
    if isinstance(value, (tuple, list)):
        return tuple(freeze_metadata(item) for item in value)
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
    return value


@dataclass(frozen=True)
class OpticalScene:
    """Known fine object and optical calibration for reconstruction comparisons."""

    kind: str
    microscope: Microscope
    axes: tuple[np.ndarray, ...]
    density: np.ndarray
    psf_axes: tuple[np.ndarray, ...]
    psf_irradiance: np.ndarray
    illumination_half_width_um: float
    features: dict

    def __post_init__(self) -> None:
        """Protect cached optical truth while allowing independent acquisition draws."""
        for array in (*self.axes, self.density, *self.psf_axes, self.psf_irradiance):
            array.setflags(write=False)

        object.__setattr__(self, "features", freeze_metadata(self.features))


def prepare_scene(
    kind: str,
    microscope: Microscope,
    *,
    parameters: dict,
) -> OpticalScene:
    """Build fine-grid points, paired lines, a hollow sphere or the MATLAB Siemens target.

    Parameters
    ----------
    kind : str
        Points, paired lines, meridian sphere or Siemens star.
    microscope : Microscope
        Explicit optical and acquisition calibration.
    parameters : dict
        Specimen extent, sampling and feature dimensions.

    Returns
    -------
    OpticalScene
        Fine-grid density, physical axes and shared optical calibration.
    """
    spacing = microscope.fine_spacing_um
    if spacing <= 0 or spacing >= microscope.pixel_size_um:
        raise ValueError("Fine grid must be positive and finer than sensor pixels")
    axes, density, features = specimen_density(kind, spacing, **parameters)
    psf_axes, psf = emission_psf(microscope, spacing)
    half_width = (
        np.ceil(axes[2][-1] / microscope.pixel_size_um) * microscope.pixel_size_um
    )
    return OpticalScene(
        kind,
        microscope,
        axes,
        density,
        psf_axes,
        psf,
        half_width,
        features,
    )


def acquisition_shape(
    scene: OpticalScene, *, include_psf: bool = False
) -> tuple[int, int, int]:
    """Cover the full optical field with shared endpoints for factors 1, 3 and 4.

    Parameters
    ----------
    scene : OpticalScene
        Specimen support and declared acquisition sampling.
    include_psf : bool
        Include the full convolution halo and half a sensor pixel around the
        object domain, including targets whose fluorescence reaches its edges.

    Returns
    -------
    tuple[int, int, int]
        Scan-YX dimensions covering the scene with aligned scan endpoints.
    """
    p = scene.microscope
    theta = np.deg2rad(p.angle_deg)
    extent = np.array([axis[-1] for axis in scene.axes])
    if include_psf:
        extent += np.array([axis[-1] for axis in scene.psf_axes])
        extent += p.pixel_size_um / 2 * np.array((np.sin(theta), np.cos(theta), 1))
    hz, hy, hx = extent
    if p.scan_endpoint_divisor < 2 or p.scan_endpoint_divisor % 2:
        raise ValueError("Scan endpoint divisor must be a positive even integer")
    half_divisor = p.scan_endpoint_divisor // 2
    scan_radius = half_divisor * int(
        np.ceil((hy + hz / np.tan(theta)) / p.scan_step_um / half_divisor)
    )
    row_radius = int(np.ceil(hz / (p.pixel_size_um * np.sin(theta))))
    col_radius = int(np.ceil(hx / p.pixel_size_um))
    return 2 * scan_radius + 1, 2 * row_radius + 1, 2 * col_radius + 1
