"""Camera-sampled pyOTF kernels for OPM and the Cartesian reference microscope."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from opm_processing.simulation import fields
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.camera import Camera, bin_sensor_pixels
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX
from opm_processing.simulation.lab_scene import centered_axis
from opm_processing.simulation.optics import (
    _response_axes,
    detection_psf,
    sum_projection,
)
from opm_processing.simulation.scan import (
    OpticalPlane,
    light_sheet,
    sample_cartesian,
    sensor_axes,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence


def camera_grid_center(
    shape: Sequence[int],
    pixel_size_um: float,
    scan_axis_step_um: float,
    theta_deg: float,
) -> np.ndarray:
    """Return the recorded grid's laboratory ZYX midpoint from its first pixel in µm."""
    scan, rows, columns = shape
    center = ObliqueSRX(
        (scan - 1) * scan_axis_step_um / 2,
        (rows - 1) * pixel_size_um / 2,
        (columns - 1) * pixel_size_um / 2,
    )
    return np.asarray(center.to_cartesian(np.deg2rad(theta_deg)))


def _detector_grid(
    config: Mapping, row_extent: float, x_extent: float
) -> tuple[Camera, xp.ndarray, xp.ndarray]:
    """Cover the optical response with an odd detector centered on the point."""
    pitch = config["microscope"]["pixel_size_um"]
    shape = tuple(len(centered_axis(h, pitch)) for h in (row_extent, x_extent))
    detector = dict(config, camera_shape_yx=shape)
    return Camera.from_config(detector), *sensor_axes(detector)


def _binned_kernel(planes: Iterable[xp.ndarray], camera: Camera) -> np.ndarray:
    """Keep the centered box enclosing the binned 0.1% contour and normalize it."""
    psf = xp.stack([bin_sensor_pixels(plane, camera) for plane in planes])
    bounds = []
    for n, indices in zip(psf.shape, xp.nonzero(psf >= 1e-3 * psf.max()), strict=True):
        center = n // 2
        radius = int(xp.abs(indices - center).max())
        bounds.append(slice(center - radius, center + radius + 1))
    psf = psf[tuple(bounds)]
    return to_host((psf / psf.sum()).astype(xp.float32))


def generate_opm_psf(
    config: Mapping,
    *,
    excitation_nm: float,
    emission_nm: float,
    scan_step_um: float,
    projection: bool = False,
) -> np.ndarray:
    """Sample the flat-mirror O3 response to a point at the light-sheet waist.

    The intensity at (s, r, x) is I_sheet(0, 0; s) times the O3 response at
    (r sin θ, s + r cos θ, x). Sample at the RLGC reconstruction spacing.
    Projection integrates the optical sweep before binning and returns one plane.
    """
    p = config["microscope"]
    s, r, x = _response_axes(p)
    camera, rows, columns = _detector_grid(config, r[-1], x[-1])
    psf, _ = fields.o3_psf(config, emission_nm, (len(x),) * 3)
    scans = centered_axis(s[-1], scan_step_um)
    sheet = light_sheet(0.0, 0.0, scans, excitation_nm, config)
    planes = (
        OpticalPlane(
            float(scan),
            rows,
            columns,
            weight * fields._o3_plane(psf, ObliqueSRX(scan, rows[:, None], columns), p),
        )
        for scan, weight in zip(scans, sheet, strict=True)
    )
    if projection:
        image = sum_projection(tuple(planes), p["angle_deg"])
        return _binned_kernel([image.photons_per_ms], camera)
    return _binned_kernel((plane.photons_per_ms for plane in planes), camera)


def generate_cartesian_psf(
    config: Mapping, wavelength_nm: float, *, z_step_um: float, projection: bool = False
) -> np.ndarray:
    """Sample the independent O1 light-sheet response on the Cartesian camera grid."""
    config = dict(config, microscope=dict(config["microscope"], angle_deg=0.0))
    axes, psf = detection_psf(config, wavelength_nm)
    camera, y, x = _detector_grid(config, axes.y[-1], axes.x[-1])
    z = centered_axis(axes.z[-1], z_step_um)
    origin = CartesianZYX(*(axis[0] for axis in axes))
    points = CartesianZYX(z[:, None, None], y[:, None], x)
    response = sample_cartesian(
        psf, origin, points, config["microscope"]["fine_spacing_um"]
    )
    response *= light_sheet(0.0, -z, 0.0, wavelength_nm, config)[:, None, None]
    if projection:
        response = response.sum(axis=0, keepdims=True, dtype=xp.float64)
    return _binned_kernel(response, camera)
