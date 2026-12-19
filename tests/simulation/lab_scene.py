"""Cartesian fluorescent specimens before illumination, optics or camera sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class LabScene:
    """Relative fluorescence on a ZYX grid and known positions in micrometers.

    Each point has unit integrated mass. Sphere density is one inside the
    meridian tubes. All ROIs share the same density and laboratory origin.
    """

    axes_zyx_um: tuple[np.ndarray, ...]
    density: np.ndarray
    centers_xyz_um: np.ndarray
    roi_z_um: np.ndarray
    roi_x_um: np.ndarray
    roi_size_zx_um: tuple[float, float]


def _sphere_layout(layout, size_zx, diameter):
    """Place a sphere in each ROI, each shared strip and each four-way overlap."""
    pitch = np.asarray(size_zx) * (1 - np.asarray(layout["overlap_zx"]))
    # Even indices are ROI centers. Odd indices are overlap midpoints.
    z, x = (
        np.arange(1 - n, n) * step / 2
        for n, step in zip(layout["roi_count_zx"], pitch, strict=True)
    )
    xx, zz = np.meshgrid(x, z)
    # Offset depth-seam spheres laterally to clear both neighboring rows.
    xx[1::2] += diameter
    centers = np.column_stack((xx.ravel(), np.zeros(xx.size), zz.ravel()))
    return z[::2], x[::2], centers


def make_lab_scene(
    kind: Literal["points", "sphere", "spheres", "siemens-star", "line-pairs"],
    config: dict,
) -> LabScene:
    """Generate a single specimen on the fine Cartesian grid.

    Parameters
    ----------
    kind : str
        Distributed points, one sphere, a sphere mosaic, a Siemens star or line pairs.
    config : dict
        Physical settings from tests/fixtures/configs/simulation.json.

    Returns
    -------
    LabScene
        Unblurred density, emitter centers and the lateral and depth ROI layout.
    """
    p = config["microscope"]
    layout = config["lab_scenes"]
    spacing = p["fine_spacing_um"]
    if not 0 < spacing < min(p["pixel_size_um"], p["scan_step_um"]):
        raise ValueError(
            "The laboratory pitch must be finer than both camera and scan sampling"
        )
    rows, columns = config["camera_shape_yx"]
    depth = rows * p["pixel_size_um"] * np.sin(np.deg2rad(p["angle_deg"]))
    width = columns * p["pixel_size_um"]
    roi_z = roi_x = np.array([0.0])
    specimens = config["specimens"]
    specimen = specimens["sphere" if kind == "spheres" else kind]
    features = specimen["features"]
    extent = specimen["half_extent_zyx_um"]
    if kind == "points":
        half_y = specimen["half_extent_zyx_um"][1]
        extent = (depth / 2, half_y, width / 2)
        limit = np.asarray(extent[::-1]) - spacing
        centers = np.random.default_rng(layout["point_seed"]).uniform(
            -limit, limit, size=(layout["point_count"], 3)
        )
        features = dict(features, centers_xyz_um=centers)
    elif kind == "spheres":
        roi_z, roi_x, centers = _sphere_layout(
            layout, (depth, width), features["diameter_um"]
        )
        extent = (
            roi_z[-1] + depth / 2,
            specimen["half_extent_zyx_um"][1],
            roi_x[-1] + width / 2,
        )
        features = dict(features, centers_xyz_um=centers)

    axes, density, features = specimen_density(kind, spacing, extent, features)
    if kind == "line-pairs":
        positions = features["positions_x_um"]
        centers = np.zeros((len(positions), 3))
        centers[:, 0] = positions
    elif kind in ("sphere", "siemens-star"):
        centers = np.zeros((1, 3))
    return LabScene(axes, density, centers, roi_z, roi_x, (depth, width))


def specimen_density(kind, spacing, half_extent_zyx_um, features):
    """Build the shared ZYX specimen and its landmarks before optical simulation."""
    axes = tuple(centered_axis(extent, spacing) for extent in half_extent_zyx_um)
    if kind == "points":
        density = point_sources(axes, features["centers_xyz_um"])
    elif kind == "line-pairs":
        features = dict(features)
        density, positions = line_pairs(axes, spacing_um=spacing, **features)
        features.pop("pair_gap_um")
        features["positions_x_um"] = positions.tolist()
        features["pair_centers_x_um"] = positions.reshape(-1, 2).mean(axis=1).tolist()
    elif kind == "siemens-star":
        density = siemens_star(axes, **features)
    elif kind == "spheres":
        density = meridian_spheres(axes, **features)
    elif kind == "sphere":
        density = meridian_sphere(axes, **features)
    else:
        raise ValueError(f"Unknown specimen kind {kind!r}")
    return axes, density, features


def point_sources(axes_zyx, centers_xyz_um, photons=1.0):
    """Deposit the same integrated photon count at every specified position."""
    density = np.zeros(tuple(map(len, axes_zyx)), dtype=np.float32)
    for center in centers_xyz_um:
        deposit_point(density, axes_zyx, center, photons)
    return density


def point_reference(shape, scan_step_um):
    """Express the three fixed recovery landmarks in centered oblique voxel units."""
    from opm_processing.imageprocessing.opmpsf import centered_sensor_axes

    centers = np.array([(-1.25, -3.1, -0.55), (1.0, 2.7, 0.65), (0.6, -0.65, -0.65)])
    x, y, z = centers.T
    angle = np.deg2rad(30)
    column = x / 0.115
    row = z / (0.115 * np.sin(angle))
    scan = (y - z / np.tan(angle)) / scan_step_um
    axes = centered_sensor_axes(shape, (1, 1, 1))
    return point_sources(axes, np.column_stack((column, row, scan)), 10000), centers


def centered_axis(half_extent: float, spacing: float) -> np.ndarray:
    """Cover a physical half extent with an odd grid centered on zero.

    Parameters
    ----------
    half_extent
        Physical distance from the centered grid origin to its edge.
    spacing
        Physical voxel spacing in ZYX order, in micrometers.

    Returns
    -------
    np.ndarray
        Odd-length physical coordinate axis centered at zero.
    """
    radius = int(np.ceil(half_extent / spacing))
    return np.arange(-radius, radius + 1) * spacing


def line_pairs(
    axes_zyx: Sequence[np.ndarray],
    *,
    spacing_um: float,
    gaps_um: Sequence[float],
    pair_gap_um: float,
    length_um: float,
    diameter_um: float,
    voxel_samples: int,
    offset_x_um: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Volume-average finite Y cylinders and return their prescribed X centers.

    The integral of each line equals its physical length. Pair gaps and the
    optional common translation specify source geometry before any acquisition.
    """
    spacing = spacing_um
    gaps = np.asarray(gaps_um)
    starts = np.r_[0, np.cumsum(gaps[:-1] + pair_gap_um)]
    positions = np.column_stack((starts, starts + gaps)).ravel()
    positions += offset_x_um - (positions[0] + positions[-1]) / 2
    if not isinstance(voxel_samples, int) or voxel_samples < 1:
        raise ValueError("Specimen voxel_samples must be a positive integer")
    density = np.zeros(tuple(len(a) for a in axes_zyx), np.float32)
    z, y, x = np.meshgrid(*axes_zyx, indexing="ij", sparse=True)
    for center in positions:
        line = np.zeros_like(density)
        for dz, dy, dx in np.ndindex(voxel_samples, voxel_samples, voxel_samples):
            line += (
                (z + (dz - (voxel_samples - 1) / 2) * spacing / voxel_samples) ** 2
                + (
                    x
                    + (dx - (voxel_samples - 1) / 2) * spacing / voxel_samples
                    - center
                )
                ** 2
                <= (diameter_um / 2) ** 2
            ) & (
                np.abs(y + (dy - (voxel_samples - 1) / 2) * spacing / voxel_samples)
                <= length_um / 2
            )
        line *= length_um / (line.sum(dtype=np.float64) * spacing**3)
        density += line
    return density, positions


def meridian_sphere(
    axes_zyx: Sequence[np.ndarray],
    diameter_um: float,
    tube_diameter_um: float,
    meridians: int,
) -> np.ndarray:
    """Construct uniform fluorescent tubes around meridian great-circle arcs.

    Diameter refers to the sphere traced by the tube centerlines; the outer
    diameter includes one tube diameter. An even number of pole-to-pole arcs
    forms meridians/2 full circles. Overlapping tubes form a union, not a sum.

    Parameters
    ----------
    axes_zyx
        Cartesian ZYX physical coordinate arrays, in micrometers.
    diameter_um
        Diameter of the meridian sphere, in micrometers.
    tube_diameter_um
        Diameter of each fluorescent meridian tube, in micrometers.
    meridians
        Number of equally spaced fluorescent meridian tubes.

    Returns
    -------
    np.ndarray
        Float32 fluorescence density for the union of the meridian tubes.
    """
    if not 0 < tube_diameter_um < diameter_um:
        raise ValueError("Require 0 < tube diameter < sphere diameter")
    if not isinstance(meridians, int) or meridians < 2 or meridians % 2:
        raise ValueError("meridians must be a positive even integer of at least 2")
    z, y, x = np.meshgrid(
        *[a.astype(np.float32) for a in axes_zyx], indexing="ij", sparse=True
    )
    fluorescent = np.zeros(tuple(len(a) for a in axes_zyx), dtype=bool)
    for phi in np.arange(meridians // 2) * 2 * np.pi / meridians:
        perpendicular = -x * np.sin(phi) + y * np.cos(phi)
        in_plane = x * np.cos(phi) + y * np.sin(phi)
        distance_squared = (
            perpendicular**2 + (np.sqrt(in_plane**2 + z**2) - diameter_um / 2) ** 2
        )
        fluorescent |= distance_squared <= (tube_diameter_um / 2) ** 2
    return fluorescent.astype(np.float32)


def meridian_spheres(
    axes_zyx: Sequence[np.ndarray],
    centers_xyz_um: Sequence[Sequence[float]],
    diameter_um: float,
    tube_diameter_um: float,
    meridians: int,
) -> np.ndarray:
    """Place identical meridian spheres on one Cartesian grid in micrometers.

    Only the local coordinates change for each sphere. The full mosaic stores
    binary density, with zero outside the fluorescent tubes.
    """
    radius = (diameter_um + tube_diameter_um) / 2
    density = np.zeros(tuple(map(len, axes_zyx)), dtype=bool)
    for center in centers_xyz_um:
        region = []
        local_axes = []
        for axis, origin in zip(axes_zyx, center[::-1], strict=True):
            if origin - radius < axis[0] or origin + radius > axis[-1]:
                raise ValueError("Sphere extends beyond the laboratory grid")
            start = np.searchsorted(axis, origin - radius)
            end = np.searchsorted(axis, origin + radius, side="right")
            region.append(slice(start, end))
            local_axes.append(axis[start:end] - origin)
        sphere = meridian_sphere(local_axes, diameter_um, tube_diameter_um, meridians)
        block = density[tuple(region)]
        np.logical_or(block, sphere, out=block)
    return density


def deposit_point(
    density: np.ndarray,
    axes: Sequence[np.ndarray],
    center_xyz: Sequence[float],
    photons: float,
) -> None:
    """Deposit a point conservatively with its specified mass and centroid.

    Parameters
    ----------
    density : numpy.ndarray
        Mutable emitted-photon density on a uniform Cartesian ZYX grid.
    axes : sequence of numpy.ndarray
        Physical ZYX grid axes in micrometers.
    center_xyz : sequence of float
        Emitter position in physical XYZ micrometers.
    photons : float
        Total emitted photon mass deposited into neighboring voxels.
    """
    spacing = float(axes[0][1] - axes[0][0])
    location = [
        (c - a[0]) / spacing for c, a in zip(center_xyz[::-1], axes, strict=True)
    ]
    lower = np.floor(location).astype(int)
    fraction = np.asarray(location) - lower
    for offset in np.ndindex(2, 2, 2):
        weight = np.prod(np.where(offset, fraction, 1 - fraction))
        density[tuple(lower + offset)] += photons * weight / spacing**3


def siemens_star(
    axes_zyx: Sequence[np.ndarray],
    radius_um: float,
    thickness_um: float,
    cycles: int,
    center_radius_fraction: float,
) -> np.ndarray:
    """MATLAB's sinusoidal Siemens target as a thin fluorescent XY sheet.

    Siemens_rdnoise_plot.m uses r=256, cos(100*atan2(Y,X)), and a constant
    half-bright center of radius 30*sqrt(2) pixels. The pattern fills its square
    field, including the corners. Here r=256 fine samples at 0.05 um gives
    radius_um=12.8; the center radius retains the MATLAB ratio. Optical image
    formation and camera noise belong to the shared forward_model, not here.

    Parameters
    ----------
    axes_zyx : sequence of numpy.ndarray
        Cartesian ZYX grid axes in micrometers.
    radius_um : float
        Physical half-width used to define the target center.
    thickness_um : float
        Fluorescent sheet thickness in micrometers.
    cycles : int
        Number of angular sinusoidal cycles.
    center_radius_fraction : float
        Half-bright central disk radius divided by radius_um.

    Returns
    -------
    numpy.ndarray
        Nonnegative fluorescent-sheet density on the supplied grid.
    """
    if radius_um <= 0 or thickness_um <= 0 or cycles < 1 or int(cycles) != cycles:
        raise ValueError("Require positive radius/thickness and integer cycles")
    z, y, x = np.meshgrid(*axes_zyx, indexing="ij", sparse=True)
    pattern = 0.5 * (1 + np.cos(cycles * np.arctan2(y, x)))
    pattern = np.where(
        np.hypot(y, x) <= radius_um * center_radius_fraction, 0.5, pattern
    )
    return (pattern * (np.abs(z) < thickness_um / 2)).astype(np.float32)
