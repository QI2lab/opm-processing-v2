"""Cartesian fluorescent specimens before illumination, optics or camera sampling."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Literal

from opm_processing.simulation.backend import xp
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

Target = Literal["points", "sphere", "spheres", "siemens-star", "line-pairs"]


@dataclass(frozen=True)
class LabScene:
    """Relative fluorescence on a ZYX grid and known positions in micrometers.

    Each point has unit integrated mass. Sphere density is one inside the
    meridian tubes. All ROIs share the same density and laboratory origin.
    """

    axes_zyx_um: CartesianZYX
    density: xp.ndarray | SphereGrid
    centers_xyz_um: xp.ndarray
    roi_z_um: xp.ndarray
    roi_y_um: xp.ndarray
    roi_x_um: xp.ndarray
    roi_size_zyx_um: tuple[float, float, float]
    kind: Target

    @property
    def positions(self) -> tuple[tuple[int, int, int], ...]:
        """Return ZYX indices in acquisition order, advancing X first."""
        axes = self.roi_z_um, self.roi_y_um, self.roi_x_um
        return tuple(product(*(range(len(axis)) for axis in axes)))

    def occupied_zy(self) -> xp.ndarray:
        """Project the fluorescent support along X for planning the common scan."""
        return self.density.any(axis=2)


def _point_layout(
    layout: Mapping, width: float, height: float, theta: float, spacing: float
) -> xp.ndarray:
    """Stagger emitters across X and three regions one projected field apart."""
    count = layout["point_count"]
    i = xp.arange(count)
    x = width * ((i + 0.5) / count - 0.5)
    cosine = ObliqueSRX(0.0, 1.0, 0.0).to_cartesian(theta).y
    scan = (i % 3 - 1) * height * cosine
    # Sample the portion of each tilted row inside the Cartesian camera field.
    half = height / 2 - spacing
    lower = xp.maximum(-half, (-half - scan) / cosine)
    upper = xp.minimum(half, (half - scan) / cosine)
    row = xp.random.default_rng(layout["point_seed"]).uniform(lower, upper, size=count)
    point = ObliqueSRX(scan, row, x).to_cartesian(theta)
    return xp.column_stack((point.x, point.y, point.z))


def _sphere_layout(
    layout: Mapping, size_zyx: tuple[float, float, float], sphere: Mapping
) -> tuple[xp.ndarray, xp.ndarray, xp.ndarray, xp.ndarray]:
    """Place one sphere per interior, shared face, edge and corner of the mosaic."""
    size = xp.asarray(size_zyx)
    overlap = size * xp.asarray(layout["overlap_zyx"])
    # Even indices are ROI centers. Odd indices are shared regions.
    z, y, x = (
        xp.arange(1 - n, n) * step / 2
        for n, step in zip(layout["roi_count_zyx"], size - overlap, strict=True)
    )
    zz, yy, xx = xp.meshgrid(z, y, x, indexing="ij")
    k, j, i = xp.indices(xx.shape)
    radius = sphere["diameter_um"] / 2
    outer = radius + sphere["tube_diameter_um"] / 2
    rng = xp.random.default_rng(layout["sphere_seed"])

    # Keep shared centers in the narrow Y and Z overlaps. Move interior
    # centers outwards, leaving room for the complete meridian tubes.
    for axis, index, length, shared in (
        (zz, k, size[0], overlap[0]),
        (yy, j, size[1], overlap[1]),
    ):
        u = rng.random(xx.shape)
        axis += xp.where(
            index % 2, (u - 0.5) * shared, xp.sign(axis) * u * (length / 2 - outer)
        )

    # The X overlap is wider than a sphere. Alternate which edge it crosses
    # and stagger neighboring depth layers to keep the spheres separate.
    side = xp.where((k + j + i // 2) % 2, -1, 1)
    u = rng.random(xx.shape)
    edge = overlap[2] / 2 - u * radius
    interior = outer + u * (size[2] / 2 - overlap[2] - 3 * outer)
    xx += side * xp.where(i % 2, edge, interior)
    centers = xp.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    return z[::2], y[::2], x[::2], centers


def make_lab_scene(kind: Target, config: Mapping) -> LabScene:
    """Generate a single specimen on the fine Cartesian grid.

    Parameters
    ----------
    kind : str
        Distributed points, one sphere, a sphere mosaic, a Siemens star or line pairs.
    config : mapping
        Physical settings from ``opm_processing.simulation.load_config()``.

    Returns
    -------
    LabScene
        Unblurred density, emitter centers and the Cartesian ROI layout.
    """
    p = config["microscope"]
    layout = config["lab_scenes"]
    spacing = p["fine_spacing_um"]
    if not 0 < spacing < min(p["pixel_size_um"], p["scan_step_um"]):
        raise ValueError(
            "The laboratory pitch must be finer than both camera and scan sampling"
        )
    rows, columns = config["camera_shape_yx"]
    theta = xp.deg2rad(p["angle_deg"])
    height = rows * p["pixel_size_um"]
    depth = ObliqueSRX(0.0, height, 0.0).to_cartesian(theta).z
    width = columns * p["pixel_size_um"]
    roi_size = (depth, height, width)
    roi_z = roi_y = roi_x = xp.array([0.0])
    specimens = config["specimens"]
    specimen = specimens["sphere" if kind == "spheres" else kind]
    features = specimen["features"]
    if kind == "points":
        centers = _point_layout(layout, width, height, theta, spacing)
        extent = (depth / 2, xp.abs(centers[:, 1]).max() + spacing, width / 2)
        features = dict(features, centers_xyz_um=centers)
    elif kind == "spheres":
        roi_z, roi_y, roi_x, centers = _sphere_layout(layout, roi_size, features)
        extent = (
            roi_z[-1] + depth / 2,
            roi_y[-1] + height / 2,
            roi_x[-1] + width / 2,
        )
        features = dict(features, centers_xyz_um=centers)
    else:
        extent = specimen["half_extent_zyx_um"]

    axes, density, features = specimen_density(kind, spacing, extent, features)
    if kind == "line-pairs":
        positions = features["positions_x_um"]
        centers = xp.zeros((len(positions), 3))
        centers[:, 0] = positions
    elif kind in ("sphere", "siemens-star"):
        centers = xp.zeros((1, 3))
    return LabScene(axes, density, centers, roi_z, roi_y, roi_x, roi_size, kind)


def specimen_density(
    kind: Target,
    spacing: float,
    half_extent_zyx_um: Sequence[float],
    features: Mapping,
) -> tuple[CartesianZYX, xp.ndarray | SphereGrid, Mapping]:
    """Build the shared ZYX specimen and its landmarks before optical simulation."""
    axes = CartesianZYX(
        *(centered_axis(extent, spacing) for extent in half_extent_zyx_um)
    )
    if kind == "points":
        density = point_sources(axes, features["centers_xyz_um"])
    elif kind == "line-pairs":
        features = dict(features)
        density, positions = line_pairs(axes, spacing_um=spacing, **features)
        features.pop("pair_gap_um")
        features["positions_x_um"] = positions
    elif kind == "siemens-star":
        density = siemens_star(axes, **features)
    elif kind == "spheres":
        density = SphereGrid(axes, **features)
    elif kind == "sphere":
        density = meridian_sphere(axes, **features)
    else:
        raise ValueError(f"Unknown specimen kind {kind!r}")
    return axes, density, features


def point_sources(
    axes_zyx: Sequence[xp.ndarray],
    centers_xyz_um: Sequence[Sequence[float]],
    photons: float = 1.0,
) -> xp.ndarray:
    """Deposit the same integrated photon count at every specified position."""
    density = xp.zeros(tuple(map(len, axes_zyx)), dtype=xp.float32)
    for center in centers_xyz_um:
        deposit_point(density, axes_zyx, center, photons)
    return density


def centered_axis(half_extent: float, spacing: float) -> xp.ndarray:
    """Cover a physical half extent with an odd grid centered on zero.

    Parameters
    ----------
    half_extent
        Physical distance from the centered grid origin to its edge.
    spacing
        Physical voxel spacing in ZYX order, in micrometers.

    Returns
    -------
    xp.ndarray
        Odd-length physical coordinate axis centered at zero.
    """
    radius = int(xp.ceil(half_extent / spacing))
    return xp.arange(-radius, radius + 1) * spacing


def line_pairs(
    axes_zyx: Sequence[xp.ndarray],
    *,
    spacing_um: float,
    gaps_um: Sequence[float],
    pair_gap_um: float,
    length_um: float,
    diameter_um: float,
    voxel_samples: int,
    offset_x_um: float = 0.0,
) -> tuple[xp.ndarray, xp.ndarray]:
    """Volume-average finite Y cylinders and return their prescribed X centers.

    The integral of each line equals its physical length. Pair gaps and the
    optional common translation specify source geometry before any acquisition.
    """
    spacing = spacing_um
    gaps = xp.asarray(gaps_um)
    starts = xp.r_[0, xp.cumsum(gaps[:-1] + pair_gap_um)]
    positions = xp.column_stack((starts, starts + gaps)).ravel()
    positions += offset_x_um - (positions[0] + positions[-1]) / 2
    if not isinstance(voxel_samples, int) or voxel_samples < 1:
        raise ValueError("Specimen voxel_samples must be a positive integer")
    density = xp.zeros(tuple(len(a) for a in axes_zyx), xp.float32)
    z, y, x = xp.meshgrid(*axes_zyx, indexing="ij", sparse=True)
    for center in positions:
        line = xp.zeros_like(density)
        for dz, dy, dx in xp.ndindex(voxel_samples, voxel_samples, voxel_samples):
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
                xp.abs(y + (dy - (voxel_samples - 1) / 2) * spacing / voxel_samples)
                <= length_um / 2
            )
        line *= length_um / (line.sum(dtype=xp.float64) * spacing**3)
        density += line
    return density, positions


def meridian_sphere(
    axes_zyx: Sequence[xp.ndarray],
    diameter_um: float,
    tube_diameter_um: float,
    meridians: int,
) -> xp.ndarray:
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
    xp.ndarray
        Float32 fluorescence density for the union of the meridian tubes.
    """
    if not 0 < tube_diameter_um < diameter_um:
        raise ValueError("Require 0 < tube diameter < sphere diameter")
    if not isinstance(meridians, int) or meridians < 2 or meridians % 2:
        raise ValueError("meridians must be a positive even integer of at least 2")
    z, y, x = xp.meshgrid(
        *[a.astype(xp.float32) for a in axes_zyx], indexing="ij", sparse=True
    )
    fluorescent = xp.zeros(tuple(len(a) for a in axes_zyx), dtype=bool)
    for phi in xp.arange(meridians // 2) * 2 * xp.pi / meridians:
        perpendicular = -x * xp.sin(phi) + y * xp.cos(phi)
        in_plane = x * xp.cos(phi) + y * xp.sin(phi)
        distance_squared = (
            perpendicular**2 + (xp.sqrt(in_plane**2 + z**2) - diameter_um / 2) ** 2
        )
        fluorescent |= distance_squared <= (tube_diameter_um / 2) ** 2
    return fluorescent.astype(xp.float32)


@dataclass(frozen=True)
class SphereGrid:
    """Rasterize a requested part of the same laboratory grid at every position."""

    axes: CartesianZYX
    centers_xyz_um: xp.ndarray
    diameter_um: float
    tube_diameter_um: float
    meridians: int

    def __post_init__(self) -> None:
        """Check the global bounds before selecting partial spheres in an ROI."""
        radius = (self.diameter_um + self.tube_diameter_um) / 2
        for axis, centers in zip(self.axes, self.centers_xyz_um.T[::-1], strict=True):
            if centers.min() - radius < axis[0] or centers.max() + radius > axis[-1]:
                raise ValueError("Sphere extends beyond the laboratory grid")

    def _spheres(
        self, axes: CartesianZYX
    ) -> Iterator[tuple[tuple[slice, ...], xp.ndarray]]:
        """Intersect the meridian tubes with a Cartesian window, including partial spheres."""
        radius = (self.diameter_um + self.tube_diameter_um) / 2
        centers = self.centers_xyz_um[:, ::-1]
        bounds = [
            axis.searchsorted(c - radius)
            for axis, c in zip(axes, centers.T, strict=True)
        ]
        ends = [
            axis.searchsorted(c + radius, side="right")
            for axis, c in zip(axes, centers.T, strict=True)
        ]
        starts, stops = xp.stack(bounds, axis=1), xp.stack(ends, axis=1)
        for i in xp.flatnonzero((starts < stops).all(axis=1)).tolist():
            region = tuple(map(slice, starts[i].tolist(), stops[i].tolist()))
            local = [a[s] - c for a, s, c in zip(axes, region, centers[i], strict=True)]
            yield (
                region,
                meridian_sphere(
                    local, self.diameter_um, self.tube_diameter_um, self.meridians
                ),
            )

    def __getitem__(self, region: tuple) -> xp.ndarray:
        """Return the union of fluorescent tubes at the requested ZYX samples."""
        selected = [a[s] for a, s in zip(self.axes, region, strict=True)]
        axes = CartesianZYX(*(xp.atleast_1d(a) for a in selected))
        density = xp.zeros(tuple(map(len, axes)), dtype=bool)
        for block, sphere in self._spheres(axes):
            xp.logical_or(density[block], sphere, out=density[block])
        return density.reshape(tuple(a.size for a in selected if a.ndim))

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return the Cartesian ZYX dimensions without allocating the mosaic."""
        return tuple(map(len, self.axes))

    def any(self, axis: int) -> xp.ndarray:
        """Project occupancy along a Cartesian axis one sphere at a time."""
        shape = list(self.shape)
        del shape[axis]
        occupied = xp.zeros(shape, dtype=bool)
        for region, sphere in self._spheres(self.axes):
            destination = list(region)
            del destination[axis]
            occupied[tuple(destination)] |= sphere.any(axis=axis)
        return occupied


def meridian_spheres(
    axes_zyx: Sequence[xp.ndarray],
    centers_xyz_um: Sequence[Sequence[float]],
    diameter_um: float,
    tube_diameter_um: float,
    meridians: int,
) -> xp.ndarray:
    """Rasterize all spheres on an explicitly supplied Cartesian grid."""
    grid = SphereGrid(
        CartesianZYX(*axes_zyx),
        xp.asarray(centers_xyz_um),
        diameter_um,
        tube_diameter_um,
        meridians,
    )
    return grid[:, :, :]


def deposit_point(
    density: xp.ndarray,
    axes: Sequence[xp.ndarray],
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
    location = xp.stack(
        [(c - a[0]) / spacing for c, a in zip(center_xyz[::-1], axes, strict=True)]
    )
    lower = xp.floor(location).astype(int)
    fraction = location - lower
    for offset in xp.ndindex(2, 2, 2):
        offset = xp.asarray(offset)
        weight = xp.prod(xp.where(offset, fraction, 1 - fraction))
        density[tuple(lower + offset)] += photons * weight / spacing**3


def siemens_star(
    axes_zyx: Sequence[xp.ndarray],
    radius_um: float,
    thickness_um: float,
    cycles: int,
    center_radius_fraction: float,
) -> xp.ndarray:
    """MATLAB's sinusoidal Siemens target as a thin fluorescent XY sheet.

    Siemens_rdnoise_plot.m uses r=256, cos(100*atan2(Y,X)), and a constant
    half-bright center of radius 30*sqrt(2) pixels. The pattern fills its square
    field, including the corners. Here r=256 fine samples at 0.05 um gives
    radius_um=12.8; the center radius retains the MATLAB ratio. This function
    returns only the fluorescent density.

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
    z, y, x = xp.meshgrid(*axes_zyx, indexing="ij", sparse=True)
    pattern = 0.5 * (1 + xp.cos(cycles * xp.arctan2(y, x)))
    pattern = xp.where(
        xp.hypot(y, x) <= radius_um * center_radius_fraction, 0.5, pattern
    )
    return (pattern * (xp.abs(z) < thickness_um / 2)).astype(xp.float32)
