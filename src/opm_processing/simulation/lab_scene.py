"""Cartesian fluorescent specimens before illumination, optics or camera sampling."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import product
from typing import TYPE_CHECKING, Literal

from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    import numpy as np

Target = Literal["points", "sphere", "spheres", "siemens-star", "line-pairs"]


@dataclass(frozen=True)
class LabScene:
    """Relative fluorescence on a ZYX grid and known positions in micrometers.

    Each point has unit integrated mass. Sphere density is one inside the
    meridian tubes. All ROIs share the same density and laboratory origin.
    """

    axes_zyx_um: CartesianZYX
    density: xp.ndarray | np.ndarray | SphereGrid
    centers_xyz_um: xp.ndarray
    roi_z_um: xp.ndarray
    roi_y_um: xp.ndarray
    roi_x_um: xp.ndarray
    roi_size_zyx_um: tuple[float, float, float]
    kind: Target

    @cached_property
    def positions(self) -> tuple[tuple[int, int, int], ...]:
        """Return ZYX indices in acquisition order, advancing X first."""
        axes = self.roi_z_um, self.roi_y_um, self.roi_x_um
        return tuple(product(*(range(len(axis)) for axis in axes)))

    @cached_property
    def occupied_zy(self) -> xp.ndarray:
        """Keep the small ZY projection for scan planning across acquisitions."""
        if isinstance(self.density, SphereGrid):
            return self.density.any(axis=2)
        return xp.asarray(self.density).any(axis=2)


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


def _outer_radius_um(diameter_um: float, tube_diameter_um: float) -> float:
    """Return the sphere radius including the outer half of each meridian tube."""
    return (diameter_um + tube_diameter_um) / 2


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
    outer = _outer_radius_um(sphere["diameter_um"], sphere["tube_diameter_um"])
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


def centered_axis(half_extent: float, spacing: float) -> xp.ndarray:
    """Return an odd axis centered at zero covering ±half_extent in µm."""
    radius = int(xp.ceil(half_extent / spacing))
    return xp.arange(-radius, radius + 1) * spacing


def _scene_axes(half_extent_zyx_um: Sequence[float], spacing_um: float) -> CartesianZYX:
    """Build the specimen's ZYX axes on the isotropic laboratory grid."""
    return CartesianZYX(*(centered_axis(h, spacing_um) for h in half_extent_zyx_um))


def scene_layout(kind: Target, config: Mapping) -> Mapping:
    """Read the specimen's ROI layout without allocating its fluorescence density."""
    layout = config["lab_scenes"]
    if kind == "spheres":
        return layout
    return dict(layout, roi_count_zyx=(1, 1, 1))


def make_lab_scene(kind: Target, config: Mapping) -> LabScene:
    """Build unblurred ZYX fluorescence, XYZ landmarks and ROI positions in µm."""
    p = config["microscope"]
    layout = scene_layout(kind, config)
    spacing = p["fine_spacing_um"]
    if not 0 < spacing < p["pixel_size_um"]:
        raise ValueError("The laboratory pitch must be finer than the camera sampling")
    rows, columns = config["camera_shape_yx"]
    theta = xp.deg2rad(p["angle_deg"])
    height = rows * p["pixel_size_um"]
    depth = ObliqueSRX(0.0, height, 0.0).to_cartesian(theta).z
    width = columns * p["pixel_size_um"]
    roi_size = (depth, height, width)
    roi_z = roi_y = roi_x = xp.array([0.0])

    if kind == "points":
        centers = _point_layout(layout, width, height, theta, spacing)
        extent = (depth / 2, xp.abs(centers[:, 1]).max() + spacing, width / 2)
        axes = _scene_axes(extent, spacing)
        # The full-width point volume stays in host RAM between renders.
        density = to_host(point_sources(axes, centers))
    elif kind == "spheres":
        features = config["specimens"]["sphere"]["features"]
        roi_z, roi_y, roi_x, centers = _sphere_layout(layout, roi_size, features)
        extent = (
            roi_z[-1] + depth / 2,
            roi_y[-1] + height / 2,
            roi_x[-1] + width / 2,
        )
        axes = _scene_axes(extent, spacing)
        density = SphereGrid(axes, centers, **features)
    else:
        specimen = config["specimens"][kind]
        axes = _scene_axes(specimen["half_extent_zyx_um"], spacing)
        features = specimen["features"]
        # Fixed targets share the ROI center in Y and Z. Lines differ only in X.
        centers_x = roi_x
        if kind == "sphere":
            density = meridian_sphere(axes, **features)
        elif kind == "siemens-star":
            density = siemens_star(axes, **features)
        elif kind == "line-pairs":
            density, centers_x = line_pairs(axes, spacing_um=spacing, **features)
        else:
            raise ValueError(f"Unknown specimen kind {kind!r}")
        centers = xp.zeros((len(centers_x), 3))
        centers[:, 0] = centers_x

    return LabScene(axes, density, centers, roi_z, roi_y, roi_x, roi_size, kind)


def point_sources(
    axes_zyx: Sequence[xp.ndarray],
    centers_xyz_um: Sequence[Sequence[float]],
    mass: float = 1.0,
) -> xp.ndarray:
    """Return ZYX density with equal integrated fluorescence at each XYZ center in µm."""
    density = xp.zeros(tuple(map(len, axes_zyx)), dtype=xp.float32)
    for center in centers_xyz_um:
        deposit_point(density, axes_zyx, center, mass)
    return density


def deposit_point(
    density: xp.ndarray,
    axes: Sequence[xp.ndarray],
    center_xyz: Sequence[float],
    mass: float,
) -> None:
    """Distribute integrated fluorescence over the eight neighboring ZYX voxels.

    The weights preserve the XYZ centroid in µm and sum(density) × spacing³
    increases by the specified mass.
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
        density[tuple(lower + offset)] += mass * weight / spacing**3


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
    """Return ZYX density and X centers in µm for paired cylinders along Y.

    Each line integrates to its length. Sample each voxel at the centers of
    voxel_samples equal subdivisions along each axis.
    """
    gaps = xp.asarray(gaps_um)
    starts = xp.r_[0, xp.cumsum(gaps[:-1] + pair_gap_um)]
    positions = xp.column_stack((starts, starts + gaps)).ravel()
    positions += offset_x_um - (positions[0] + positions[-1]) / 2
    if not isinstance(voxel_samples, int) or voxel_samples < 1:
        raise ValueError("Specimen voxel_samples must be a positive integer")
    midpoints = xp.arange(voxel_samples) - (voxel_samples - 1) / 2
    offsets = midpoints * spacing_um / voxel_samples
    radius_squared = (diameter_um / 2) ** 2
    density = xp.zeros(tuple(len(a) for a in axes_zyx), xp.float32)
    z, y, x = xp.meshgrid(*axes_zyx, indexing="ij", sparse=True)
    for center in positions:
        line = xp.zeros_like(density)
        for dz, dy, dx in product(offsets, repeat=3):
            distance_squared = (z + dz) ** 2 + (x + dx - center) ** 2
            line += (distance_squared <= radius_squared) & (
                xp.abs(y + dy) <= length_um / 2
            )
        line *= length_um / (line.sum(dtype=xp.float64) * spacing_um**3)
        density += line
    return density, positions


def meridian_sphere(
    axes_zyx: Sequence[xp.ndarray],
    diameter_um: float,
    tube_diameter_um: float,
    meridians: int,
) -> xp.ndarray:
    """Return unit ZYX density inside the union of fluorescent meridian tubes.

    The tube centerlines trace a sphere of diameter_um. Each great circle
    supplies two pole-to-pole meridians. All distances are in µm.
    """
    if not 0 < tube_diameter_um < diameter_um:
        raise ValueError("Require 0 < tube diameter < sphere diameter")
    if not isinstance(meridians, int) or meridians < 2 or meridians % 2:
        raise ValueError("meridians must be a positive even integer of at least 2")
    z, y, x = xp.meshgrid(
        *[a.astype(xp.float32) for a in axes_zyx], indexing="ij", sparse=True
    )
    fluorescent = xp.zeros(tuple(map(len, axes_zyx)), dtype=bool)
    for phi in xp.arange(meridians // 2) * 2 * xp.pi / meridians:
        sine, cosine = xp.sin(phi), xp.cos(phi)
        perpendicular = -x * sine + y * cosine
        in_plane = x * cosine + y * sine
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

    @cached_property
    def _bounds_zyx_um(self) -> tuple[xp.ndarray, xp.ndarray]:
        """Lower and upper ZYX limits of each sphere, including its tube radius."""
        radius = _outer_radius_um(self.diameter_um, self.tube_diameter_um)
        centers = self.centers_xyz_um.T[::-1]
        return centers - radius, centers + radius

    def __post_init__(self) -> None:
        """Check that the laboratory grid contains every sphere."""
        for axis, low, high in zip(self.axes, *self._bounds_zyx_um, strict=True):
            if low.min() < axis[0] or high.max() > axis[-1]:
                raise ValueError("Sphere extends beyond the laboratory grid")

    def _spheres(
        self, axes: CartesianZYX
    ) -> Iterator[tuple[tuple[slice, ...], xp.ndarray]]:
        """Yield each sphere's ZYX slices and density inside the requested window."""
        starts, stops = [], []
        for axis, low, high in zip(axes, *self._bounds_zyx_um, strict=True):
            starts.append(axis.searchsorted(low))
            stops.append(axis.searchsorted(high, side="right"))
        start = xp.column_stack(starts)
        stop = xp.column_stack(stops)
        for i in xp.flatnonzero((start < stop).all(axis=1)).tolist():
            region = tuple(map(slice, start[i].tolist(), stop[i].tolist()))
            center = self.centers_xyz_um[i, ::-1]
            local = [a[s] - c for a, s, c in zip(axes, region, center, strict=True)]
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


def siemens_star(
    axes_zyx: Sequence[xp.ndarray],
    radius_um: float,
    thickness_um: float,
    cycles: int,
    center_radius_fraction: float,
) -> xp.ndarray:
    """Return a sinusoidal Siemens star in an XY slab centered at Z = 0.

    The pattern fills the square field. The half-bright center has radius
    radius_um × center_radius_fraction. Thickness and ZYX axes are in µm.
    """
    if radius_um <= 0 or thickness_um <= 0 or cycles < 1 or int(cycles) != cycles:
        raise ValueError("Require positive radius/thickness and integer cycles")
    z, y, x = xp.meshgrid(*axes_zyx, indexing="ij", sparse=True)
    pattern = 0.5 * (1 + xp.cos(cycles * xp.arctan2(y, x)))
    pattern = xp.where(
        xp.hypot(y, x) <= radius_um * center_radius_fraction, 0.5, pattern
    )
    return (pattern * (xp.abs(z) < thickness_um / 2)).astype(xp.float32)
