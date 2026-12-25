"""Shared scan axes, Cartesian sampling and specimen illumination."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from opm_processing.simulation.backend import ndimage, xp
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX
from opm_processing.simulation.lab_scene import centered_axis

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from opm_processing.simulation.lab_scene import LabScene

Profile = Literal["uniform", "edge-taper", "edge-taper-dip"]


@dataclass(frozen=True)
class OpticalPlane:
    """Oblique RX image at scan position S, in specimen µm."""

    scan_um: float
    row_um: xp.ndarray
    x_um: xp.ndarray
    photons_per_ms: xp.ndarray


def projection_step_um(requested_um: float | None = None) -> float:
    """Return the projection sweep spacing and reject incompatible scan steps."""
    step_um = 0.4
    if requested_um is not None and requested_um != step_um:
        raise ValueError(f"Projection mode requires a {step_um} µm scan step")
    return step_um


def camera_grid_center(
    shape: Sequence[int],
    pixel_size_um: float,
    scan_axis_step_um: float,
    theta_deg: float,
) -> CartesianZYX:
    """Return the recorded grid's laboratory ZYX midpoint from its first pixel in µm."""
    scan, rows, columns = shape
    center = ObliqueSRX(
        (scan - 1) * scan_axis_step_um / 2,
        (rows - 1) * pixel_size_um / 2,
        (columns - 1) * pixel_size_um / 2,
    )
    return center.to_cartesian(xp.deg2rad(theta_deg))


def cartesian_reference_grid(
    shape: Sequence[int], pixel_size_um: float, scan_step_um: float, theta_deg: float
) -> tuple[xp.ndarray, float, int]:
    """Return paired Z midpoints, the nearest camera Y center in µm and its first row."""
    pitch = pixel_size_um
    cz, cy, _ = camera_grid_center(shape, pitch, scan_step_um, theta_deg)
    half_rows = (shape[1] - 1) / 2
    y0 = round(cy / pitch - half_rows)
    center_y = (y0 + half_rows) * pitch - cy
    z_um = xp.arange(pitch / 2, 2 * cz, 2 * pitch) - cz
    return z_um, center_y, y0


def sensor_axes(config: Mapping) -> tuple[xp.ndarray, xp.ndarray]:
    """Return fine row and column coordinates relative to the sensor center."""
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    rows, columns = (
        round(size * p["pixel_size_um"] / pitch) for size in config["camera_shape_yx"]
    )
    row_um, x_um = ((xp.arange(n) - (n - 1) / 2) * pitch for n in (rows, columns))
    return row_um, x_um


def point_sensor_axes(
    config: Mapping, *, projection: bool = False
) -> tuple[xp.ndarray, xp.ndarray]:
    """Place the PSF origin at detector pixel (height // 2, width // 2).

    An even sensor needs half a bin of offset on that axis. The projection
    compresses rows by cos(θ), so apply the row offset before that compression.
    """
    rows, columns = sensor_axes(config)
    height, width = config["camera_shape_yx"]
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    if height % 2 == 0:
        scale = xp.cos(xp.deg2rad(p["angle_deg"])) if projection else 1.0
        rows -= pitch * len(rows) / (2 * height * scale)
    if width % 2 == 0:
        columns -= pitch * len(columns) / (2 * width)
    return rows, columns


def detector_coordinates(grid: ObliqueSRX, angle_deg: float) -> CartesianZYX:
    """Project the scan and detector axes to Z(row), Y(scan, row) and X."""
    return ObliqueSRX(grid.s[:, None], grid.r, grid.x).to_cartesian(
        xp.deg2rad(angle_deg)
    )


def scan_axes(scene: LabScene, config: Mapping, scan_step_um: float) -> ObliqueSRX:
    """Plan one centered sweep for all ROIs with a margin in µm at each end."""
    p = config["microscope"]
    if not p["fine_spacing_um"] < scan_step_um:
        raise ValueError("The laboratory pitch must be finer than the scan step")
    theta = xp.deg2rad(p["angle_deg"])
    row_um, x_um = sensor_axes(config)

    # Project occupied ZY positions relative to each ROI that contains them.
    k, j = xp.nonzero(scene.occupied_zy)
    z = scene.axes_zyx_um.z[k, None, None] - scene.roi_z_um[:, None]
    y = scene.axes_zyx_um.y[j, None, None] - scene.roi_y_um
    depth, height, _ = scene.roi_size_zyx_um
    inside = (xp.abs(z) <= depth / 2) & (xp.abs(y) <= height / 2)
    crossings = CartesianZYX(z, y, 0.0).to_oblique(theta).s
    # Add the margin before rounding outward to whole scan steps.
    half_scan = xp.abs(crossings[inside]).max() + p["scan_margin_um"]
    scans = centered_axis(half_scan, scan_step_um)
    return ObliqueSRX(scans, row_um, x_um)


def cartesian_psf_grid(p: Mapping, emission_nm: float) -> tuple[CartesianZYX, int]:
    """Return the Cartesian reference axes and the wide normalization field."""
    pitch = p["fine_spacing_um"]
    axes = CartesianZYX(*(centered_axis(h, pitch) for h in p["psf_half_extent_zyx_um"]))
    # MicroSim uses a focal plane extending to 64 Airy radii for collected light.
    airy_px = 0.61 * (emission_nm / 1000) / p["numerical_aperture"] / pitch
    return axes, max(len(axes[2]), int(2 * 64 * airy_px) | 1)


def sample_cartesian(
    field: xp.ndarray, origin: CartesianZYX | None, points: CartesianZYX, pitch: float
) -> xp.ndarray:
    """Interpolate in µm from field[0, 0, 0], or a centered PSF when origin is None."""
    if origin is None:
        origin = CartesianZYX(*(-(n // 2) * pitch for n in field.shape))
    coordinates = xp.broadcast_arrays(
        *((v - start) / pitch for v, start in zip(points, origin, strict=True))
    )
    return ndimage.map_coordinates(
        field, xp.stack(coordinates), order=1, mode="grid-constant", prefilter=False
    )


def illumination_profile(
    x_um: xp.ndarray, width_um: float, profile: Profile, config: Mapping
) -> xp.ndarray:
    """Return the dimensionless illumination across the full lateral field."""
    settings = config["optics"]
    if profile == "uniform":
        return xp.ones_like(x_um, dtype=xp.float32)
    edge = settings["edge_fraction"]
    x = xp.asarray(x_um) / width_um
    power = edge + (1 - edge) * xp.cos(xp.pi * xp.clip(x, -0.5, 0.5)) ** 2
    if profile == "edge-taper-dip":
        dip = xp.exp(-4 * xp.log(2) * (x / settings["dip_fwhm_fraction"]) ** 2)
        power *= 1 - settings["dip_depth"] * dip
    elif profile != "edge-taper":
        raise ValueError(f"Unknown illumination profile {profile!r}")
    return power.astype(xp.float32)


def axis_slice(axis: xp.ndarray, lower: float, upper: float) -> slice:
    """Select samples between two physical coordinates, including both endpoints."""
    return slice(
        int(axis.searchsorted(lower)), int(axis.searchsorted(upper, side="right"))
    )


def roi_illumination(
    scene: LabScene,
    roi_zyx: tuple[int, int, int],
    psf_radius_zx_um: tuple[float, float],
    config: Mapping,
    profile: Profile,
    *,
    x_limits_um: tuple[float, float] | None = None,
) -> tuple[CartesianZYX, xp.ndarray, xp.ndarray]:
    """Select the source and L(x) separately so only active Y windows need weighting."""
    z, y, x = scene.axes_zyx_um
    z_idx, y_idx, x_idx = roi_zyx
    z = z - scene.roi_z_um[z_idx]
    y = y - scene.roi_y_um[y_idx]
    x = x - scene.roi_x_um[x_idx]
    depth, _, width = scene.roi_size_zyx_um
    pitch = config["microscope"]["fine_spacing_um"]
    dz, dx = psf_radius_zx_um
    z_max = depth / 2 + dz + pitch
    if x_limits_um is None:
        x_max = width / 2 + dx + pitch
        x_limits_um = (-x_max, x_max)
    zs = axis_slice(z, -z_max, z_max)
    xs = axis_slice(x, *x_limits_um)
    volume = xp.asarray(scene.density[zs, :, xs])
    axes = CartesianZYX(z[zs], y, x[xs])
    return axes, volume, illumination_profile(axes.x, width, profile, config)


def apply_lateral_profile(
    scene: LabScene,
    roi_zyx: tuple[int, int, int],
    psf_radius_zx_um: tuple[float, float],
    config: Mapping,
    profile: Profile,
    *,
    x_limits_um: tuple[float, float] | None = None,
) -> tuple[CartesianZYX, xp.ndarray]:
    """Return the selected Cartesian ROI with its lateral illumination applied."""
    axes, density, lateral = roi_illumination(
        scene, roi_zyx, psf_radius_zx_um, config, profile, x_limits_um=x_limits_um
    )
    return axes, density * lateral


def sheet_geometry(
    y_um: xp.ndarray,
    z_um: xp.ndarray,
    scan_um: float | xp.ndarray,
    excitation_nm: float,
    config: Mapping,
) -> tuple[xp.ndarray, xp.ndarray, float]:
    """Return signed perpendicular distance, local 1/e² radius and waist in µm.

    The paraxial beam focuses in one dimension. Its 1/e² intensity radius
    grows along u, and the on-axis intensity falls as the inverse radius.
    See https://pmc.ncbi.nlm.nih.gov/articles/PMC5289883/ (Appendix A).
    """
    p = config["microscope"]
    theta = xp.deg2rad(p["angle_deg"])
    n = p["refractive_index"]
    wavelength = excitation_nm / 1000
    waist = wavelength / (xp.pi * config["optics"]["illumination_na"])
    rayleigh = xp.pi * n * waist**2 / wavelength
    y = xp.asarray(y_um) - scan_um
    u = y * xp.cos(theta) + z_um * xp.sin(theta)
    d = z_um * xp.cos(theta) - y * xp.sin(theta)
    radius = waist * xp.sqrt(1 + (u / rayleigh) ** 2)
    return d, radius, waist


def light_sheet(
    y_um: xp.ndarray,
    z_um: xp.ndarray,
    scan_um: float | xp.ndarray,
    excitation_nm: float,
    config: Mapping,
) -> xp.ndarray:
    """Evaluate the moving Gaussian sheet with its waist at (scan, 0)."""
    d, radius, waist = sheet_geometry(y_um, z_um, scan_um, excitation_nm, config)
    return (waist / radius * xp.exp(-2 * (d / radius) ** 2)).astype(xp.float32)


def excitation_zy(
    axes: CartesianZYX,
    config: Mapping,
    excitation_nm: float,
    positions: xp.ndarray,
    widefield: bool,
) -> xp.ndarray:
    """Return I(z, y) per sheet displacement or one equal-power widefield value."""
    if widefield:
        # Integrate the Gaussian across its thickness. Both beams share X.
        _, _, waist = sheet_geometry(0.0, 0.0, 0.0, excitation_nm, config)
        height = config["camera_shape_yx"][0] * config["microscope"]["pixel_size_um"]
        irradiance = waist * xp.sqrt(xp.pi / 2) / height
        return irradiance.astype(xp.float32).reshape(1, 1, 1)
    z, y, _ = axes
    return light_sheet(
        y + positions[:, None, None], z[:, None], 0.0, excitation_nm, config
    )
