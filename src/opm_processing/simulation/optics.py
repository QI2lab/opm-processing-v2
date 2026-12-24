"""Gaussian light-sheet excitation and oblique or Cartesian detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from opm_processing.imageprocessing.opmpsf import create_psf_silicone_100x
from opm_processing.simulation.backend import ndimage, signal, xp
from opm_processing.simulation.camera import integrate_cells
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX
from opm_processing.simulation.lab_scene import centered_axis, point_sources

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from pyotf.otf import HanserPSF

    from opm_processing.simulation.lab_scene import LabScene

Profile = Literal["uniform", "edge-taper", "edge-taper-dip"]


@dataclass(frozen=True)
class OpticalPlane:
    """Oblique RX image at scan position S, in specimen µm."""

    scan_um: float
    row_um: xp.ndarray
    x_um: xp.ndarray
    photons_per_ms: xp.ndarray


@dataclass(frozen=True)
class CartesianPlane:
    """Cartesian YX image at depth Z in µm, or integrated over Z for a projection."""

    z_um: float | None
    y_um: xp.ndarray
    x_um: xp.ndarray
    photons_per_ms: xp.ndarray


def _vectorial_psf(p: Mapping, emission_nm: float, nxy: int, nz: int) -> xp.ndarray:
    """Evaluate the unit-sum vectorial PSF at the laboratory pitch."""
    pitch = p["fine_spacing_um"]
    lens = dict(p["psf_parameters"], NA=p["numerical_aperture"], sf=1, mode=1)
    psf = create_psf_silicone_100x(
        pitch,
        pitch,
        nxy,
        nz,
        emission_nm / 1000,
        p["psf_depth_um"],
        parameters={"lens": lens, "taper_sigma_px_3d": xp.inf},
    )
    return xp.asarray(psf)


def _psf_grid(p: Mapping, emission_nm: float) -> tuple[CartesianZYX, int]:
    """Return the Cartesian reference axes and the wide normalization field."""
    pitch = p["fine_spacing_um"]
    axes = CartesianZYX(*(centered_axis(h, pitch) for h in p["psf_half_extent_zyx_um"]))
    # MicroSim uses a focal plane extending to 64 Airy radii for collected light.
    airy_px = 0.61 * (emission_nm / 1000) / p["numerical_aperture"] / pitch
    return axes, max(len(axes[2]), int(2 * 64 * airy_px) | 1)


def detection_psf(
    config: Mapping, emission_nm: float
) -> tuple[CartesianZYX, xp.ndarray]:
    """Return the Cartesian PSF in inverse µm², preserving light lost outside the field."""
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    axes, width = _psf_grid(p, emission_nm)
    nxy, nz = len(axes[2]), len(axes[0])
    psf = _vectorial_psf(p, emission_nm, nxy, nz)
    reference = _vectorial_psf(p, emission_nm, width, 1)
    # The generator normalizes each volume separately. Match their on-axis values.
    center = psf[nz // 2, nxy // 2, nxy // 2]
    psf *= reference[0, width // 2, width // 2] / (center * pitch**2)
    return axes, psf.astype(xp.float32)


def _sample_cartesian(
    field: xp.ndarray, axes: CartesianZYX, points: CartesianZYX, pitch: float
) -> xp.ndarray:
    """Interpolate a Cartesian field at broadcastable Cartesian positions."""
    coordinates = xp.broadcast_arrays(
        *((v - axis[0]) / pitch for v, axis in zip(points, axes, strict=True))
    )
    return ndimage.map_coordinates(
        field, xp.stack(coordinates), order=1, mode="grid-constant", prefilter=False
    )


def _response_axes(p: Mapping) -> ObliqueSRX:
    """Project the calibrated Cartesian OPM response onto the scan and row axes."""
    pitch = p["fine_spacing_um"]
    x = centered_axis(p["opm_response_half_extent_um"], pitch)
    corner = CartesianZYX(x[0], x[-1], 0.0).to_oblique(xp.deg2rad(p["angle_deg"]))
    return ObliqueSRX(
        centered_axis(corner.s, pitch), centered_axis(-corner.r, pitch), x
    )


def _row_frequency(model: HanserPSF, angle_deg: float) -> xp.ndarray:
    """Project pyOTF's pupil frequencies onto a tilted row, in cycles/µm."""
    theta = xp.deg2rad(angle_deg)
    return model._k[:, None] * xp.cos(theta) + model._kz * xp.sin(theta)


def _glass_index(wavelength_um: float) -> float:
    """Evaluate OHARA's S-LAM2 Sellmeier dispersion at the emission wavelength."""
    # https://oharacorp.com/wp-content/uploads/2025/04/eslam02.pdf
    w2 = wavelength_um**2
    return (
        1
        + 1.77130000 * w2 / (w2 - 0.00976652444)
        + 0.195814230 * w2 / (w2 - 0.0412718628)
        + 1.19487834 * w2 / (w2 - 110.458122)
    ) ** 0.5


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
    n = dict(p["psf_parameters"])["ns"]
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


def point_photon_rates(
    scene: LabScene,
    config: Mapping,
    scan_step_um: float,
    profile: Profile,
    nm: float,
    *,
    response: tuple[xp.ndarray, xp.ndarray],
) -> Iterator[tuple[tuple[xp.ndarray, xp.ndarray, xp.ndarray], xp.ndarray]]:
    """Yield sampled indices and photon rates for each known point.

    Sample the fixed O3 response relative to each of the emitter's
    Cartesian voxels, independently of the image convolution.
    """
    from opm_processing.simulation.fields import _o3_plane

    psf, total = response
    p = config["microscope"]
    hs, hr, hx = _response_axes(p)
    pitch = p["fine_spacing_um"]
    theta = xp.deg2rad(p["angle_deg"])
    scans, rows, columns = scan_axes(scene, config, scan_step_um)
    ds = hs[1] - hs[0]
    scale = config["optics"]["source_rate_per_ms"] * pitch**3 / total

    for center in scene.centers_xyz_um:
        z, y, x = (
            axis[axis.searchsorted(c, side="right") - 1 + xp.arange(2)]
            for axis, c in zip(scene.axes_zyx_um, center[::-1], strict=True)
        )
        # Keep this emitter's mass separate even when two points share a voxel.
        density = point_sources((z, y, x), (center,))
        lateral = illumination_profile(x, scene.roi_size_zyx_um[2], profile, config)

        # Include the full shifted response and interpolation to the adjacent zero cell.
        origin = CartesianZYX(z, 0.0, 0.0).to_oblique(theta)
        s_min, s_max = y + origin.s[::-1]
        r_min, r_max = origin.r
        k, i = xp.nonzero(
            (rows >= r_min + hr[0] - pitch)
            & (rows <= r_max + hr[-1] + pitch)
            & (scans[:, None] >= s_min + hs[0] - ds)
            & (scans[:, None] <= s_max + hs[-1] + ds)
        )
        (j,) = xp.nonzero(
            (columns >= x[0] + hx[0] - pitch) & (columns <= x[1] + hx[-1] + pitch)
        )
        rate = xp.zeros((len(k), len(j)), dtype=xp.float64)
        for a, b, c in xp.ndindex(2, 2, 2):
            sheet = light_sheet(y[b] - scans[k], z[a], 0, nm, config)
            offsets = ObliqueSRX(
                scans[k, None] - y[b] - origin.s[a],
                rows[i, None] - origin.r[a],
                columns[j] - x[c],
            )
            blur = _o3_plane(psf, offsets, p)
            rate += density[a, b, c] * lateral[c] * sheet[:, None] * blur
        yield (k[:, None], i[:, None], j), rate * scale


def _illuminated_roi(
    scene: LabScene,
    roi_zyx: tuple[int, int, int],
    psf_radius_zx_um: tuple[float, float],
    config: Mapping,
    profile: Profile,
    *,
    x_limits_um: tuple[float, float] | None = None,
) -> tuple[CartesianZYX, xp.ndarray]:
    """Apply lateral illumination to one Cartesian volume, including the PSF margins."""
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
    zs = slice(z.searchsorted(-z_max), z.searchsorted(z_max, side="right"))
    lo, hi = x_limits_um
    xs = slice(x.searchsorted(lo), x.searchsorted(hi, side="right"))
    volume = scene.density[zs, :, xs]
    axes = CartesianZYX(z[zs], y, x[xs])
    return axes, volume * illumination_profile(axes.x, width, profile, config)


def _sensor_axes(config: Mapping) -> tuple[xp.ndarray, xp.ndarray]:
    """Return fine row and column coordinates relative to the sensor center."""
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    rows, columns = (
        round(size * p["pixel_size_um"] / pitch) for size in config["camera_shape_yx"]
    )
    row_um, x_um = ((xp.arange(n) - (n - 1) / 2) * pitch for n in (rows, columns))
    return row_um, x_um


def scan_axes(scene: LabScene, config: Mapping, scan_step_um: float) -> ObliqueSRX:
    """Cover the fluorescent specimen with one centered sweep shared by all ROIs."""
    p = config["microscope"]
    theta = xp.deg2rad(p["angle_deg"])
    row_um, x_um = _sensor_axes(config)

    # X does not affect where the sheet crosses a voxel. Project each occupied
    # ZY location relative to every tile center whose Cartesian field contains it.
    k, j = xp.nonzero(scene.occupied_zy())
    z = scene.axes_zyx_um.z[k, None, None] - scene.roi_z_um[:, None]
    y = scene.axes_zyx_um.y[j, None, None] - scene.roi_y_um
    depth, height, _ = scene.roi_size_zyx_um
    inside = (xp.abs(z) <= depth / 2) & (xp.abs(y) <= height / 2)
    crossings = CartesianZYX(z, y, 0.0).to_oblique(theta).s
    half_scan = xp.abs(crossings[inside]).max() + p["psf_half_extent_zyx_um"][1]
    scans = centered_axis(half_scan, scan_step_um)
    return ObliqueSRX(scans, row_um, x_um)


def cartesian_scan(
    scene: LabScene,
    config: Mapping,
    *,
    wavelength_nm: int,
    z_um: xp.ndarray,
    center_y_um: float = 0.0,
    profile: Profile = "uniform",
    roi_zyx: tuple[int, int, int] = (0, 0, 0),
) -> Iterator[CartesianPlane]:
    """Move an XY light sheet and the detection focus along the selected ROI's Z axis.

    The beam propagates along Y with its waist at Y=0. Moving the detector
    field in Y changes only the sampled coordinates, not the beam waist.
    """
    sensor_y, sensor_x = _sensor_axes(config)
    sensor_y = sensor_y + center_y_um
    config = dict(config, microscope=dict(config["microscope"], angle_deg=0.0))
    pitch = config["microscope"]["fine_spacing_um"]
    psf_axes, psf = detection_psf(config, wavelength_nm)
    radius = psf_axes.z[-1], psf_axes.x[-1]
    axes, density = _illuminated_roi(scene, roi_zyx, radius, config, profile)
    region = ndimage.find_objects(density > 0, max_label=1)[0]
    z, y, x = (a[i] for a, i in zip(axes, region, strict=True))
    density = density[region]
    dz, dy = psf_axes.z[-1] + pitch, psf_axes.y[-1] + pitch
    cols = (sensor_x >= x[0] - dy) & (sensor_x <= x[-1] + dy)
    for depth in z_um:
        mean = xp.zeros((len(sensor_y), len(sensor_x)), dtype=xp.float32)
        active = (
            (z[0] - depth <= dz)
            & (z[-1] - depth >= -dz)
            & (sensor_y >= y[0] - dy)
            & (sensor_y <= y[-1] + dy)
        )
        if active.any():
            sheet = light_sheet(
                y[None, :], z[:, None] - depth, 0.0, wavelength_nm, config
            )
            field = signal.oaconvolve(density * sheet[..., None], psf, mode="full")
            axes = CartesianZYX(
                *(
                    a[0] + h[0] + pitch * xp.arange(size)
                    for a, h, size in zip((z, y, x), psf_axes, field.shape, strict=True)
                )
            )
            points = CartesianZYX(depth, sensor_y[active, None], sensor_x[cols])
            mean[xp.ix_(active, cols)] = _sample_cartesian(field, axes, points, pitch)
        # Cartesian convolution volume times the fine sensor sample area.
        xp.maximum(mean, 0, out=mean)
        mean *= config["optics"]["source_rate_per_ms"] * pitch**3 * pitch**2
        yield CartesianPlane(depth, sensor_y, sensor_x, mean)


def sum_projection(planes: Sequence[OpticalPlane], angle_deg: float) -> CartesianPlane:
    """Shear a mirror sweep into a Z projection and restore the XY pixel scale.

    A row r at scan position s maps to detector row u = r + s/cos(theta).
    The lab coordinate Y = u cos(theta) is independent of the emitter depth.
    """
    center = planes[len(planes) // 2]
    height, width = center.photons_per_ms.shape
    pitch = center.row_um[1] - center.row_um[0]
    cosine = xp.cos(xp.deg2rad(angle_deg))

    # Keep the entire camera field through the intermediate optical stretch.
    rows = int(xp.ceil(height / cosine))
    summed = xp.zeros((rows, width), dtype=xp.float64)
    identity = xp.eye(2)
    for plane in planes:
        shift = plane.scan_um / (pitch * cosine)
        summed += ndimage.affine_transform(
            plane.photons_per_ms.astype(xp.float64, copy=False),
            identity,
            offset=((height - rows) / 2 - shift, 0),
            output_shape=summed.shape,
            order=1,
            mode="grid-constant",
        )

    # Integrate between the XY row edges so compression preserves photon counts.
    edges = (xp.arange(height + 1) - height / 2) / cosine + rows / 2
    rates = integrate_cells(summed, edges)
    return CartesianPlane(None, center.row_um, center.x_um, rates)


def render_scan(
    scene: LabScene,
    config: Mapping,
    *,
    wavelength_nm: int,
    profile: Profile,
    scan_step_um: float | None = None,
    grid: ObliqueSRX | None = None,
    roi_zyx: tuple[int, int, int] = (0, 0, 0),
) -> tuple[OpticalPlane, ...]:
    """Render one ROI on the shared acquisition grid or at the supplied scan step."""
    from opm_processing.simulation.fields import o3_scan

    return tuple(
        o3_scan(
            scene,
            config,
            excitation_nm=wavelength_nm,
            emission_nm=wavelength_nm,
            profile=profile,
            scan_step_um=scan_step_um,
            grid=grid,
            roi_zyx=roi_zyx,
        )
    )
