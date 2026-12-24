"""OPM image formation, point responses and the Cartesian reference microscope."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from opm_processing.imageprocessing.opmpsf import create_psf_silicone_100x
from opm_processing.simulation import fields
from opm_processing.simulation.backend import ndimage, signal, xp
from opm_processing.simulation.camera import integrate_cells
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX
from opm_processing.simulation.lab_scene import centered_axis, point_sources
from opm_processing.simulation.scan import (
    OpticalPlane,
    Profile,
    apply_lateral_profile,
    cartesian_psf_grid,
    illumination_profile,
    light_sheet,
    sample_cartesian,
    scan_axes,
    sensor_axes,
)
from opm_processing.simulation.scan import (
    sheet_geometry as sheet_geometry,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from opm_processing.simulation.lab_scene import LabScene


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


def detection_psf(
    config: Mapping, emission_nm: float
) -> tuple[CartesianZYX, xp.ndarray]:
    """Return the Cartesian PSF in inverse µm², preserving light lost outside the field."""
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    axes, width = cartesian_psf_grid(p, emission_nm)
    nxy, nz = len(axes[2]), len(axes[0])
    psf = _vectorial_psf(p, emission_nm, nxy, nz)
    reference = _vectorial_psf(p, emission_nm, width, 1)
    # The generator normalizes each volume separately. Match their on-axis values.
    center = psf[nz // 2, nxy // 2, nxy // 2]
    psf *= reference[0, width // 2, width // 2] / (center * pitch**2)
    return axes, psf.astype(xp.float32)


def _response_axes(p: Mapping) -> ObliqueSRX:
    """Project the calibrated Cartesian OPM response onto the scan and row axes."""
    pitch = p["fine_spacing_um"]
    x = centered_axis(p["opm_response_half_extent_um"], pitch)
    corner = CartesianZYX(x[0], x[-1], 0.0).to_oblique(xp.deg2rad(p["angle_deg"]))
    return ObliqueSRX(
        centered_axis(corner.s, pitch), centered_axis(-corner.r, pitch), x
    )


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
    psf, total = response
    p = config["microscope"]
    hs, hr, hx = _response_axes(p)
    pitch = p["fine_spacing_um"]
    theta = xp.deg2rad(p["angle_deg"])
    scans, rows, columns = scan_axes(scene, config, scan_step_um)
    ds = hs[1] - hs[0]
    scale = fields.opm_photon_scale(config, total)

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
            blur = fields._o3_plane(psf, offsets, p)
            rate += density[a, b, c] * lateral[c] * sheet[:, None] * blur
        yield (k[:, None], i[:, None], j), rate * scale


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
    sensor_y, sensor_x = sensor_axes(config)
    sensor_y = sensor_y + center_y_um
    config = dict(config, microscope=dict(config["microscope"], angle_deg=0.0))
    pitch = config["microscope"]["fine_spacing_um"]
    psf_axes, psf = detection_psf(config, wavelength_nm)
    radius = psf_axes.z[-1], psf_axes.x[-1]
    axes, density = apply_lateral_profile(scene, roi_zyx, radius, config, profile)
    region = ndimage.find_objects(density > 0, max_label=1)[0]
    z, y, x = (a[i] for a, i in zip(axes, region, strict=True))
    density = density[region]
    dz, dy = psf_axes.z[-1] + pitch, psf_axes.y[-1] + pitch
    origin = CartesianZYX(
        *(a[0] + h[0] for a, h in zip((z, y, x), psf_axes, strict=True))
    )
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
            points = CartesianZYX(depth, sensor_y[active, None], sensor_x[cols])
            mean[xp.ix_(active, cols)] = sample_cartesian(field, origin, points, pitch)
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
    return tuple(
        fields.o3_scan(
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
