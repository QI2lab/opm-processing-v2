"""Gaussian light-sheet excitation and oblique or Cartesian detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from opm_processing.imageprocessing.opmpsf import create_psf_silicone_100x
from opm_processing.simulation.backend import PPoly, ndimage, signal, xp
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX
from opm_processing.simulation.lab_scene import centered_axis, point_sources

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from pyotf.otf import HanserPSF

    from opm_processing.simulation.lab_scene import LabScene

Profile = Literal["uniform", "edge-taper", "edge-taper-dip"]
Response = tuple[ObliqueSRX, xp.ndarray]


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
    """Use the same lab axes and wide focal plane for both detection models."""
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


def _oblique_axes(axes: CartesianZYX, p: Mapping) -> ObliqueSRX:
    """Return the scan, tilted row and X coordinates of the PSF grid."""
    theta = xp.deg2rad(p["angle_deg"])
    z, y, x = axes
    corner = CartesianZYX(z[0], y[-1], x).to_oblique(theta)
    pitch = p["fine_spacing_um"]
    return ObliqueSRX(
        centered_axis(corner.s, pitch), centered_axis(-corner.r, pitch), x
    )


def oblique_psf(config: Mapping, emission_nm: float) -> Response:
    """Sample the detection PSF in scan, tilted row and X at the laboratory pitch."""
    axes, psf = detection_psf(config, emission_nm)
    p = config["microscope"]
    oblique = _oblique_axes(axes, p)
    s, r, x = oblique
    samples = ObliqueSRX(s[:, None, None], r[None, :, None], x[None, None, :])
    points = samples.to_cartesian(xp.deg2rad(p["angle_deg"]))
    return oblique, _sample_cartesian(psf, axes, points, p["fine_spacing_um"])


def pupil_psf(config: Mapping, emission_nm: float) -> Response:
    """Generate the ideal oblique detection PSF directly from a clear pupil.

    Parameters
    ----------
    config : mapping
        Simulator settings for the objective, tilt and fine grid.
    emission_nm : float
        Emission wavelength in nanometers.

    Returns
    -------
    axes, psf : tuple
        Scan, tilted row and X coordinates in µm and intensity in inverse µm².
    """
    axes, model = _pupil_grid(config, emission_nm, vec_corr="total", condition="sine")
    f_row = _row_frequency(model, config["microscope"]["angle_deg"])
    pupil = model._gen_pupil()
    return axes, _propagate_pupils(axes, model, f_row, pupil[None])


def _pupil_grid(
    config: Mapping, emission_nm: float, *, vec_corr: str, condition: str
) -> tuple[ObliqueSRX, HanserPSF]:
    """Build the O1 pupil and the sampling grid for the point response."""
    from pyotf.otf import HanserPSF

    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    axes, width = _psf_grid(p, emission_nm)
    # Quadruple each sampled span while keeping the original pitch and center.
    radii = (4 * (len(axis) // 2) for axis in _oblique_axes(axes, p))
    s, r, x = (xp.arange(-n, n + 1) * pitch for n in radii)
    # Cover the PSF's full Cartesian Y extent in pyOTF's periodic field.
    # These are response offsets, independent of acquisition travel or spacing.
    theta = xp.deg2rad(p["angle_deg"])
    shift = int(xp.ceil(r[-1] * xp.abs(xp.cos(theta)) / pitch))
    width = max(width, len(x), len(s) + 2 * shift)
    model = HanserPSF(
        wl=emission_nm / 1000,
        na=p["numerical_aperture"],
        ni=dict(p["psf_parameters"])["ni"],
        res=pitch,
        size=width,
        zrange=[0.0],
        vec_corr=vec_corr,
        condition=condition,
        xp=xp,
    )
    model._gen_kr()
    return ObliqueSRX(s, r, x), model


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


def _propagate_pupils(
    axes: ObliqueSRX, model: HanserPSF, f_row: xp.ndarray, pupils: xp.ndarray
) -> xp.ndarray:
    """Add component intensities and normalize once over the wide focal plane."""
    scan, rows, x = axes
    width = model.size
    # The row phase includes defocus. The two transform axes are scan Y and X.
    crop = tuple(slice((width - n) // 2, (width + n) // 2) for n in (len(scan), len(x)))
    psf = xp.empty((len(scan), len(rows), len(x)), dtype=xp.float64)
    for i, row in enumerate(rows):
        phase = xp.exp(2j * xp.pi * row * f_row)
        plane = xp.zeros((width, width), dtype=xp.float64)
        for pupil in pupils:
            model.apply_pupil(pupil * phase)
            plane += model.PSFi[0]
        if i == len(rows) // 2:
            focal_integral = plane.sum() * model.res**2
        psf[:, i, :] = plane[crop]
    return (psf / focal_integral).astype(xp.float32)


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
    response: Response | None = None,
) -> Iterator[tuple[tuple[xp.ndarray, xp.ndarray, xp.ndarray], xp.ndarray]]:
    """Yield sampled indices and photon rates for each known point.

    Sample the fixed O3 response relative to each of the emitter's
    Cartesian voxels, independently of the image convolution.
    """
    from opm_processing.simulation.fields import relay_psf

    if response is None:
        response = relay_psf(config, nm)
    (hs, hr, hx), psf = response
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    theta = xp.deg2rad(p["angle_deg"])
    scans, rows, columns = scan_axes(scene, config, scan_step_um)
    ds = hs[1] - hs[0]
    scale = config["optics"]["source_rate_per_ms"] * pitch**3

    for center in scene.centers_xyz_um:
        z, y, x = (
            axis[axis.searchsorted(c, side="right") - 1 + xp.arange(2)]
            for axis, c in zip(scene.axes_zyx_um, center[::-1], strict=True)
        )
        # Keep this emitter's mass separate even when two points share a voxel.
        density = point_sources((z, y, x), (center,))
        lateral = illumination_profile(x, scene.roi_size_zx_um[1], profile, config)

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
            offsets = xp.broadcast_arrays(
                (scans[k, None] - y[b] - origin.s[a] - hs[0]) / ds,
                (rows[i, None] - origin.r[a] - hr[0]) / pitch,
                (columns[j] - x[c] - hx[0]) / pitch,
            )
            blur = ndimage.map_coordinates(
                psf, xp.stack(offsets), order=1, mode="grid-constant", prefilter=False
            )
            rate += density[a, b, c] * lateral[c] * sheet[:, None] * blur
        yield (k[:, None], i[:, None], j), rate * scale


def _source_blocks(
    scene: LabScene,
    roi_zx: tuple[int, int],
    psf_radius_zx_um: tuple[float, float],
    config: Mapping,
    profile: Profile,
) -> Iterator[tuple[CartesianZYX, xp.ndarray]]:
    """Keep only fluorescent regions that can contribute to this ROI.

    Split at dark X columns before convolution. Full PSF tails from neighboring
    regions add on the same plane before camera sampling.
    """
    z, y, x = scene.axes_zyx_um
    z = z - scene.roi_z_um[roi_zx[0]]
    x = x - scene.roi_x_um[roi_zx[1]]
    depth, width = scene.roi_size_zx_um
    pitch = config["microscope"]["fine_spacing_um"]
    dz, dx = psf_radius_zx_um
    z_max = depth / 2 + dz + pitch
    x_max = width / 2 + dx + pitch
    zs = slice(z.searchsorted(-z_max), z.searchsorted(z_max, side="right"))
    xs = slice(x.searchsorted(-x_max), x.searchsorted(x_max, side="right"))
    volume = scene.density[zs, :, xs]
    labels, _ = ndimage.label(volume.any(axis=(0, 1)))
    for (columns,) in ndimage.find_objects(labels):
        block = volume[:, :, columns]
        zi, yi, _ = ndimage.find_objects(block > 0, max_label=1)[0]
        axes = CartesianZYX(z[zs][zi], y[yi], x[xs][columns])
        lateral = illumination_profile(axes.x, width, profile, config)
        yield axes, block[zi, yi] * lateral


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
    """Return the full scan, tilted row and X coordinates in micrometers."""
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    row_um, x_um = _sensor_axes(config)
    psf_y = centered_axis(p["psf_half_extent_zyx_um"][1], pitch)
    half_scan = (
        scene.axes_zyx_um[1][-1]
        + psf_y[-1]
        + row_um[-1] * xp.cos(xp.deg2rad(p["angle_deg"]))
    )
    return ObliqueSRX(centered_axis(half_scan, scan_step_um), row_um, x_um)


def optical_scan(
    scene: LabScene,
    config: Mapping,
    *,
    excitation_nm: float,
    emission_nm: float,
    profile: Profile,
    scan_step_um: float,
    source_rate_per_ms: float,
    roi_zx: tuple[int, int] = (0, 0),
    response: Response | None = None,
) -> Iterator[OpticalPlane]:
    """Translate a Cartesian scene through the fixed sheet and image it through O3.

    At scan position s the specimen has moved by -s along Y. A source with
    oblique coordinates (s0, r0, x0) contributes H(s - s0, r - r0, x - x0).
    At fixed Z both excitation and detection depend on s - y, so the sum
    over each Cartesian YX layer is a convolution. Intensities add across Z.
    """
    from opm_processing.simulation.fields import relay_psf

    if response is None:
        response = relay_psf(config, emission_nm)
    (_, hr, hx), _ = response
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    theta = xp.deg2rad(p["angle_deg"])
    scans, rows, columns = scan_axes(scene, config, scan_step_um)
    rates = xp.zeros((len(scans), len(rows), len(columns)), dtype=xp.float32)
    radius = ObliqueSRX(0.0, hr[-1], hx[-1]).to_cartesian(theta)
    blocks = _source_blocks(scene, roi_zx, (radius.z, radius.x), config, profile)
    for (z, y, x), density in blocks:
        left = int(columns.searchsorted(x[0] + hx[0] - pitch))
        right = int(columns.searchsorted(x[-1] + hx[-1] + pitch, side="right"))
        layers = xp.flatnonzero(density.any(axis=(1, 2)))
        # Include every row reached by the PSF and its interpolation cells.
        origins = CartesianZYX(z, 0.0, 0.0).to_oblique(theta)
        first = rows.searchsorted(origins.r[layers] + hr[0] - pitch)
        last = rows.searchsorted(origins.r[layers] + hr[-1] + pitch, side="right")
        for k, start, stop in xp.stack((layers, first, last), axis=1).tolist():
            if start == stop:
                continue
            _image_layer(
                rates[:, start:stop, left:right],
                ObliqueSRX(scans, rows[start:stop], columns[left:right]),
                density[k],
                CartesianZYX(z[k], y, x),
                ObliqueSRX(origins.s[k], origins.r[k], 0.0),
                response,
                config,
                excitation_nm,
            )
    xp.maximum(rates, 0, out=rates)
    rates *= source_rate_per_ms * pitch**3
    for s, image in zip(scans, rates, strict=True):
        yield OpticalPlane(s, rows, columns, image)


def _image_layer(
    rates: xp.ndarray,
    grid: ObliqueSRX,
    layer: xp.ndarray,
    source: CartesianZYX,
    origin: ObliqueSRX,
    response: Response,
    config: Mapping,
    excitation_nm: float,
) -> None:
    """Add one illuminated Cartesian YX layer to the scan, in independent row strips."""
    scans, rows, columns = grid
    z, y, x = source
    (hs, hr, hx), psf = response
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    # The valid convolution uses all differences s - y and X - x.
    stride = float(scans[len(scans) // 2 + 1]) / pitch
    count = int(xp.ceil((len(scans) - 1) * stride)) + len(y)
    delta = scans[0] - y[-1] + pitch * xp.arange(count)
    sheet = light_sheet(-delta, z, 0, excitation_nm, config)
    hs_step = hs[1] - hs[0]
    matrix = xp.diag(xp.asarray([pitch / float(hs_step), 1, 1]))
    sampling = xp.diag(xp.asarray([stride, 1, 1]))
    s0 = (delta[0] - origin.s - hs[0]) / hs_step
    r0 = (rows[0] - origin.r - hr[0]) / pitch
    x0 = (columns[0] - x[-1] - hx[0]) / pitch
    # Rows are independent. Only the current strip needs a fine scan grid.
    strip_height = 32
    for start in range(0, len(rows), strip_height):
        strip = rates[:, start : start + strip_height]
        kernel = ndimage.affine_transform(
            psf,
            matrix,
            offset=(s0, r0 + start, x0),
            output_shape=(len(delta), strip.shape[1], len(columns) + len(x) - 1),
            output=xp.float32,
            order=1,
            mode="grid-constant",
        )
        kernel *= sheet[:, None, None]
        image = signal.oaconvolve(kernel, layer[:, None, :], mode="valid", axes=(0, 2))
        strip += ndimage.affine_transform(
            image,
            sampling,
            output_shape=strip.shape,
            order=1,
            mode="grid-constant",
        )


def cartesian_scan(
    scene: LabScene,
    config: Mapping,
    *,
    wavelength_nm: int,
    z_um: xp.ndarray,
    center_y_um: float = 0.0,
    profile: Profile = "uniform",
    roi_zx: tuple[int, int] = (0, 0),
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
    blocks = list(_source_blocks(scene, roi_zx, radius, config, profile))
    dz, dy = psf_axes.z[-1] + pitch, psf_axes.y[-1] + pitch
    for depth in z_um:
        mean = xp.zeros((len(sensor_y), len(sensor_x)), dtype=xp.float32)
        for (z, y, x), density in blocks:
            z = z - depth
            active = (
                (z[0] <= dz)
                & (z[-1] >= -dz)
                & (sensor_y >= y[0] - dy)
                & (sensor_y <= y[-1] + dy)
            )
            if not active.any():
                continue
            sheet = light_sheet(y[None, :], z[:, None], 0.0, wavelength_nm, config)
            field = signal.oaconvolve(density * sheet[..., None], psf, mode="full")
            axes = CartesianZYX(
                *(
                    a[0] + h[0] + pitch * xp.arange(size)
                    for a, h, size in zip((z, y, x), psf_axes, field.shape, strict=True)
                )
            )
            # grid-constant interpolates to zero just outside the PSF support.
            cols = (sensor_x >= axes.x[0] - pitch) & (sensor_x <= axes.x[-1] + pitch)
            points = CartesianZYX(0.0, sensor_y[active, None], sensor_x[cols])
            mean[xp.ix_(active, cols)] += _sample_cartesian(field, axes, points, pitch)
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
    integral = PPoly(summed[None], xp.arange(rows + 1)).antiderivative()
    rates = xp.diff(integral(edges), axis=0)
    return CartesianPlane(None, center.row_um, center.x_um, rates)


def render_scan(
    scene: LabScene,
    config: Mapping,
    *,
    wavelength_nm: int,
    profile: Profile,
    scan_step_um: float,
    roi_zx: tuple[int, int] = (0, 0),
    response: Response | None = None,
) -> tuple[OpticalPlane, ...]:
    """Render one ROI using the channel wavelength for excitation and emission."""
    return tuple(
        optical_scan(
            scene,
            config,
            excitation_nm=wavelength_nm,
            emission_nm=wavelength_nm,
            profile=profile,
            scan_step_um=scan_step_um,
            source_rate_per_ms=config["optics"]["source_rate_per_ms"],
            roi_zx=roi_zx,
            response=response,
        )
    )
