"""OPM image formation, point responses and the Cartesian reference microscope."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING

from opm_processing.simulation import fields
from opm_processing.simulation.backend import ndimage, signal, xp
from opm_processing.simulation.camera import Camera, bin_sensor_pixels, integrate_cells
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX
from opm_processing.simulation.lab_scene import centered_axis, point_sources
from opm_processing.simulation.scan import (
    OpticalPlane,
    apply_lateral_profile,
    cartesian_psf_grid,
    detector_coordinates,
    illumination_profile,
    light_sheet,
    point_sensor_axes,
    sample_cartesian,
    scan_axes,
    sensor_axes,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from opm_processing.simulation.lab_scene import LabScene
    from opm_processing.simulation.scan import Profile


@dataclass(frozen=True)
class CartesianPlane:
    """Cartesian YX image at depth Z in µm, or integrated over Z for a projection."""

    z_um: float | None
    y_um: xp.ndarray
    x_um: xp.ndarray
    photons_per_ms: xp.ndarray


def detection_psf(
    config: Mapping, emission_nm: float
) -> tuple[CartesianZYX, xp.ndarray]:
    """Return the untilted O1 intensity in µm⁻², normalized before cropping."""
    p = config["microscope"]
    axes, width = cartesian_psf_grid(p, emission_nm)
    o1 = fields._o1_objective(p, emission_nm, width)
    nz, ny, nx = map(len, axes)
    y0, x0 = width // 2 - ny // 2, width // 2 - nx // 2
    crop = xp.empty((nz, ny, nx), dtype=xp.float64)
    # Each Z plane is independent. pyOTF releases its six fields when zrange changes.
    with fields._uncached_fft():
        for i, z in enumerate(axes.z):
            o1.zrange = z
            plane = o1.PSFi[0]
            if i == nz // 2:
                integral = plane.sum() * p["fine_spacing_um"] ** 2
            crop[i] = plane[y0 : y0 + ny, x0 : x0 + nx]
        del o1, plane
    return axes, (crop / integral).astype(xp.float32)


def _response_axes(p: Mapping, x: xp.ndarray) -> ObliqueSRX:
    """Project the calibrated Cartesian OPM response onto the scan and row axes."""
    pitch = p["fine_spacing_um"]
    corner = CartesianZYX(x[0], x[-1], 0.0).to_oblique(xp.deg2rad(p["angle_deg"]))
    return ObliqueSRX(
        centered_axis(corner.s, pitch), centered_axis(-corner.r, pitch), x
    )


def illuminated_point(
    detection: xp.ndarray,
    y_um: float | xp.ndarray,
    z_um: float | xp.ndarray,
    scan_um: float | xp.ndarray,
    excitation_nm: float,
    config: Mapping,
) -> xp.ndarray:
    """Weight a point's detection response by the sheet intensity at its source."""
    sheet = light_sheet(y_um, z_um, scan_um, excitation_nm, config)
    return detection * sheet[..., None]


def _bin_response(
    planes: Iterable[OpticalPlane | CartesianPlane], count: int, config: Mapping
) -> xp.ndarray:
    """Integrate one plane at a time into a single camera-sized stack."""
    camera = Camera.from_config(config)
    response = xp.empty((count, *camera.shape_yx), dtype=xp.float64)
    for output, plane in zip(response, planes, strict=True):
        output[...] = bin_sensor_pixels(plane.photons_per_ms, camera)
    return response


def point_response(
    config: Mapping,
    *,
    excitation_nm: float,
    emission_nm: float,
    scan_step_um: float,
    projection: bool = False,
) -> xp.ndarray:
    """Bin the OPM response to a unit point at the Gaussian sheet waist.

    Sample h(r sin θ, s + r cos θ, x) on the detector at each scan position s.
    Projection shears and sums these illuminated planes before pixel integration.
    """
    p = config["microscope"]
    response = fields.o3_psf(config, emission_nm)
    s = _response_axes(p, response.axis_um).s
    scans = centered_axis(s[-1], scan_step_um)
    rows, columns = point_sensor_axes(config, projection=projection)
    grid = ObliqueSRX(scans, rows, columns)
    detector = detector_coordinates(grid, p["angle_deg"])

    def planes() -> Iterator[OpticalPlane]:
        """Sample the sheet-weighted response before camera integration."""
        for i, scan in enumerate(scans):
            blur = fields.sample_detector(
                response.intensity_zyx,
                None,
                detector,
                i,
                slice(None),
                p["fine_spacing_um"],
            )
            image = illuminated_point(blur, 0.0, 0.0, scan, excitation_nm, config)
            yield OpticalPlane(float(scan), rows, columns, image / response.focal_sum)

    if projection:
        image = sum_projection(planes(), p["angle_deg"])
        return _bin_response([image], 1, config)
    return _bin_response(planes(), len(scans), config)


def cartesian_point_response(
    config: Mapping, wavelength_nm: float, *, z_step_um: float, projection: bool = False
) -> xp.ndarray:
    """Bin the independent O1 point response with an XY sheet stepped along Z."""
    config = dict(config, microscope=dict(config["microscope"], angle_deg=0.0))
    axes, psf = detection_psf(config, wavelength_nm)
    pitch = config["microscope"]["fine_spacing_um"]
    y, x = point_sensor_axes(config)
    z = centered_axis(axes.z[-1], z_step_um)

    def planes() -> Iterator[CartesianPlane]:
        """Integrate the O1 intensity over the fine sensor cell area."""
        for depth in z:
            points = CartesianZYX(depth, y[:, None], x)
            blur = sample_cartesian(psf, None, points, pitch)
            image = illuminated_point(blur, 0.0, -depth, 0.0, wavelength_nm, config)
            yield CartesianPlane(float(depth), y, x, image * pitch**2)

    if projection:
        image = cartesian_projection(planes())
        return _bin_response([image], 1, config)
    return _bin_response(planes(), len(z), config)


def _point_voxels(axes: CartesianZYX, center_xyz_um: xp.ndarray) -> CartesianZYX:
    """Return the two laboratory samples bracketing the emitter on each axis."""
    return CartesianZYX(
        *(
            axis[axis.searchsorted(c, side="right") - 1 + xp.arange(2)]
            for axis, c in zip(axes, center_xyz_um[::-1], strict=True)
        )
    )


def _point_indices(
    grid: ObliqueSRX,
    support: ObliqueSRX,
    source: CartesianZYX,
    z_offset: ObliqueSRX,
    pitch: float,
) -> tuple[xp.ndarray, xp.ndarray, xp.ndarray]:
    """Select the shifted response and one interpolation cell on each side."""
    scans, rows, columns = grid
    hs, hr, hx = support
    ds = hs[1] - hs[0]
    # Increasing Z moves the crossing to smaller scan coordinates.
    s_min, s_max = source.y + z_offset.s[::-1]
    r_min, r_max = z_offset.r
    k, i = xp.nonzero(
        (rows >= r_min + hr[0] - pitch)
        & (rows <= r_max + hr[-1] + pitch)
        & (scans[:, None] >= s_min + hs[0] - ds)
        & (scans[:, None] <= s_max + hs[-1] + ds)
    )
    (j,) = xp.nonzero(
        (columns >= source.x[0] + hx[0] - pitch)
        & (columns <= source.x[1] + hx[-1] + pitch)
    )
    return k, i, j


def point_photon_rates(
    scene: LabScene,
    config: Mapping,
    scan_step_um: float,
    profile: Profile,
    nm: float,
    *,
    response: fields.O3Response,
) -> Iterator[tuple[tuple[xp.ndarray, xp.ndarray, xp.ndarray], xp.ndarray]]:
    """Yield sampled indices and photon rates for each known point.

    Sample the fixed O3 response relative to each of the emitter's
    Cartesian voxels, independently of the image convolution.
    """
    p = config["microscope"]
    support = _response_axes(p, response.axis_um)
    pitch = p["fine_spacing_um"]
    theta = xp.deg2rad(p["angle_deg"])
    grid = scan_axes(scene, config, scan_step_um)
    scale = fields.opm_photon_scale(config, response.focal_sum)

    for center in scene.centers_xyz_um:
        source = _point_voxels(scene.axes_zyx_um, center)
        z_offset = CartesianZYX(source.z, 0.0, 0.0).to_oblique(theta)
        k, i, j = _point_indices(grid, support, source, z_offset, pitch)
        # Keep this emitter's mass separate even when two points share a voxel.
        density = point_sources(source, (center,))
        lateral = illumination_profile(
            source.x, scene.roi_size_zyx_um[2], profile, config
        )
        rate = xp.zeros((len(k), len(j)), dtype=xp.float64)
        for a, b, c in xp.ndindex(2, 2, 2):
            offsets = ObliqueSRX(
                grid.s[k, None] - source.y[b] - z_offset.s[a],
                grid.r[i, None] - z_offset.r[a],
                grid.x[j] - source.x[c],
            )
            blur = fields._o3_plane(response.intensity_zyx, offsets, p)
            image = illuminated_point(
                blur, source.y[b], source.z[a], grid.s[k], nm, config
            )
            rate += density[a, b, c] * lateral[c] * image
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
    dz, dy, dx = (axis[-1] + pitch for axis in psf_axes)
    origin = CartesianZYX(
        *(a[0] + h[0] for a, h in zip((z, y, x), psf_axes, strict=True))
    )
    cols = (sensor_x >= x[0] - dx) & (sensor_x <= x[-1] + dx)
    for depth in z_um:
        rates = xp.zeros((len(sensor_y), len(sensor_x)), dtype=xp.float32)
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
            rates[xp.ix_(active, cols)] = sample_cartesian(field, origin, points, pitch)
            del field, sheet
        # Cartesian convolution volume times the fine sensor sample area.
        xp.maximum(rates, 0, out=rates)
        rates *= config["optics"]["source_rate_per_ms"] * pitch**3 * pitch**2
        yield CartesianPlane(depth, sensor_y, sensor_x, rates)


def cartesian_projection(planes: Iterable[CartesianPlane]) -> CartesianPlane:
    """Sum Cartesian photon rates along Z before camera integration."""
    planes = iter(planes)
    first = next(planes)
    rates = sum(
        (plane.photons_per_ms for plane in planes),
        start=first.photons_per_ms.astype(xp.float64),
    )
    return CartesianPlane(None, first.y_um, first.x_um, rates)


def sum_projection(planes: Iterable[OpticalPlane], angle_deg: float) -> CartesianPlane:
    """Shear a mirror sweep into a Z projection and restore the XY pixel scale.

    A row r at scan position s maps to detector row u = r + s/cos(theta).
    The lab coordinate Y = u cos(theta) is independent of the emitter depth.
    """
    planes = iter(planes)
    first = next(planes)
    height, width = first.photons_per_ms.shape
    pitch = first.row_um[1] - first.row_um[0]
    cosine = xp.cos(xp.deg2rad(angle_deg))

    # Keep the entire camera field through the intermediate optical stretch.
    rows = int(xp.ceil(height / cosine))
    summed = xp.zeros((rows, width), dtype=xp.float64)
    identity = xp.eye(2)
    for plane in chain((first,), planes):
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
    return CartesianPlane(None, first.row_um, first.x_um, rates)


def render_acquisition(
    scene: LabScene,
    config: Mapping,
    grid: ObliqueSRX,
    *,
    wavelength_nm: float,
    profile: Profile = "uniform",
    emission_nm: float | None = None,
    widefield: bool = False,
    dm_zernike_um: xp.ndarray | None = None,
    roi_zyx: tuple[int, int, int] | None = None,
) -> Iterator[tuple[tuple[int, int, int], Iterator[OpticalPlane]]]:
    """Stream one or all ROIs using one O3 transfer for the acquisition.

    Excitation and detection use wavelength_nm unless emission_nm is supplied.
    The DM acts on the conjugate pupil. Widefield and sheet illumination use
    equal incident power. Sample motion is opposite the scan coordinate.
    """
    transfer = fields.prepare_scan(
        scene,
        config,
        grid,
        wavelength_nm if emission_nm is None else emission_nm,
        widefield=widefield,
        dm_zernike_um=dm_zernike_um,
    )
    positions = scene.positions if roi_zyx is None else (roi_zyx,)
    for roi in positions:
        planes = fields.render_roi(
            scene,
            config,
            transfer,
            excitation_nm=wavelength_nm,
            profile=profile,
            roi_zyx=roi,
        )
        yield roi, planes


def render_scan(
    scene: LabScene,
    config: Mapping,
    *,
    wavelength_nm: float,
    scan_step_um: float | None = None,
    grid: ObliqueSRX | None = None,
    roi_zyx: tuple[int, int, int] = (0, 0, 0),
    **optical_settings: object,
) -> Iterator[OpticalPlane]:
    """Render one ROI with the optical settings of render_acquisition.

    Pass profile, emission_nm, widefield and dm_zernike_um as needed.
    Omit both grid and scan step for a single centered frame.
    """
    if grid is None:
        grid = (
            ObliqueSRX(xp.zeros(1), *sensor_axes(config))
            if scan_step_um is None
            else scan_axes(scene, config, scan_step_um)
        )
    acquisition = render_acquisition(
        scene,
        config,
        grid,
        wavelength_nm=wavelength_nm,
        roi_zyx=roi_zyx,
        **optical_settings,
    )
    _, planes = next(acquisition)
    yield from planes
