"""Cartesian fluorescence imaging and complex point responses through the relay."""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from fractions import Fraction
from math import prod
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from pyotf.otf import HanserPSF
from pyotf.zernike import fringe2degrees, zernike
from ryomen import Slicer

from opm_processing.simulation.backend import (
    gpu,
    irfftn,
    ndimage,
    next_fast_len,
    release_buffers,
    to_host,
    xp,
)
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX
from opm_processing.simulation.lab_scene import centered_axis
from opm_processing.simulation.scan import (
    OpticalPlane,
    axis_slice,
    cartesian_psf_grid,
    detector_coordinates,
    excitation_zy,
    roi_illumination,
    sample_cartesian,
    scan_axes,
    sensor_axes,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from opm_processing.simulation.lab_scene import LabScene
    from opm_processing.simulation.scan import Profile


@contextmanager
def _uncached_fft() -> Iterator[None]:
    """Release FFT workspaces without changing the caller's cache setting."""
    if not gpu:
        yield
        return
    plans = xp.fft.config.get_plan_cache()
    size = plans.get_size()
    plans.set_size(0)
    try:
        release_buffers()
        yield
    finally:
        plans.set_size(size)
        release_buffers()


def _pupil_size(width: int, p: Mapping) -> int:
    """Round up to conjugate grids with equal O1 and O2 image pitches."""
    multiple = Fraction(p["remote_magnification"]).limit_denominator().denominator
    return ((width + multiple - 1) // multiple) * multiple


def o1_model(
    config: Mapping, emission_nm: float, *, object_shape: tuple[int, ...] | None = None
) -> HanserPSF:
    """Build O1 on a frequency grid conjugate to O2 at equal image pitches.

    For a centered volume, include every possible object-to-image displacement
    within its field before rounding up to a conjugate grid size.
    """
    p = config["microscope"]
    if object_shape is None:
        _, width = cartesian_psf_grid(p, emission_nm)
    else:
        width = 2 * max(object_shape) - 1
    return _o1_objective(p, emission_nm, _pupil_size(width, p))


def _o1_objective(p: Mapping, emission_nm: float, size: int) -> HanserPSF:
    """Build the vectorial O1 model on the required lateral pupil grid."""
    return HanserPSF(
        wl=emission_nm / 1000,
        na=p["numerical_aperture"],
        ni=p["refractive_index"],
        res=p["fine_spacing_um"],
        size=size,
        zrange=[0.0],
        vec_corr="total",
        condition="sine",
        xp=xp,
    )


def o1_pupil(
    config: Mapping, emission_nm: float, *, object_shape: tuple[int, ...] | None = None
) -> xp.ndarray:
    """Return O1's complex pupil for an on-axis point at focus.

    The six pyOTF field components have centered (fy, fx) axes in cycles/µm,
    sampled at 1 / (size * fine_spacing_um). Use `xp.abs` for relative
    amplitude and `xp.angle` for phase in radians wherever the field is nonzero.
    """
    return _focal_pupil(o1_model(config, emission_nm, object_shape=object_shape))


def _focal_pupil(o1: HanserPSF) -> xp.ndarray:
    """Keep the O1 ray coordinates for the DM, releasing the cached focal field."""
    with _uncached_fft():
        pupil = o1.OTFa[:, 0]
        del o1.PSFa, o1.OTFa
        return pupil


@dataclass(frozen=True)
class O2Pupil:
    """O2 objective and its six complex pupil components in pyOTF order."""

    o2: HanserPSF
    channels: xp.ndarray


def dm_coefficients(amplitudes_um: Mapping[str, float]) -> xp.ndarray:
    """Build the opm-v2 mirror vector from named wavefront amplitudes in µm RMS.

    For example, `dm_coefficients({"3rd Spherical": 0.1})` sets 100 nm RMS
    of third-order spherical aberration and leaves all other modes at zero.
    """
    from opm_v2.hardware.AOMirror import ZERNIKE_MODE_NAMES

    coefficients = xp.zeros(len(ZERNIKE_MODE_NAMES), dtype=xp.float32)
    for name, amplitude in amplitudes_um.items():
        coefficients[ZERNIKE_MODE_NAMES.index(name)] = amplitude
    return coefficients


def _dm_phase(o1: HanserPSF, coefficients: xp.ndarray) -> xp.ndarray | None:
    """Return the conjugate mirror's phase factor for WaveKit coefficients in µm RMS."""
    weights = xp.asarray(coefficients)
    (active,) = xp.nonzero(weights)
    if not active.size:
        return None
    # The pupil radius and ray coordinates scale together in the relay to the DM.
    if not hasattr(o1, "_kr"):
        o1._gen_kr()
    rho = o1._kr * o1.wl / o1.na
    # Array slot 0 is WaveKit mode 1, or Fringe mode 2 (piston omitted).
    modes = zernike(rho, o1._phi, *fringe2degrees(active + 2, xp=xp), norm=True, xp=xp)
    wavefront_um = (weights[active, None, None] * modes).sum(axis=0)
    return xp.exp(2j * xp.pi * xp.fft.fftshift(wavefront_um) / o1.wl)


def _center_pad(length: int, size: int) -> tuple[int, int]:
    """Align the FFT origin at index n // 2 for even and odd sample counts."""
    before = size // 2 - length // 2
    return before, size - length - before


def o2_pupil(
    config: Mapping,
    emission_nm: float,
    pupil_1: xp.ndarray,
    dm_zernike_um: xp.ndarray | None = None,
    *,
    o1: HanserPSF | None = None,
    image_pitch_um: float | None = None,
) -> O2Pupil:
    """Relay the complex O1 pupil through the conjugate phase mirror to O2.

    Use `dm_coefficients` to supply named opm-v2 modes in µm RMS of wavefront.
    The diagnostic uses equal physical pitches. The OPM detector uses a remote
    pitch magnified by M, so each pupil bin maps directly to its conjugate.
    """
    p = config["microscope"]
    n = pupil_1.shape[-1]
    pitch = p["fine_spacing_um"] if image_pitch_um is None else image_pitch_um
    size = round(n * p["fine_spacing_um"] * p["remote_magnification"] / pitch)
    if dm_zernike_um is not None:
        phase = _dm_phase(o1 or _o1_objective(p, emission_nm, n), dm_zernike_um)
        if phase is not None:
            pupil_1 = pupil_1 * phase
    o2 = HanserPSF(
        wl=emission_nm / 1000,
        na=p["o2_na"],
        ni=p["o2_refractive_index"],
        res=pitch,
        size=size,
        zrange=[0.0],
        vec_corr="none",
        condition="none",
        xp=xp,
    )
    o2._gen_kr()
    if size != n:
        pad = _center_pad(n, size)
        pupil_1 = xp.pad(pupil_1, ((0, 0), pad, pad))
    channels = xp.fft.ifftshift(pupil_1, axes=(-2, -1))
    channels *= o2._gen_pupil()
    return O2Pupil(o2, channels)


def _propagate_channels(
    objective: HanserPSF, channels: xp.ndarray, z_um: float | xp.ndarray
) -> Iterator[HanserPSF]:
    """Propagate each complex pupil with the vectorial corrections already in O1."""
    model = copy(objective)
    model.vec_corr = model.condition = "none"
    model.zrange = z_um
    for channel in channels:
        with _uncached_fft():
            model.apply_pupil(channel)
            yield model


def cartesian_field(remote: O2Pupil, z_2_um: float | xp.ndarray) -> xp.ndarray:
    """Return complex (channel, Z2, Y2, X2) samples at the requested remote depths.

    The centered X2 and Y2 axes both have pitch `remote.o2.res` in µm.
    """
    fields = _propagate_channels(remote.o2, remote.channels, z_2_um)
    return xp.stack([field.PSFa[0] for field in fields])


def cartesian_psf(
    objective: HanserPSF, channels: xp.ndarray, z_um: xp.ndarray
) -> xp.ndarray:
    """Reconstruct the ZYX intensity PSF from complex pupils in pyOTF order.

    Use evenly spaced depths in µm. For O1, apply `xp.fft.ifftshift` to
    `o1_pupil` along the last two axes. O2's `channels` are already ordered.
    O1 has already applied the vectorial and sine-condition factors. Propagate
    each component through the complete Z range and add its intensity.
    """
    intensity = xp.zeros((len(z_um), objective.size, objective.size), dtype=xp.float64)
    for field in _propagate_channels(objective, channels, z_um):
        intensity += field.PSFi
        del field.PSFa, field.PSFi
    return intensity


def cartesian_otf(objective: HanserPSF, channels: xp.ndarray) -> np.ndarray:
    """Return the diagnostic O1 or O2 volume's full 3D transfer in host memory."""
    n = objective.size
    z_um = (xp.arange(n) - n // 2) * objective.res
    # The diagnostic retains the full cubic field at the same pitch for O1 and O2.
    psf = np.empty((n, n, n), dtype=np.float32)
    for start in range(0, n, 50):
        planes = slice(start, start + 50)
        psf[planes] = to_host(
            cartesian_psf(objective, channels, z_um[planes]).astype(xp.float32)
        )
    with _uncached_fft():
        return to_host(xp.fft.rfftn(xp.fft.ifftshift(xp.asarray(psf))))


def _remote_spectrum(spectrum: xp.ndarray, size: int) -> xp.ndarray:
    """Place O1 bins at their conjugate O2 frequencies, preserving DC.

    The real FFT stores both frequency signs in Z and Y and only the
    nonnegative half in X. On expansion, an even grid's Nyquist sample
    is shared equally between the two now-distinct signed frequencies.
    """
    n = spectrum.shape[0]
    spectrum = xp.fft.fftshift(spectrum, axes=(0, 1))
    if n % 2 == 0:
        spectrum[0] *= 0.5
        spectrum[:, 0] *= 0.5
        spectrum[:, :, -1] *= 0.5
        spectrum = xp.pad(spectrum, ((0, 1), (0, 1), (0, 0)), mode="wrap")
    # Negative bins index from the end in FFT order. Fill the destination
    # directly to avoid shifting a second copy of the entire remote grid.
    bins = xp.arange(-(n // 2), n // 2 + 1)
    remote = xp.zeros((size, size, size // 2 + 1), dtype=spectrum.dtype)
    remote[bins[:, None], bins, : spectrum.shape[-1]] = spectrum
    return remote


def cartesian_image(
    fluorescence: np.ndarray | xp.ndarray, o1: HanserPSF, otf: np.ndarray
) -> np.ndarray:
    """Image centered ZYX fluorescence through a single 3D intensity OTF.

    Build `o1` with the fluorescence shape and use `cartesian_otf` for the
    selected objective. The O2 transfer already includes O1 and the mirror.
    Apply it directly to the original object's spectrum on the conjugate
    frequency grid.

    Return the padded intensity in host RAM in relative units, centered at n // 2.
    The original field spans its input dimensions scaled by n / o1.size.
    """
    return _image_from_spectrum(_object_spectrum(fluorescence, o1.size), otf)


def _object_spectrum(fluorescence: np.ndarray | xp.ndarray, size: int) -> xp.ndarray:
    """Transform the entire excited volume on the centered O1 grid."""
    pad = [_center_pad(length, size) for length in fluorescence.shape]
    source = xp.fft.ifftshift(xp.pad(xp.asarray(fluorescence), pad))
    del fluorescence
    with _uncached_fft():
        spectrum = xp.fft.rfftn(source)
        del source
    return spectrum


def _image_from_spectrum(
    spectrum: xp.ndarray, otf: np.ndarray, shape: tuple[int, ...] | None = None
) -> np.ndarray:
    """Form one Cartesian image, optionally retaining just the specimen field."""
    size = spectrum.shape[0]
    n = otf.shape[0]
    if n != size:
        spectrum = _remote_spectrum(spectrum, n)
        release_buffers()
    spectrum *= xp.asarray(otf)
    with _uncached_fft():
        image = irfftn(spectrum, s=(n, n, n), overwrite_x=True)
        del spectrum
        image = xp.fft.fftshift(image)
        if shape is not None:
            radii = (round((length // 2) * n / size) for length in shape)
            image = image[tuple(slice(n // 2 - r, n // 2 + r + 1) for r in radii)]
        image = to_host(image)
    return image


def relay_scan(
    scene: LabScene,
    config: Mapping,
    *,
    excitation_nm: float,
    emission_nm: float,
    scan_step_um: float | None = None,
    widefield: bool = False,
    dm_zernike_um: xp.ndarray | None = None,
    include_o1: bool = False,
) -> Iterator[tuple[float, np.ndarray | None, np.ndarray]]:
    """Yield sample Y displacement in µm, optional O1 detector YX and O2 remote ZYX.

    Use the centered light sheet or pass a step to move the specimen through it.
    Widefield spreads the sheet's power uniformly over the field at zero displacement.

    The complex O1 pupil is relayed through the DM to O2. The resulting
    intensity OTF acts once on the 3D fluorescence spectrum. O2 retains the
    magnified volume at the original grid pitch. The optional O1 detector
    records irradiance at Z1 = 0 from the same excited volume.
    """
    shape = scene.density.shape
    # The optical transfer stays fixed as the sample moves.
    o1 = o1_model(config, emission_nm, object_shape=shape)
    pupil = _focal_pupil(o1)
    size = o1.size
    if include_o1:
        otf_1 = cartesian_otf(o1, xp.fft.ifftshift(pupil, axes=(-2, -1)))
        focal_shape = (1, *shape[1:])
    remote = o2_pupil(config, emission_nm, pupil, dm_zernike_um, o1=o1)
    del pupil, o1
    otf_2 = cartesian_otf(remote.o2, remote.channels)
    del remote

    positions = xp.zeros(1)
    if not widefield and scan_step_um is not None:
        positions = scan_axes(scene, config, scan_step_um).s
    irradiance = excitation_zy(
        scene.axes_zyx_um, config, excitation_nm, positions, widefield
    )
    for sample_y, sheet in zip(positions, irradiance, strict=True):
        fluorescence = xp.asarray(scene.density) * sheet[..., None]
        spectrum = to_host(_object_spectrum(fluorescence, size))
        del fluorescence
        image_1 = None
        if include_o1:
            image_1 = _image_from_spectrum(xp.array(spectrum), otf_1, focal_shape)[0]
        image_2 = _image_from_spectrum(xp.asarray(spectrum), otf_2, shape)
        del spectrum
        yield float(sample_y), image_1, image_2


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


def _o3_model(o2: HanserPSF, na: float, size: int) -> HanserPSF:
    """Model the glass-tipped AMS-AGY v1 at its focal plane (doi:10.5281/zenodo.14339989)."""
    return HanserPSF(
        wl=o2.wl,
        na=na,
        ni=_glass_index(o2.wl),
        res=o2.res,
        size=size,
        zrange=[0.0],
        vec_corr="none",
        condition="sine",
        xp=xp,
    )


def _row_frequency(model: HanserPSF, angle_deg: float) -> xp.ndarray:
    """Project pyOTF's pupil frequencies onto a tilted row, in cycles/µm."""
    theta = xp.deg2rad(angle_deg)
    return model._k[:, None] * xp.cos(theta) + model._kz * xp.sin(theta)


def _o3_transfer(o2: HanserPSF, p: Mapping) -> xp.ndarray:
    """Return O3's coherent transfer on the O2 pupil frequency grid."""
    with _uncached_fft():
        pupil = _o3_model(o2, p["o3_na"], o2.size).OTFa[0, 0]
    # Tangential frequencies are continuous across the tilted air/glass face.
    row = _row_frequency(o2, p["angle_deg"])
    indices = xp.stack(xp.broadcast_arrays(row, o2._k[None, :]))
    indices *= o2.size * o2.res
    indices += o2.size // 2
    transfer = ndimage.map_coordinates(pupil, indices, order=1)
    del pupil, indices, row
    # Only rays travelling into the glass reach O3 (Sapoznik et al., Appendix 2).
    theta = xp.deg2rad(p["angle_deg"])
    normal = o2._kz * xp.cos(theta) - o2._k[:, None] * xp.sin(theta)
    transfer *= normal > 0
    return transfer


def response_axis(p: Mapping) -> xp.ndarray:
    """Return one axis of the cubic O3 response in specimen µm."""
    return centered_axis(p["opm_response_half_extent_um"], p["fine_spacing_um"])


def _o3_plane(volume: xp.ndarray, grid: ObliqueSRX, p: Mapping) -> xp.ndarray:
    """Sample a point response in specimen coordinates on the tilted detector."""
    points = grid.to_cartesian(xp.deg2rad(p["angle_deg"]))
    return sample_cartesian(volume, None, points, p["fine_spacing_um"])


def _o3_focal_grid(axis: xp.ndarray, p: Mapping) -> ObliqueSRX:
    """Return the full tilted focal plane for normalizing the point response."""
    pitch = p["fine_spacing_um"]
    theta = xp.deg2rad(p["angle_deg"])
    half = len(axis) // 2
    half_row = min(half / xp.sin(theta), half / xp.cos(theta))
    r = centered_axis(half_row * pitch, pitch)
    return ObliqueSRX(0.0, r[:, None], axis)


class O3Response(NamedTuple):
    """O3 intensity on a cubic specimen grid and its full tilted focal-plane sum."""

    axis_um: xp.ndarray
    intensity_zyx: xp.ndarray
    focal_sum: xp.ndarray


def o3_psf(
    config: Mapping,
    emission_nm: float,
    *,
    dm_zernike_um: xp.ndarray | None = None,
) -> O3Response:
    """Propagate a point through the pupil relay and form intensity after O3."""
    p = config["microscope"]
    axis = response_axis(p)
    size = len(axis)
    o1 = _o1_objective(p, emission_nm, size)
    remote = o2_pupil(
        config,
        emission_nm,
        _focal_pupil(o1),
        dm_zernike_um,
        o1=o1,
        image_pitch_um=p["remote_magnification"] * p["fine_spacing_um"],
    )
    o2 = remote.o2
    o3_channels = remote.channels * _o3_transfer(o2, p)
    del remote
    z_um = (xp.arange(size) - size // 2) * o2.res
    psf = cartesian_psf(o2, o3_channels, z_um).astype(xp.float32)
    focus = _o3_plane(psf, _o3_focal_grid(axis, p), p)
    return O3Response(axis, psf, focus.sum(dtype=xp.float64))


def opm_photon_scale(config: Mapping, focal_sum: xp.ndarray) -> xp.ndarray:
    """Convert density to photons/ms using voxel volume and the full O3 focal sum."""
    pitch = config["microscope"]["fine_spacing_um"]
    return config["optics"]["source_rate_per_ms"] * pitch**3 / focal_sum


def _scan_layout(
    scene: LabScene,
    detector: CartesianZYX,
    pitch: float,
    response_size: int,
    widefield: bool,
) -> tuple[tuple[int, ...], int, int]:
    """Select FFT dimensions, retained X width and overlap from grid sizes.

    Use the whole field when its padded transform is no larger than one
    full-depth, quarter-width detector section. Otherwise split only X.
    """
    nz = int(xp.ceil(scene.roi_size_zyx_um[0] / pitch)) + 1
    ny = (
        len(scene.axes_zyx_um.y)
        if widefield
        else int(xp.ceil(xp.ptp(detector.y[0]) / pitch)) + 1
    )
    nx = len(detector.x)
    # Full response radius plus one cell for interpolation onto the detector.
    halo = response_size // 2 + 1
    full = tuple(
        next_fast_len(min(source + response_size - 1, field + 2 * halo))
        for source, field in zip(scene.density.shape, (nz, ny, nx), strict=True)
    )
    width = (nx + 3) // 4
    section = tuple(next_fast_len(n + 2 * halo) for n in (nz, ny, width))
    if prod(full) <= prod(section):
        return full, nx, halo
    return (*full[:2], section[2]), width, halo


def _detector_sections(
    columns: xp.ndarray, width: int, halo: int, pitch: float
) -> Iterator[tuple[slice, tuple[float, float]]]:
    """Yield disjoint detector columns and their overlapping source limits in µm."""
    # Extend the coordinate axis, never reflect the fluorescence at an edge.
    padded_width = ((len(columns) + width - 1) // width) * width
    extended = columns[0] + xp.arange(-halo, padded_width + halo) * pitch
    if width == len(columns):
        yield slice(None), (extended[0], extended[-1])
        return
    for window, _, dest in Slicer(
        extended, crop_size=(width + 2 * halo,), overlap=(halo,), pad=False
    ):
        target = slice(dest[-1].start - halo, dest[-1].stop - halo)
        yield target, (window[0], window[-1])


def _scan_windows(
    y: xp.ndarray, detector_y: xp.ndarray, margin: float, widefield: bool
) -> list[slice]:
    """Select source Y per excitation, once for the entire widefield scan."""
    if widefield:
        return [slice(0, len(y))]
    starts = y.searchsorted(detector_y[:, 0] - margin)
    stops = y.searchsorted(detector_y[:, -1] + margin, side="right")
    return list(map(slice, starts.tolist(), stops.tolist()))


def convolve_fluorescence(
    density: xp.ndarray,
    irradiance_zy: xp.ndarray,
    otf: xp.ndarray,
    shape: tuple[int, ...],
    *,
    lateral: xp.ndarray | float = 1.0,
) -> xp.ndarray:
    """Convolve density times L(x) and I(z, y) with the OPM intensity response."""
    with _uncached_fft():
        source = density * lateral
        source *= irradiance_zy[..., None]
        spectrum = xp.fft.rfftn(source, s=shape)
        del source
        spectrum *= otf
        image = irfftn(spectrum, s=shape, overwrite_x=True)
        del spectrum
    return image


def sample_detector(
    image: xp.ndarray,
    origin: CartesianZYX | None,
    detector: CartesianZYX,
    step: int,
    section: slice,
    pitch: float,
) -> xp.ndarray:
    """Sample one RX section at the tilted rows for this scan position."""
    points = CartesianZYX(
        detector.z[:, None], detector.y[step, :, None], detector.x[section]
    )
    return sample_cartesian(image, origin, points, pitch)


@dataclass(frozen=True)
class ScanTransfer:
    """Detector coordinates and intensity transfer shared by one acquisition's ROIs."""

    grid: ObliqueSRX
    widefield: bool
    detector: CartesianZYX
    pitch_um: float
    psf_origin_um: float
    fft_shape: tuple[int, ...]
    otf: xp.ndarray
    section_width: int
    halo: int
    photon_scale: xp.ndarray


def prepare_scan(
    scene: LabScene,
    config: Mapping,
    grid: ObliqueSRX,
    emission_nm: float,
    *,
    widefield: bool = False,
    dm_zernike_um: xp.ndarray | None = None,
) -> ScanTransfer:
    """Prepare the O3 intensity OTF once for a scene, detector grid and pupil."""
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    detector = detector_coordinates(grid, p["angle_deg"])
    response = o3_psf(config, emission_nm, dm_zernike_um=dm_zernike_um)
    axis = response.axis_um
    focal_sum = response.focal_sum
    shape, width, halo = _scan_layout(scene, detector, pitch, len(axis), widefield)
    with _uncached_fft():
        otf = xp.fft.rfftn(response.intensity_zyx, s=shape)
        del response
    return ScanTransfer(
        grid=grid,
        widefield=widefield,
        detector=detector,
        pitch_um=pitch,
        psf_origin_um=axis[0],
        fft_shape=shape,
        otf=otf,
        section_width=width,
        halo=halo,
        photon_scale=opm_photon_scale(config, focal_sum),
    )


def _render_section(
    transfer: ScanTransfer,
    axes: CartesianZYX,
    density: xp.ndarray,
    lateral: xp.ndarray,
    irradiance: xp.ndarray,
    windows: list[slice],
    target: slice,
) -> Iterator[xp.ndarray | None]:
    """Yield one detector section per step, reusing a single image for widefield."""
    # The first convolution sample is the sum of the source and PSF origins.
    z0 = axes.z[0] + transfer.psf_origin_um
    x0 = axes.x[0] + transfer.psf_origin_um
    for i, ys in enumerate(windows):
        if ys.start == ys.stop:
            yield None
            continue
        origin = CartesianZYX(z0, axes.y[ys.start] + transfer.psf_origin_um, x0)
        image = convolve_fluorescence(
            density[:, ys],
            irradiance[i, :, ys],
            transfer.otf,
            transfer.fft_shape,
            lateral=lateral,
        )
        steps = range(len(transfer.grid.s)) if transfer.widefield else (i,)
        for step in steps:
            section = sample_detector(
                image, origin, transfer.detector, step, target, transfer.pitch_um
            )
            if not transfer.widefield:
                del image
            yield section


def o3_scan(
    scene: LabScene,
    config: Mapping,
    *,
    excitation_nm: float,
    emission_nm: float,
    scan_step_um: float | None = None,
    grid: ObliqueSRX | None = None,
    profile: Profile = "uniform",
    roi_zyx: tuple[int, int, int] = (0, 0, 0),
    widefield: bool = False,
    dm_zernike_um: xp.ndarray | None = None,
) -> Iterator[OpticalPlane]:
    """Yield fine-grid photon rates at the tube lens detector for camera.capture_scan.

    The three objectives act coherently on each point. The resulting intensity
    OTF acts once on the illuminated specimen. The sensor axes use the specimen
    pixel pitch calibrated from the relay and tube lens magnifications.
    Both modes use equal incident power. A scan moves the sample by minus the
    scan coordinate. Omit both grid and step for a single centered frame.
    """
    if grid is None:
        grid = (
            ObliqueSRX(xp.zeros(1), *sensor_axes(config))
            if scan_step_um is None
            else scan_axes(scene, config, scan_step_um)
        )
    yield from render_roi(
        scene,
        config,
        prepare_scan(
            scene,
            config,
            grid,
            emission_nm,
            widefield=widefield,
            dm_zernike_um=dm_zernike_um,
        ),
        excitation_nm=excitation_nm,
        profile=profile,
        roi_zyx=roi_zyx,
    )


def render_roi(
    scene: LabScene,
    config: Mapping,
    transfer: ScanTransfer,
    *,
    excitation_nm: float,
    profile: Profile,
    roi_zyx: tuple[int, int, int],
) -> Iterator[OpticalPlane]:
    """Illuminate and image one ROI using the acquisition's fixed O3 transfer."""
    grid = transfer.grid
    radius = config["microscope"]["opm_response_half_extent_um"]
    columns = list(
        _detector_sections(
            grid.x, transfer.section_width, transfer.halo, transfer.pitch_um
        )
    )
    # Rasterize the union once. Adjacent sections share their overlapping sources.
    first, last = columns[0][1], columns[-1][1]
    axes, density, lateral = roi_illumination(
        scene,
        roi_zyx,
        (radius, radius),
        config,
        profile,
        x_limits_um=(first[0], last[1]),
    )
    irradiance = excitation_zy(axes, config, excitation_nm, -grid.s, transfer.widefield)
    windows = _scan_windows(
        axes.y,
        transfer.detector.y,
        transfer.halo * transfer.pitch_um,
        transfer.widefield,
    )
    sections = []
    for target, limits in columns:
        xs = axis_slice(axes.x, *limits)
        source = density[..., xs]
        if not source.size:
            continue
        samples = _render_section(
            transfer,
            axes._replace(x=axes.x[xs]),
            source,
            lateral[xs],
            irradiance,
            windows,
            target,
        )
        sections.append((target, samples))

    for position in grid.s:
        rate = xp.zeros((len(grid.r), len(grid.x)), dtype=xp.float32)
        for target, samples in sections:
            section = next(samples)
            if section is not None:
                rate[:, target] = section
        xp.maximum(rate, 0, out=rate)
        rate = rate * transfer.photon_scale
        release_buffers()
        yield OpticalPlane(float(position), grid.r, grid.x, rate)
