"""Cartesian fluorescence imaging and complex point responses through the relay."""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
from pyotf.otf import HanserPSF
from pyotf.utils import cart2pol, easy_fft
from pyotf.zernike import fringe2degrees, zernike

from opm_processing.simulation.backend import gpu, ndimage, to_host, xp
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX
from opm_processing.simulation.lab_scene import centered_axis
from opm_processing.simulation.optics import (
    OpticalPlane,
    _glass_index,
    _psf_grid,
    _pupil_grid,
    _row_frequency,
    _sample_cartesian,
    _sensor_axes,
    light_sheet,
    scan_axes,
    sheet_geometry,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from opm_processing.simulation.lab_scene import LabScene
    from opm_processing.simulation.optics import Response

if gpu:
    from cupyx.scipy.fft import irfftn
else:
    from scipy.fft import irfftn


def _release_buffers() -> None:
    """Release unused device and pinned transfer buffers between operations."""
    if gpu:
        xp.get_default_memory_pool().free_all_blocks()
        xp.get_default_pinned_memory_pool().free_all_blocks()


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
        _release_buffers()
        yield
    finally:
        plans.set_size(size)
        _release_buffers()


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
        _, width = _psf_grid(p, emission_nm)
    else:
        width = 2 * max(object_shape) - 1
    return _o1_objective(p, emission_nm, _pupil_size(width, p))


def _o1_objective(p: Mapping, emission_nm: float, size: int) -> HanserPSF:
    """Build the vectorial O1 model on the required lateral pupil grid."""
    return HanserPSF(
        wl=emission_nm / 1000,
        na=p["numerical_aperture"],
        ni=dict(p["psf_parameters"])["ni"],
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
    # With only z=0, OTFa is the lateral Fourier transform of the focal field.
    with _uncached_fft():
        return o1_model(config, emission_nm, object_shape=object_shape).OTFa[:, 0]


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


def _apply_dm(
    pupil: xp.ndarray, p: Mapping, emission_nm: float, coefficients: xp.ndarray | None
) -> xp.ndarray:
    """Apply WaveKit Zernike coefficients in µm RMS at the conjugate O1 pupil."""
    if coefficients is None:
        return pupil
    weights = xp.asarray(coefficients)
    (active,) = xp.nonzero(weights)
    if not active.size:
        return pupil
    # The pupil radius and ray coordinates scale together in the relay to the DM.
    k = xp.fft.fftshift(xp.fft.fftfreq(pupil.shape[-1], p["fine_spacing_um"]))
    r, theta = cart2pol(k[:, None], k[None, :], xp=xp)
    wavelength_um = emission_nm / 1000
    rho = r * wavelength_um / p["numerical_aperture"]
    # Array slot 0 is WaveKit mode 1, or Fringe mode 2 (piston omitted).
    modes = zernike(rho, theta, *fringe2degrees(active + 2, xp=xp), norm=True, xp=xp)
    wavefront_um = (weights[active, None, None] * modes).sum(axis=0)
    return pupil * xp.exp(2j * xp.pi * wavefront_um / wavelength_um)


def o2_pupil(
    config: Mapping,
    emission_nm: float,
    pupil_1: xp.ndarray,
    dm_zernike_um: xp.ndarray | None = None,
) -> O2Pupil:
    """Relay O1 through a conjugate phase mirror onto O2 at the O1 image pitch.

    Use `dm_coefficients` to supply named opm-v2 modes in µm RMS of wavefront.
    A flat mirror leaves the pupil unchanged.
    """
    p = config["microscope"]
    size = round(pupil_1.shape[-1] * p["remote_magnification"])
    return _relay_to_o2(
        p, emission_nm, pupil_1, dm_zernike_um, size=size, pitch=p["fine_spacing_um"]
    )


def _relay_to_o2(
    p: Mapping,
    emission_nm: float,
    pupil_1: xp.ndarray,
    dm_zernike_um: xp.ndarray | None,
    *,
    size: int,
    pitch: float,
) -> O2Pupil:
    """Apply the DM phase before O2's aperture, keeping zero frequency centered."""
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
    field = _apply_dm(pupil_1, p, emission_nm, dm_zernike_um)
    n = field.shape[-1]
    if o2.size != n:
        before = o2.size // 2 - n // 2
        pad = (before, o2.size - n - before)
        field = xp.pad(field, ((0, 0), pad, pad))
    o2._gen_kr()
    channels = xp.fft.ifftshift(field, axes=(-2, -1))
    channels *= o2._gen_pupil()
    return O2Pupil(o2, channels)


@dataclass(frozen=True)
class RemotePupil(O2Pupil):
    """O2 pupil with the specimen grid and objective settings for tilted imaging."""

    axes_1_um: ObliqueSRX
    magnification: float
    angle_deg: float
    o3_na: float
    o3_magnification: float


def remote_pupil(
    config: Mapping, emission_nm: float, dm_zernike_um: xp.ndarray | None = None
) -> RemotePupil:
    """Relay O1's total amplitude response through the DM to the air objective.

    For the tilted O3 renderer the grid is specified in specimen coordinates,
    so each step in the remote volume spans the magnified specimen pitch.
    """
    axes_1, o1 = _pupil_grid(config, emission_nm, vec_corr="total", condition="sine")
    p = config["microscope"]
    magnification = p["remote_magnification"]
    pupil = _relay_to_o2(
        p,
        emission_nm,
        o1.OTFa[:, 0],
        dm_zernike_um,
        size=o1.size,
        pitch=o1.res * magnification,
    )
    return RemotePupil(
        o2=pupil.o2,
        channels=pupil.channels,
        axes_1_um=axes_1,
        magnification=magnification,
        angle_deg=p["angle_deg"],
        o3_na=p["o3_na"],
        o3_magnification=p["o3_magnification"],
    )


def cartesian_field(remote: O2Pupil, z_2_um: float | xp.ndarray) -> xp.ndarray:
    """Return complex (channel, Z2, Y2, X2) samples at the requested remote depths.

    The centered X2 and Y2 axes both have pitch `remote.o2.res` in µm.
    """
    o2 = copy(remote.o2)
    o2.zrange = z_2_um
    with _uncached_fft():
        return o2._pupil_to_psf(remote.channels[:, None] * o2._calc_defocus())


def cartesian_psf(
    objective: HanserPSF, channels: xp.ndarray, z_um: xp.ndarray
) -> xp.ndarray:
    """Reconstruct the ZYX intensity PSF from complex pupils in pyOTF order.

    Use evenly spaced depths in µm. For O1, apply `xp.fft.ifftshift` to
    `o1_pupil` along the last two axes. O2's `channels` are already ordered.
    O1 has already applied the vectorial and sine-condition factors. Propagate
    each component through the complete Z range and add its intensity.
    """
    model = copy(objective)
    model.zrange = z_um
    model._gen_kr()
    defocus = model._calc_defocus()
    intensity = xp.zeros((len(z_um), model.size, model.size), dtype=xp.float64)
    for channel in channels:
        with _uncached_fft():
            model.PSFa = model._pupil_to_psf((channel * defocus)[None])
            intensity += model.PSFi
            del model.PSFa, model.PSFi
    return intensity


def _psf_volume(
    objective: HanserPSF,
    channels: xp.ndarray,
    shape: tuple[int, int, int] | None = None,
    *,
    batch: int = 50,
) -> np.ndarray:
    """Reconstruct the full isotropic intensity PSF in batches of pyOTF depths."""
    n = objective.size
    nz, ny, nx = shape or (n, n, n)
    z_um = (xp.arange(nz) - nz // 2) * objective.res
    y, x = n // 2 - ny // 2, n // 2 - nx // 2
    # pyOTF propagates square planes. Keep only the required Cartesian support.
    psf = np.empty((nz, ny, nx), dtype=np.float32)
    for start in range(0, nz, batch):
        planes = slice(start, start + batch)
        psf[planes] = to_host(
            cartesian_psf(objective, channels, z_um[planes])[
                :, y : y + ny, x : x + nx
            ].astype(xp.float32)
        )
    return psf


def _intensity_otf(psf: np.ndarray) -> np.ndarray:
    """Transform the centered intensity PSF and return the OTF in host memory."""
    psf = xp.fft.ifftshift(xp.asarray(psf))
    with _uncached_fft():
        otf = xp.fft.rfftn(psf)
        del psf
        otf = to_host(otf)
    return otf


def cartesian_otf(objective: HanserPSF, channels: xp.ndarray) -> np.ndarray:
    """Return the 3D intensity OTF of the unshifted pupil channels in real-FFT order."""
    return _intensity_otf(_psf_volume(objective, channels))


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
    pad = []
    for length in fluorescence.shape:
        before = size // 2 - length // 2
        pad.append((before, size - length - before))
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
        _release_buffers()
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


def _illumination(
    scene: LabScene,
    config: Mapping,
    excitation_nm: float,
    positions: xp.ndarray,
    widefield: bool,
) -> xp.ndarray:
    """Return the ZY excitation at each displacement, or one shared widefield value."""
    if widefield:
        # Integrate the Gaussian across its thickness. Both beams share X.
        _, _, waist = sheet_geometry(0.0, 0.0, 0.0, excitation_nm, config)
        height = config["camera_shape_yx"][0] * config["microscope"]["pixel_size_um"]
        irradiance = waist * xp.sqrt(xp.pi / 2) / height
        return irradiance.astype(xp.float32).reshape(1, 1, 1)
    z, y, _ = scene.axes_zyx_um
    return light_sheet(
        y + positions[:, None, None], z[:, None], 0.0, excitation_nm, config
    )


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
    pupil = o1_pupil(config, emission_nm, object_shape=shape)
    size = pupil.shape[-1]
    if include_o1:
        o1 = o1_model(config, emission_nm, object_shape=shape)
        otf_1 = cartesian_otf(o1, xp.fft.ifftshift(pupil, axes=(-2, -1)))
        focal_shape = (1, *shape[1:])
    remote = o2_pupil(config, emission_nm, pupil, dm_zernike_um)
    del pupil
    otf_2 = cartesian_otf(remote.o2, remote.channels)
    del remote

    positions = xp.zeros(1)
    if not widefield and scan_step_um is not None:
        positions = scan_axes(scene, config, scan_step_um).s
    illumination = _illumination(scene, config, excitation_nm, positions, widefield)
    for sample_y, sheet in zip(positions, illumination, strict=True):
        fluorescence = xp.asarray(scene.density) * sheet[..., None]
        spectrum = to_host(_object_spectrum(fluorescence, size))
        del fluorescence
        image_1 = None
        if include_o1:
            image_1 = _image_from_spectrum(xp.array(spectrum), otf_1, focal_shape)[0]
        image_2 = _image_from_spectrum(xp.asarray(spectrum), otf_2, shape)
        del spectrum
        yield float(sample_y), image_1, image_2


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


def _o3_channels(remote: O2Pupil, p: Mapping) -> xp.ndarray:
    """Apply O3's coherent transfer to the complex O2 point response."""
    o2 = remote.o2
    o3 = _o3_model(o2, p["o3_na"], o2.size)
    # Tangential frequencies are continuous across the tilted air/glass face.
    row = _row_frequency(o2, p["angle_deg"])
    frequencies = xp.stack(xp.broadcast_arrays(row, o2._k[None, :]))
    indices = o3.size // 2 + frequencies * (o3.size * o3.res)
    with _uncached_fft():
        transfer = ndimage.map_coordinates(o3.OTFa[0, 0], indices, order=1)
    # Only rays travelling into the glass reach O3 (Sapoznik et al., Appendix 2).
    theta = xp.deg2rad(p["angle_deg"])
    normal = o2._kz * xp.cos(theta) - o2._k[:, None] * xp.sin(theta)
    return remote.channels * (transfer * (normal > 0))


def _o3_plane(volume: np.ndarray, grid: ObliqueSRX, p: Mapping) -> xp.ndarray:
    """Sample O3's focal plane, uploading only the voxels around each group of rows."""
    pitch = p["fine_spacing_um"]
    axes = CartesianZYX(*((xp.arange(n) - n // 2) * pitch for n in volume.shape))
    remote = ObliqueSRX(*(v * p["remote_magnification"] for v in grid))
    z, y, x = remote.to_cartesian(xp.deg2rad(p["angle_deg"]))
    rows = []
    for start in range(0, len(z), 64):
        block = slice(start, start + 64)
        points = CartesianZYX(z[block], y[block], x)
        bounds = []
        for coord, axis in zip(points[:2], axes[:2], strict=True):
            first = int(xp.floor((coord[0, 0] - axis[0]) / pitch))
            last = int(xp.ceil((coord[-1, 0] - axis[0]) / pitch))
            bounds.append(slice(max(0, first), last + 1))
        z_slice, y_slice = bounds
        local = CartesianZYX(axes.z[z_slice], axes.y[y_slice], axes.x)
        data = xp.asarray(volume[z_slice, y_slice])
        rows.append(_sample_cartesian(data, local, points, pitch))
        del data
    return xp.concatenate(rows)


def _o3_otf(psf: np.ndarray, bins: tuple[xp.ndarray, xp.ndarray, int]) -> np.ndarray:
    """Transform the fixed PSF once and store conjugate YZ spectra grouped by X."""
    kz, ky, kx = bins
    work = np.empty((kx, len(psf), len(ky)), dtype=np.complex64)
    for start in range(0, len(psf), 8):
        planes = slice(start, start + 8)
        with _uncached_fft():
            xy = xp.fft.ifftshift(xp.asarray(psf[planes]), axes=(1, 2))
            xy = xp.fft.rfft2(xy)[:, ky, :kx]
            work[:, planes] = to_host(xy.transpose(2, 0, 1))
            del xy
    for start in range(0, kx, 32):
        block = slice(start, start + 32)
        with _uncached_fft():
            z = xp.fft.ifftshift(xp.asarray(work[block]), axes=1)
            z = xp.fft.fft(z, axis=1)
            work[block, : len(kz)] = to_host(z[:, kz])
            del z
    return work[:, : len(kz)]


def _o3_transfer(
    config: Mapping,
    emission_nm: float,
    shape_1: tuple[int, int, int],
    shape_2: tuple[int, int, int],
    dm_zernike_um: xp.ndarray | None,
) -> tuple[np.ndarray, tuple[xp.ndarray, xp.ndarray, int], xp.ndarray]:
    """Build the combined pupil response and focal-plane photon calibration for one scan."""
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    mag = p["remote_magnification"]
    theta = xp.deg2rad(p["angle_deg"])
    with _uncached_fft():
        pupil = _o1_objective(p, emission_nm, max(shape_1[1:])).OTFa[:, 0]
    remote = o2_pupil(config, emission_nm, pupil, dm_zernike_um)
    del pupil
    channels = _o3_channels(remote, p)
    objective = remote.o2
    del remote
    psf = _psf_volume(objective, channels, shape_2, batch=3)
    del channels, objective
    _release_buffers()

    # Integrate the full tilted point response before limiting it to the sensor.
    nz, ny, nx = shape_2
    half_row = min(nz / xp.sin(theta), ny / xp.cos(theta)) * pitch / (2 * mag)
    r = centered_axis(half_row, pitch)
    x = centered_axis(nx * pitch / (2 * mag), pitch)
    total = _o3_plane(psf, ObliqueSRX(0.0, r[:, None], x), p).sum(dtype=xp.float64)
    scale = config["optics"]["source_rate_per_ms"] * pitch**3 / total
    bins = (
        xp.arange(-(shape_1[0] // 2), shape_1[0] // 2 + 1),
        xp.arange(-(shape_1[1] // 2), shape_1[1] // 2 + 1),
        shape_1[2] // 2 + 1,
    )
    return _o3_otf(psf, bins), bins, scale


def _o3_images(
    density: xp.ndarray,
    illumination: xp.ndarray,
    otf: np.ndarray,
    bins: tuple[xp.ndarray, xp.ndarray, int],
    shape_1: tuple[int, int, int],
    shape_2: tuple[int, int, int],
    points: CartesianZYX,
    *,
    batch: int = 64,
) -> Iterator[xp.ndarray]:
    """Use each X frequency batch for the entire scan before moving to the next."""
    kz, ky, kx = bins
    nz, ny, nx = shape_2
    pad = []
    for n, length in zip(shape_1, density.shape, strict=True):
        before = n // 2 - length // 2
        pad.append((before, n - length - before))

    # The sheet only varies in YZ, so the density's X transform is shared.
    with _uncached_fft():
        source = xp.pad(density, [(0, 0), (0, 0), pad[2]])
        source = xp.fft.rfft(xp.fft.ifftshift(source, axes=2))
        source = xp.ascontiguousarray(source.transpose(2, 0, 1))

    lines = xp.empty((*points.y.shape, kx), dtype=xp.complex64)
    for start in range(0, kx, batch):
        block = slice(start, start + batch)
        transfer = xp.array(otf[block])
        # Split shared O1 Nyquist bins once on expansion onto the O2 grid.
        if shape_1[0] % 2 == 0:
            transfer[:, [0, -1]] *= 0.5
        if shape_1[1] % 2 == 0:
            transfer[:, :, [0, -1]] *= 0.5
        if shape_1[2] % 2 == 0 and start + batch >= kx:
            transfer[-1] *= 0.5
        frequencies = xp.arange(len(transfer))[:, None, None]
        for i, sheet in enumerate(illumination):
            # A single widefield excitation serves every detector position.
            positions = slice(None) if len(illumination) == 1 else slice(i, i + 1)
            with _uncached_fft():
                yz = xp.pad(source[block] * sheet, [(0, 0), *pad[:2]])
                yz = xp.fft.fft2(xp.fft.ifftshift(yz, axes=(1, 2)))
                remote = xp.zeros((len(transfer), nz, ny), dtype=yz.dtype)
                remote[:, kz[:, None], ky] = yz[:, kz[:, None], ky] * transfer
                del yz
                yz = xp.fft.fftshift(xp.fft.ifft2(remote), axes=(1, 2))
                del remote
                coords = xp.broadcast_arrays(frequencies, points.z, points.y[positions])
                samples = ndimage.map_coordinates(
                    yz, xp.stack(coords), order=1, mode="grid-constant", prefilter=False
                )
                lines[positions, :, block] = samples.transpose(1, 2, 0)
                del yz, samples
        del transfer
    del source
    rows = xp.arange(points.y.shape[1])[:, None]
    coords = xp.stack(xp.broadcast_arrays(rows, points.x))
    for line in lines:
        with _uncached_fft():
            image = xp.fft.fftshift(xp.fft.irfft(line, n=nx), axes=1)
            rates = ndimage.map_coordinates(
                image, coords, order=1, mode="grid-constant", prefilter=False
            )
            del image
        yield rates


def o3_scan(
    scene: LabScene,
    config: Mapping,
    *,
    excitation_nm: float,
    emission_nm: float,
    scan_step_um: float | None = None,
    widefield: bool = False,
    dm_zernike_um: xp.ndarray | None = None,
) -> Iterator[OpticalPlane]:
    """Yield fine-grid photon rates at the tube lens detector for camera.capture_scan.

    The three objectives act coherently on each point. The resulting intensity
    OTF acts once on the illuminated specimen. The sensor axes use the specimen
    pixel pitch calibrated from the relay and tube lens magnifications.
    Both modes use equal incident power. A scan moves the sample by minus the
    scan coordinate. Omit the step for a single centered frame.
    """
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    mag = p["remote_magnification"]
    theta = xp.deg2rad(p["angle_deg"])
    if scan_step_um is None:
        rows, columns = _sensor_axes(config)
        scans = xp.zeros(1)
    else:
        scans, rows, columns = scan_axes(scene, config, scan_step_um)
    corner = ObliqueSRX(scans[-1], rows[-1], columns[-1]).to_cartesian(theta)
    # Cover every detector-to-source displacement throughout the sweep.
    shape_1 = tuple(
        _pupil_size(n + 2 * int(xp.ceil(v / pitch)), p)
        for n, v in zip(scene.density.shape, corner, strict=True)
    )
    shape_2 = tuple(round(n * mag) for n in shape_1)
    otf, bins, scale = _o3_transfer(
        config, emission_nm, shape_1, shape_2, dm_zernike_um
    )
    illumination = _illumination(scene, config, excitation_nm, scans, widefield)
    grid = ObliqueSRX(-scans[:, None], rows[None, :], columns)
    points = CartesianZYX(
        *(
            n // 2 + v * mag / pitch
            for n, v in zip(shape_2, grid.to_cartesian(theta), strict=True)
        )
    )
    planes = _o3_images(
        xp.asarray(scene.density), illumination, otf, bins, shape_1, shape_2, points
    )
    for position, rates in zip(scans, planes, strict=True):
        yield OpticalPlane(
            -float(position), rows, columns, xp.maximum(rates, 0) * scale
        )


def _sample_tilted_field(
    o2: HanserPSF,
    pupil: xp.ndarray,
    f_row_2: xp.ndarray,
    scans: xp.ndarray,
    out: xp.ndarray,
) -> None:
    """Evaluate one channel at (x2, s2 + r2 cos θ, r2 sin θ) for the O3 pupil."""
    size = out.shape[-1]
    columns = slice((o2.size - size) // 2, (o2.size + size) // 2)
    for i in range(size):
        row_2 = (i - size // 2) * o2.res
        phase = xp.exp(2j * xp.pi * row_2 * f_row_2)
        plane = o2._pupil_to_psf(pupil * phase)
        out[:, i] = plane[scans, columns]


def camera_intensity(
    remote: RemotePupil, *, scans: slice = slice(None), full_field: bool = False
) -> tuple[tuple[xp.ndarray, xp.ndarray, xp.ndarray], xp.ndarray]:
    """Image the tilted remote field through O3 and its tube lens.

    Select scan planes by index on the specimen grid. Return scan position
    in specimen µm, row and X in camera µm, and relative intensity before
    pixel integration. Set `full_field` to retain the entire O3 focal image
    for photon calibration. Only the detector adds the channel intensities.
    """
    o2 = remote.o2
    scan_1, row_1, x_1 = remote.axes_1_um
    indices = xp.arange(len(scan_1))[scans] + (o2.size - len(scan_1)) // 2
    f_row_2 = _row_frequency(o2, remote.angle_deg)
    # Use the square O3 field for the coherent transform before cropping X.
    size = max(len(row_1), len(x_1))
    if full_field:
        row_1 = x_1 = (xp.arange(size) - size // 2) * o2.res / remote.magnification
    o3 = _o3_model(o2, remote.o3_na, size)
    o3._gen_kr()
    aperture = o3._gen_pupil()
    crop = tuple(
        slice((size - n) // 2, (size + n) // 2) for n in (len(row_1), len(x_1))
    )
    intensity = xp.zeros((len(indices), len(row_1), len(x_1)), dtype=xp.float64)
    field = xp.empty((len(indices), size, size), dtype=remote.channels.dtype)
    for pupil in remote.channels:
        _sample_tilted_field(o2, pupil, f_row_2, indices, field)
        for i, plane in enumerate(field):
            spectrum = xp.fft.ifftshift(easy_fft(plane, xp=xp))
            o3.apply_pupil(spectrum * aperture)
            intensity[i] += o3.PSFi[0][crop]
    magnification = remote.magnification * remote.o3_magnification
    return (scan_1[scans], row_1 * magnification, x_1 * magnification), intensity


def relay_psf(config: Mapping, emission_nm: float, *, scan_stride: int = 1) -> Response:
    """Return the flat-mirror O3 response per fine cell in specimen coordinates.

    Sample every `scan_stride` planes about focus. Normalize once over the
    entire in-focus O3 image, before limiting the field to the camera.
    """
    remote = remote_pupil(config, emission_nm)
    center = len(remote.axes_1_um.s) // 2
    scans = slice(center % scan_stride, None, scan_stride)
    (s, r, x), intensity = camera_intensity(remote, scans=scans, full_field=True)
    intensity /= intensity[len(s) // 2].sum()
    magnification = remote.magnification * remote.o3_magnification
    return ObliqueSRX(s, r / magnification, x / magnification), intensity
