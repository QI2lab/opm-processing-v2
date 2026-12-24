"""Cartesian fluorescence imaging and complex point responses through the relay."""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
from pyotf.otf import HanserPSF
from pyotf.zernike import fringe2degrees, zernike

from opm_processing.simulation.backend import (
    gpu,
    irfftn,
    ndimage,
    release_buffers,
    to_host,
    xp,
)
from opm_processing.simulation.coordinates import CartesianZYX, ObliqueSRX
from opm_processing.simulation.lab_scene import centered_axis
from opm_processing.simulation.optics import (
    OpticalPlane,
    _glass_index,
    _illuminated_roi,
    _psf_grid,
    _response_axes,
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
    from opm_processing.simulation.optics import Profile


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
    channels: np.ndarray | xp.ndarray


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
    host: bool = False,
) -> O2Pupil:
    """Relay O1 through a conjugate phase mirror onto O2 at the O1 image pitch.

    Use `dm_coefficients` to supply named opm-v2 modes in µm RMS of wavefront.
    Supply the original O1 model to reuse its ray coordinates. For large O3
    grids, stage the expanded components in host memory one at a time.
    """
    p = config["microscope"]
    n = pupil_1.shape[-1]
    size = round(n * p["remote_magnification"])
    phase = None
    if dm_zernike_um is not None:
        phase = _dm_phase(o1 or _o1_objective(p, emission_nm, n), dm_zernike_um)
    o2 = HanserPSF(
        wl=emission_nm / 1000,
        na=p["o2_na"],
        ni=p["o2_refractive_index"],
        res=p["fine_spacing_um"],
        size=size,
        zrange=[0.0],
        vec_corr="none",
        condition="none",
        xp=xp,
    )
    o2._gen_kr()
    aperture = o2._gen_pupil()
    pad = _center_pad(n, size)
    storage = np if host else xp
    dtype = pupil_1.dtype if phase is None else xp.result_type(pupil_1, phase)
    channels = storage.empty((len(pupil_1), size, size), dtype=dtype)
    for i, field in enumerate(pupil_1):
        if phase is not None:
            field = field * phase
        if size != n:
            field = xp.pad(field, pad)
        field = xp.fft.ifftshift(field)
        field *= aperture
        channels[i] = to_host(field) if host else field
        del field
    return O2Pupil(o2, channels)


def _propagate_channels(
    objective: HanserPSF, channels: np.ndarray | xp.ndarray, z_um: float | xp.ndarray
) -> Iterator[HanserPSF]:
    """Share pyOTF's defocus across the six already corrected field components."""
    model = copy(objective)
    model.zrange = z_um
    if not hasattr(model, "_kz"):
        model._gen_kr()
    defocus = model._calc_defocus()
    for channel in channels:
        with _uncached_fft():
            model.PSFa = model._pupil_to_psf((xp.asarray(channel) * defocus)[None])
            yield model
            model._attribute_changed()


def cartesian_field(remote: O2Pupil, z_2_um: float | xp.ndarray) -> xp.ndarray:
    """Return complex (channel, Z2, Y2, X2) samples at the requested remote depths.

    The centered X2 and Y2 axes both have pitch `remote.o2.res` in µm.
    """
    fields = _propagate_channels(remote.o2, remote.channels, z_2_um)
    return xp.stack([field.PSFa[0] for field in fields])


def cartesian_psf(
    objective: HanserPSF, channels: np.ndarray | xp.ndarray, z_um: xp.ndarray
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
    return intensity


def _psf_volume(
    objective: HanserPSF,
    channels: np.ndarray | xp.ndarray,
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


def _illumination(
    axes: CartesianZYX,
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
    z, y, _ = axes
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
    illumination = _illumination(
        scene.axes_zyx_um, config, excitation_nm, positions, widefield
    )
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


def _o3_channels(remote: O2Pupil, p: Mapping) -> None:
    """Apply O3's coherent transfer in place to the staged O2 components."""
    o2 = remote.o2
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
    for channel in remote.channels:
        channel[:] = to_host(xp.asarray(channel) * transfer)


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
        for coord, axis in zip(points, axes, strict=True):
            first = int(xp.floor((coord.min() - axis[0]) / pitch))
            last = int(xp.ceil((coord.max() - axis[0]) / pitch))
            bounds.append(slice(max(0, first), last + 1))
        local = CartesianZYX(*(a[b] for a, b in zip(axes, bounds, strict=True)))
        data = xp.asarray(volume[tuple(bounds)])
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


def _o3_shape(axes: CartesianZYX, grid: ObliqueSRX, p: Mapping) -> tuple[int, int, int]:
    """Cover every source-to-detector displacement on the conjugate O1 grid."""
    corner = ObliqueSRX(*(axis[-1] for axis in grid)).to_cartesian(
        xp.deg2rad(p["angle_deg"])
    )
    pitch = p["fine_spacing_um"]
    return tuple(
        _pupil_size(len(a) + 2 * int(xp.ceil((v + abs(a[len(a) // 2])) / pitch)), p)
        for a, v in zip(axes, corner, strict=True)
    )


def _o3_focal_grid(shape: tuple[int, int, int], p: Mapping) -> ObliqueSRX:
    """Cover the tilted focal plane of the remote PSF before sensor cropping."""
    nz, ny, nx = shape
    pitch = p["fine_spacing_um"]
    mag = p["remote_magnification"]
    theta = xp.deg2rad(p["angle_deg"])
    half_row = min(nz / xp.sin(theta), ny / xp.cos(theta)) * pitch / (2 * mag)
    r = centered_axis(half_row, pitch)
    x = centered_axis(nx * pitch / (2 * mag), pitch)
    return ObliqueSRX(0.0, r[:, None], x)


def o3_psf(
    config: Mapping,
    emission_nm: float,
    shape_1: tuple[int, int, int],
    dm_zernike_um: xp.ndarray | None = None,
) -> tuple[np.ndarray, xp.ndarray]:
    """Return the O1 → DM → O2 → O3 intensity PSF and its full focal-plane sum.

    The PSF is in host memory on the remote Cartesian grid. Divide by the
    focal-plane sum to obtain the response per fine cell to a unit emitter.
    """
    p = config["microscope"]
    shape_2 = tuple(round(n * p["remote_magnification"]) for n in shape_1)
    o1 = _o1_objective(p, emission_nm, max(shape_1[1:]))
    remote = o2_pupil(
        config, emission_nm, _focal_pupil(o1), dm_zernike_um, o1=o1, host=True
    )
    del o1
    _o3_channels(remote, p)
    # Keep the work per batch within the measured three 7000 × 7000 planes.
    batch = min(3, max(1, 3 * 7000**2 // remote.o2.size**2))
    psf = _psf_volume(remote.o2, remote.channels, shape_2, batch=batch)
    del remote
    release_buffers()

    focus = _o3_plane(psf, _o3_focal_grid(shape_2, p), p)
    return psf, focus.sum(dtype=xp.float64)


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
    pad = [
        _center_pad(length, n) for length, n in zip(density.shape, shape_1, strict=True)
    ]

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
    _, hr, hx = _response_axes(p)
    radius = ObliqueSRX(0.0, hr[-1], hx[-1]).to_cartesian(theta)
    axes, density = _illuminated_roi(
        scene, roi_zyx, (radius.z, radius.x), config, profile
    )
    shape_1 = _o3_shape(axes, ObliqueSRX(scans, rows, columns), p)
    psf, total = o3_psf(config, emission_nm, shape_1, dm_zernike_um)
    shape_2 = psf.shape
    scale = config["optics"]["source_rate_per_ms"] * pitch**3 / total
    bins = (
        xp.arange(-(shape_1[0] // 2), shape_1[0] // 2 + 1),
        xp.arange(-(shape_1[1] // 2), shape_1[1] // 2 + 1),
        shape_1[2] // 2 + 1,
    )
    otf = _o3_otf(psf, bins)
    del psf
    # The sample displacement is the negative of the recorded scan coordinate.
    illumination = _illumination(axes, config, excitation_nm, -scans, widefield)
    grid = ObliqueSRX(scans[:, None], rows[None, :], columns)
    # FFT padding centers a source voxel. Its position can differ from the ROI center.
    points = CartesianZYX(
        *(
            n // 2 + (v - axis[len(axis) // 2]) * mag / pitch
            for n, v, axis in zip(shape_2, grid.to_cartesian(theta), axes, strict=True)
        )
    )
    planes = _o3_images(density, illumination, otf, bins, shape_1, shape_2, points)
    for position, rates in zip(scans, planes, strict=True):
        yield OpticalPlane(float(position), rows, columns, xp.maximum(rates, 0) * scale)
