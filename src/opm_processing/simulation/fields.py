"""Complex point response through O1, the conjugate mirror, O2 and tilted O3."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyotf.otf import HanserPSF
from pyotf.utils import easy_fft

from opm_processing.simulation.backend import xp
from opm_processing.simulation.coordinates import ObliqueSRX
from opm_processing.simulation.optics import (
    _glass_index,
    _psf_grid,
    _pupil_grid,
    _row_frequency,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from opm_processing.simulation.optics import Response


def o1_pupil(config: Mapping, emission_nm: float) -> xp.ndarray:
    """Return O1's complex pupil for an on-axis point at focus.

    The six pyOTF field components have centered (fy, fx) axes in cycles/µm,
    sampled at 1 / (size * fine_spacing_um). Use `xp.abs` for relative
    amplitude and `xp.angle` for phase in radians wherever the field is nonzero.
    """
    p = config["microscope"]
    _, size = _psf_grid(p, emission_nm)
    o1 = HanserPSF(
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
    # With only z=0, OTFa is the lateral Fourier transform of the focal field.
    return o1.OTFa[:, 0]


@dataclass(frozen=True)
class RemotePupil:
    """Complex O2 pupil channels in pyOTF order and the corresponding specimen grid."""

    o2: HanserPSF
    channels: xp.ndarray
    axes_1_um: ObliqueSRX
    magnification: float
    angle_deg: float
    o3_na: float
    o3_magnification: float


def remote_pupil(
    config: Mapping, emission_nm: float, dm_phase_rad: xp.ndarray | float = 0.0
) -> RemotePupil:
    """Relay O1's total amplitude response through the DM to the air objective.

    The mirror phase is in radians on O1's centered YX pupil grid. A flat
    mirror leaves all six pyOTF channels unchanged. The matched relay scales
    the spatial pitch by n1/n2, so conjugate pupil samples share an index.
    """
    axes_1, o1 = _pupil_grid(config, emission_nm, vec_corr="total", condition="sine")
    p = config["microscope"]
    magnification = p["remote_magnification"]
    o2 = HanserPSF(
        wl=o1.wl,
        na=p["o2_na"],
        ni=p["o2_refractive_index"],
        res=o1.res * magnification,
        size=o1.size,
        zrange=[0.0],
        vec_corr="none",
        condition="none",
        xp=xp,
    )
    o2._gen_kr()
    # OTFa at a single focal plane is the centered complex pupil. O1 has
    # already supplied the vector response and sine-condition weighting.
    channels = o1.OTFa[:, 0] * xp.exp(1j * xp.asarray(dm_phase_rad))
    channels = xp.fft.ifftshift(channels, axes=(-2, -1))
    channels *= o2._gen_pupil()
    return RemotePupil(
        o2=o2,
        channels=channels,
        axes_1_um=axes_1,
        magnification=magnification,
        angle_deg=p["angle_deg"],
        o3_na=p["o3_na"],
        o3_magnification=p["o3_magnification"],
    )


def cartesian_field(remote: RemotePupil, z_2_um: float | xp.ndarray) -> xp.ndarray:
    """Return complex (channel, Z2, Y2, X2) samples at the requested remote depths.

    The centered X2 and Y2 axes both have pitch `remote.o2.res` in µm.
    """
    o2 = copy(remote.o2)
    o2.zrange = z_2_um
    return o2._pupil_to_psf(remote.channels[:, None] * o2._calc_defocus())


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
    # AMS-AGY v1 specifications, https://doi.org/10.5281/zenodo.14339989
    # Use the square O3 field for the coherent transform before cropping X.
    size = max(len(row_1), len(x_1))
    if full_field:
        row_1 = x_1 = (xp.arange(size) - size // 2) * o2.res / remote.magnification
    o3 = HanserPSF(
        wl=o2.wl,
        na=remote.o3_na,
        ni=_glass_index(o2.wl),
        res=o2.res,
        size=size,
        zrange=[0.0],
        vec_corr="none",
        condition="sine",
        xp=xp,
    )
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
