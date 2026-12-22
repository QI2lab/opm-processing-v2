"""Flat-mirror detection through the matched O1–O2 relay and tilted AMS-AGY v1.

Vectorial mapping follows Sommernes et al., Eqs. 1–3 (doi:10.1038/s41598-024-53900-9).
O3 specifications are from doi:10.5281/zenodo.14339989. The specified on-axis
transmission is a common factor in the normalized PSF.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from opm_processing.simulation.backend import xp
from opm_processing.simulation.optics import _propagate_pupils, _pupil_grid

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyotf.otf import HanserPSF

    from opm_processing.simulation.optics import Axes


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


def _relay_pupils(model: HanserPSF, f_row: xp.ndarray, angle_deg: float) -> xp.ndarray:
    """Map three lab dipoles to three camera field components on the O1 grid."""
    angle = xp.deg2rad(angle_deg)
    c, s = float(xp.cos(angle)), float(xp.sin(angle))
    # Matched remote focusing preserves ray directions in the air volume.
    # The O1 and O2 lens rotations and angular apodizations cancel.
    k = model.ni / model.wl
    fy = xp.asarray(model._k)[:, None]
    fz = xp.asarray(model._kz)
    normal = fz * c - fy * s
    o1 = xp.asarray(model._gen_pupil(), dtype=bool)
    o2 = xp.asarray(model._kr) <= 0.95 * k
    # O3's 1.0 NA accepts the forward air hemisphere at its glass tip.
    iy, ix = xp.nonzero(o1 & o2 & (normal > 0))
    x = xp.asarray(model._k)[ix] / k
    row = f_row[iy, ix] / k
    cos_air = normal[iy, ix] / k
    sin_air = xp.hypot(x, row)

    # Snell's law at the tip, followed by the 5 mm objective and 200 mm tube lens.
    # Refraction and collimation carry the meridional field into the camera basis.
    cos_glass = xp.sqrt(1 - (sin_air / _glass_index(model.wl)) ** 2)
    sin_camera = sin_air * (5.0 / 200.0)
    cos_camera = xp.sqrt(1 - sin_camera**2)
    phi = xp.arctan2(row, x)
    u, v = xp.cos(phi), xp.sin(phi)
    sagittal = xp.stack((-v, u, xp.zeros_like(u)), axis=-1)
    p_air = xp.stack((cos_air * u, cos_air * v, -sin_air), axis=-1)
    p_camera = xp.stack((cos_camera * u, cos_camera * v, sin_camera), axis=-1)
    to_o3 = xp.asarray(((1, 0, 0), (0, c, s), (0, -s, c)))
    transfer = (
        p_camera[:, :, None] * p_air[:, None, :]
        + sagittal[:, :, None] * sagittal[:, None, :]
    ) @ to_o3

    # Change the O3 Debye integral from (fx, f_row) to pyOTF's (fx, fy).
    # Include the remaining lens apodization and camera obliquity exactly once.
    jacobian = normal[iy, ix] / fz[iy, ix]
    weight = jacobian / xp.sqrt(cos_glass * cos_camera)
    pupils = xp.zeros((9, model.size, model.size), dtype=xp.float64)
    pupils[:, iy, ix] = transfer.reshape(-1, 9).T * weight
    return pupils


def three_objective_psf(config: Mapping, emission_nm: float) -> tuple[Axes, xp.ndarray]:
    """Return the isotropic emitter's detection PSF on the simulator's scan grid.

    Parameters
    ----------
    config : mapping
        Simulator settings for O1, O3 tilt and fine-grid spacing.
    emission_nm : float
        Emission wavelength in nanometers.

    Returns
    -------
    axes, psf : tuple
        Scan, tilted row and X coordinates in µm and intensity in inverse µm².
        Equal dipole weights cancel in the common focal-plane normalization.
    """
    axes, model, f_row = _pupil_grid(
        config, emission_nm, vec_corr="none", condition="none"
    )
    pupils = _relay_pupils(model, f_row, config["microscope"]["angle_deg"])
    return axes, _propagate_pupils(axes, model, f_row, pupils)
