"""Moving Gaussian light sheet and vectorial detection on a fine Cartesian grid."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.signal import oaconvolve

from opm_processing.imageprocessing.opmpsf import (
    centered_sensor_axes,
    create_psf_silicone_100x,
    integrate_camera_pixels,
)
from tests.simulation.lab_scene import LabScene, centered_axis


@dataclass(frozen=True)
class OpticalPlane:
    """Detectable photon rates per fine cell, relative to the ROI center."""

    scan_um: float
    row_um: np.ndarray
    x_um: np.ndarray
    photons_per_ms: np.ndarray

    def sample_photons(self, rng: np.random.Generator) -> np.ndarray:
        """Draw a standalone fine-grid Poisson image for one rate unit."""
        return rng.poisson(self.photons_per_ms)


def detection_psf(config, emission_nm):
    """Evaluate the Cartesian detection PSF with unit focal-plane integral."""
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    axes = tuple(centered_axis(h, pitch) for h in p["psf_half_extent_zyx_um"])
    lens = dict(p["psf_parameters"], NA=p["numerical_aperture"], sf=1, mode=1)
    psf = create_psf_silicone_100x(
        pitch,
        pitch,
        len(axes[2]),
        len(axes[0]),
        emission_nm / 1000,
        p["psf_depth_um"],
        parameters={"lens": lens, "taper_sigma_px_3d": np.inf},
    )
    psf /= psf[len(axes[0]) // 2].sum() * pitch**2
    return axes, psf.astype(np.float32)


def _sample(field, axes, oblique_axes, p):
    """Interpolate at fine-grid centers without integrating a camera pixel."""
    return integrate_camera_pixels(
        field,
        axes,
        oblique_axes,
        pixel_size_um=p["fine_spacing_um"],
        theta_deg=p["angle_deg"],
        samples=1,
        area_integral=False,
    )


def oblique_psf(config, emission_nm):
    """Sample the detection PSF in scan, tilted row and X at the laboratory pitch."""
    axes, psf = detection_psf(config, emission_nm)
    p = config["microscope"]
    theta = np.deg2rad(p["angle_deg"])
    z, y, x = axes
    scan = centered_axis(y[-1] + z[-1] / np.tan(theta), p["fine_spacing_um"])
    row = centered_axis(z[-1] / np.sin(theta), p["fine_spacing_um"])
    return (scan, row, x), _sample(psf, axes, (scan, row, x), p)


def illumination_profile(x_um, width_um, profile, config):
    """Return the dimensionless illumination across the full lateral field."""
    settings = config["optics"]
    if profile == "uniform":
        return np.ones_like(x_um, dtype=np.float32)
    edge = settings["edge_fraction"]
    x = np.asarray(x_um) / width_um
    power = edge + (1 - edge) * np.cos(np.pi * np.clip(x, -0.5, 0.5)) ** 2
    if profile == "edge-taper-dip":
        dip = np.exp(-4 * np.log(2) * (x / settings["dip_fwhm_fraction"]) ** 2)
        power *= 1 - settings["dip_depth"] * dip
    elif profile != "edge-taper":
        raise ValueError(f"Unknown illumination profile {profile!r}")
    return power.astype(np.float32)


def light_sheet(y_um, z_um, scan_um, excitation_nm, config):
    """Evaluate the moving sheet in the YZ plane, with its waist at (scan, 0).

    The paraxial beam focuses in one dimension. Its 1/e² intensity radius
    grows along u, and the on-axis intensity falls as the inverse radius.
    See https://pmc.ncbi.nlm.nih.gov/articles/PMC5289883/ (Appendix A).
    """
    p = config["microscope"]
    theta = np.deg2rad(p["angle_deg"])
    n = dict(p["psf_parameters"])["ns"]
    wavelength = excitation_nm / 1000
    waist = wavelength / (np.pi * config["optics"]["illumination_na"])
    rayleigh = np.pi * n * waist**2 / wavelength
    y = np.asarray(y_um) - scan_um
    u = y * np.cos(theta) + z_um * np.sin(theta)
    d = z_um * np.cos(theta) - y * np.sin(theta)
    radius = waist * np.sqrt(1 + (u / rayleigh) ** 2)
    return (waist / radius * np.exp(-2 * (d / radius) ** 2)).astype(np.float32)


def _source_blocks(scene, roi_zx, psf_axes, config, profile):
    """Keep only fluorescent regions that can contribute to this ROI.

    Split at dark X columns before convolution. Full PSF tails from neighboring
    regions add on the same plane before the Poisson draw.
    """
    z, y, x = scene.axes_zyx_um
    z = z - scene.roi_z_um[roi_zx[0]]
    x = x - scene.roi_x_um[roi_zx[1]]
    depth, width = scene.roi_size_zx_um
    pitch = config["microscope"]["fine_spacing_um"]
    z_max = depth / 2 + psf_axes[0][-1] + pitch
    x_max = width / 2 + psf_axes[2][-1] + pitch
    zs = slice(z.searchsorted(-z_max), z.searchsorted(z_max, side="right"))
    xs = slice(x.searchsorted(-x_max), x.searchsorted(x_max, side="right"))
    volume = scene.density[zs, :, xs]
    labels, _ = ndimage.label(volume.any(axis=(0, 1)))
    for (columns,) in ndimage.find_objects(labels):
        block = volume[:, :, columns]
        zi, yi, _ = ndimage.find_objects(block > 0, max_label=1)[0]
        axes = z[zs][zi], y[yi], x[xs][columns]
        lateral = illumination_profile(axes[2], width, profile, config)
        yield axes, block[zi, yi] * lateral


def optical_scan(
    scene: LabScene,
    config,
    *,
    excitation_nm,
    emission_nm,
    profile,
    scan_step_um,
    source_rate_per_ms,
    roi_zx=(0, 0),
    scan_indices=None,
):
    """Yield fine optical planes at successive scan positions in micrometers.

    The source rate is detectable photons per millisecond per unit of scene
    mass at peak excitation. The sheet moves before each convolution.
    Sample at (x, s + r cos θ, r sin θ). Signed scan indices select planes
    relative to the center. By default scan the full specimen.
    """
    p = config["microscope"]
    pitch = p["fine_spacing_um"]
    theta = np.deg2rad(p["angle_deg"])
    psf_axes, psf = detection_psf(config, emission_nm)
    _, rows, columns = centered_sensor_axes(
        (
            1,
            *(
                round(size * p["pixel_size_um"] / pitch)
                for size in config["camera_shape_yx"]
            ),
        ),
        (pitch,) * 3,
    )
    blocks = list(_source_blocks(scene, roi_zx, psf_axes, config, profile))
    row_z = rows * np.sin(theta)
    row_y = rows * np.cos(theta)
    if scan_indices is None:
        half_scan = (
            scene.axes_zyx_um[1][-1] + psf_axes[1][-1] + rows[-1] * np.cos(theta)
        )
        scans = centered_axis(half_scan, scan_step_um)
    else:
        scans = np.asarray(scan_indices) * scan_step_um
    for s in scans:
        mean = np.zeros((len(rows), len(columns)), dtype=np.float32)
        for (z, y, x), density in blocks:
            # Only rows inside the convolution support can receive light.
            dz, dy = psf_axes[0][-1] + pitch, psf_axes[1][-1] + pitch
            active = (
                (row_z >= z[0] - dz)
                & (row_z <= z[-1] + dz)
                & (s + row_y >= y[0] - dy)
                & (s + row_y <= y[-1] + dy)
            )
            if not active.any():
                continue
            sheet = light_sheet(y[None, :], z[:, None], s, excitation_nm, config)
            field = oaconvolve(density * sheet[..., None], psf, mode="full")
            axes = tuple(
                a[0] + h[0] + pitch * np.arange(size)
                for a, h, size in zip((z, y, x), psf_axes, field.shape, strict=True)
            )
            # Include interpolation to zero one fine sample beyond the PSF.
            axes = tuple(np.r_[a[0] - pitch, a, a[-1] + pitch] for a in axes)
            cols = (columns >= axes[2][0]) & (columns <= axes[2][-1])
            observed = _sample(
                np.pad(field, 1), axes, (np.array([s]), rows[active], columns[cols]), p
            )
            mean[np.ix_(active, cols)] += observed[0]
        # Cartesian convolution volume times the fine oblique sample area.
        np.maximum(mean, 0, out=mean)
        mean *= source_rate_per_ms * pitch**3 * pitch**2
        yield OpticalPlane(s, rows, columns, mean)
