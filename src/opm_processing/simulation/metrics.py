"""Statistics for simulated camera measurements and optical resolution targets."""

from __future__ import annotations

from typing import TYPE_CHECKING

from opm_processing.simulation.backend import ndimage, signal, special, xp

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike


def siemens_star_dips(
    projection: xp.ndarray,
    center_yx_px: tuple[float, float],
    pixel_size_um: float,
    features: Mapping,
) -> tuple[xp.ndarray, xp.ndarray, xp.ndarray]:
    """Return spatial frequency (line pairs/µm), period (µm) and fractional dip.

    Sample alternating spoke and gap centers at the star's known phase. Use
    complete circles at one-pixel intervals from the outside inward so that
    spatial frequency increases. One bright spoke and gap form one period.
    """
    cycles = features["cycles"]
    radius = features["radius_um"]
    radii = xp.arange(1, int(radius / pixel_size_um) + 1) * pixel_size_um
    radii = radii[radii > radius * features["center_radius_fraction"]][::-1]
    angles = xp.arange(2 * cycles) * xp.pi / cycles
    r = radii[:, None] / pixel_size_um
    y = center_yx_px[0] + r * xp.sin(angles)
    x = center_yx_px[1] + r * xp.cos(angles)
    samples = ndimage.map_coordinates(
        projection.astype(xp.float32, copy=False), xp.stack((y, x)), order=1
    )
    bright = samples[:, ::2].mean(axis=1)
    gap = samples[:, 1::2].mean(axis=1)
    period = 2 * xp.pi * radii / cycles
    return 1 / period, period, (bright - gap) / bright


def line_pair_dips(
    projection: xp.ndarray,
    center_yx_px: tuple[float, float],
    pixel_size_um: float,
    centers_x_um: xp.ndarray,
    length_um: float,
) -> list[float | None]:
    """Measure the trough relative to the weaker peak in each simulated pair.

    Average along the lines, then match each known X center to its nearest
    local maximum. A pair without two distinct peaks has no measurable dip.
    """
    cy, cx = center_yx_px
    y_um = (xp.arange(projection.shape[0]) - cy) * pixel_size_um
    profile = projection[xp.abs(y_um) <= length_um / 2].mean(axis=0)
    peaks, _ = signal.find_peaks(profile)
    if not peaks.size:
        return [None] * (centers_x_um.size // 2)
    peak_x_um = (peaks - cx) * pixel_size_um
    nearest = xp.abs(peak_x_um[:, None] - centers_x_um).argmin(axis=0)
    dips = []
    for left, right in peaks[nearest].reshape(-1, 2).tolist():
        if left == right:
            dips.append(None)
            continue
        weaker = xp.minimum(profile[left], profile[right])
        trough = profile[left : right + 1].min()
        dips.append(float((weaker - trough) / weaker))
    return dips


def cartesian_point_peaks(
    volume: xp.ndarray,
    centers_xyz_um: xp.ndarray,
    origin_zyx_um: tuple[float, float, float],
    voxel_size_zyx_um: tuple[float, float, float],
    psf_half_extent_zyx_um: tuple[float, float, float],
) -> xp.ndarray:
    """Locate the brightest Cartesian voxel in each emitter's PSF support.

    Return ZYX indices in emitter order. The origin is the center of voxel
    (0, 0, 0). Clip the search to the recorded field for points near an edge.
    """
    spacing = xp.asarray(voxel_size_zyx_um)
    centers = (centers_xyz_um[:, ::-1] - xp.asarray(origin_zyx_um)) / spacing
    radius = xp.asarray(psf_half_extent_zyx_um) / spacing
    shape = xp.asarray(volume.shape)
    starts = xp.clip(xp.ceil(centers - radius), 0, shape).astype(int)
    stops = xp.clip(xp.floor(centers + radius) + 1, 0, shape).astype(int)
    offsets = []
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        patch = volume[tuple(map(slice, start, stop))]
        if not patch.size or xp.ptp(patch) == 0:
            raise ValueError(f"No point peak in ZYX window {start} to {stop}")
        offsets.append(xp.stack(xp.unravel_index(patch.argmax(), patch.shape)))
    return starts + xp.stack(offsets)


def isolated_point_windows(
    centers_xyz_um: xp.ndarray,
    shape_syx: tuple[int, int, int],
    spacing_syx_um: tuple[float, float, float],
    microscope: Mapping,
) -> tuple[tuple[slice, ...], ...]:
    """Locate complete, isolated point responses on the oblique camera grid.

    Use the known emitter coordinates and optical support before inspecting
    either image. Reserve one voxel around each response for local background.
    """
    theta = xp.deg2rad(microscope["angle_deg"])
    spacing = xp.asarray(spacing_syx_um)
    shape = xp.asarray(shape_syx)
    x, y, z = centers_xyz_um.T
    positions = xp.column_stack((y - z / xp.tan(theta), z / xp.sin(theta), x))
    centers = xp.rint(positions / spacing + (shape - 1) / 2).astype(int)

    # One fine cell each for point deposition and optical interpolation.
    pitch = microscope["fine_spacing_um"]
    extent = xp.asarray(microscope["psf_half_extent_zyx_um"])
    dz, dy, dx = (xp.ceil(extent / pitch) + 2) * pitch
    support = xp.stack((dy + dz / xp.tan(theta), dz / xp.sin(theta), dx))
    radius = xp.ceil(support / spacing).astype(int)
    outer = radius + 1
    complete = xp.all((centers >= outer) & (centers + outer < shape), axis=1)
    separation = xp.abs(centers[:, None] - centers[None, :])
    overlaps = xp.all(separation <= outer + radius, axis=2)
    isolated = overlaps.sum(axis=1) == 1  # Only the emitter itself.
    starts = (centers[complete & isolated] - outer).tolist()
    widths = (2 * outer + 1).tolist()
    return tuple(
        tuple(slice(i, i + n) for i, n in zip(start, widths, strict=True))
        for start in starts
    )


def mean_point_mtf(
    volume: ArrayLike, windows: tuple[tuple[slice, ...], ...]
) -> xp.ndarray:
    """Average the DC-normalized magnitudes of individual 3D point transforms.

    The outer layer estimates each cutout's background. Keep signed residuals
    in the interior and leave the zero frequency at index (0, 0, 0).
    """
    crops = xp.stack([xp.asarray(volume[window]) for window in windows])
    shell = xp.ones(crops.shape[1:], dtype=bool)
    shell[1:-1, 1:-1, 1:-1] = False
    background = crops[:, shell].mean(axis=1, dtype=xp.float64)
    points = crops[:, 1:-1, 1:-1, 1:-1] - background[:, None, None, None]
    otf = xp.fft.fftn(points, axes=(-3, -2, -1))
    return xp.abs(otf / otf[:, :1, :1, :1]).mean(axis=0)


def _first_half_crossing(curve: xp.ndarray, frequency: xp.ndarray) -> float | None:
    """Interpolate the first 50% crossing of a DC-normalized profile."""
    crossings = xp.flatnonzero(curve <= 0.5)
    if not crossings.size:
        return None
    i = int(crossings[0])
    pair = [i, i - 1]  # Interpolate on increasing modulation.
    return float(xp.interp(xp.asarray(0.5), curve[pair], frequency[pair]))


def mtf_profiles(
    mtf: xp.ndarray, spacing_syx_um: tuple[float, float, float]
) -> dict[str, tuple[xp.ndarray, xp.ndarray, float | None]]:
    """Return native-axis frequency (cycles/µm), modulation and first MTF50.

    Interpolate only between samples bracketing the first half-contrast
    crossing. A curve above half contrast throughout the band returns None.
    """
    profiles = {}
    lines = (mtf[:, 0, 0], mtf[0, :, 0], mtf[0, 0, :])
    for name, line, pitch in zip(
        ("scan", "row", "x"), lines, spacing_syx_um, strict=True
    ):
        frequency = xp.fft.rfftfreq(line.size, d=pitch)
        curve = line[: frequency.size]
        profiles[name] = frequency, curve, _first_half_crossing(curve, frequency)
    return profiles


def mtf50_areas(
    mtf: xp.ndarray,
    spacing_syx_um: tuple[float, float, float],
    *,
    angular_intervals: int = 720,
    radial_intervals: int = 400,
) -> dict[str, float]:
    """Measure central XY, XZ and YZ areas in (cycles/µm)² on the native grid.

    Use the odd-sized, unshifted grid from `mean_point_mtf`. X is the camera
    column, Y the tilted row and Z the scan. Follow each ray from DC to its
    first half-contrast crossing or the last sampled frequency. Integrate
    half the squared radius over angle, excluding disconnected lobes.
    """
    theta = xp.linspace(0, 2 * xp.pi, angular_intervals + 1)
    directions = xp.stack((xp.sin(theta), xp.cos(theta)))
    fraction = xp.linspace(0, 1, radial_intervals + 1)

    def radial_fraction(ray: xp.ndarray) -> float:
        crossing = _first_half_crossing(ray, fraction)
        return 1.0 if crossing is None else crossing

    ds, dy, dx = spacing_syx_um
    areas = {}
    for name, cut, pitch in (
        ("xy", mtf[0], (dy, dx)),
        ("xz", mtf[:, 0, :], (ds, dx)),
        ("yz", mtf[:, :, 0], (ds, dy)),
    ):
        shape = xp.asarray(cut.shape)
        center = (shape // 2)[:, None]
        # Convert each physical direction to FFT bins per cycle/µm.
        slope = (shape * xp.asarray(pitch))[:, None] * directions
        edge = 1 / xp.max(xp.abs(slope) / center, axis=0)
        coords = center[..., None] + (slope * edge)[..., None] * fraction
        rays = ndimage.map_coordinates(
            xp.fft.fftshift(cut), coords, order=1, mode="nearest"
        )
        radius = edge * xp.apply_along_axis(radial_fraction, 1, rays)
        areas[name] = float(xp.trapezoid(radius**2, theta) / 2)
    return areas


def _pixel_mode(samples: xp.ndarray) -> xp.ndarray:
    """Return the most frequent value, choosing the smallest in a tie."""
    values, counts = xp.unique(samples, return_counts=True)
    return values[xp.argmax(counts)]


def camera_draw_statistics(
    observed: xp.ndarray, draws: xp.ndarray
) -> tuple[xp.ndarray, float, float, float]:
    """Compare pixels with independent exposures in the same units.

    Return the per-pixel mode, observed RMS distance to that mode, median
    simulated RMS distance and the observed distance's empirical percentile.
    """
    mode = xp.apply_along_axis(_pixel_mode, 0, draws)
    # Promote before arithmetic so raw ADC differences and squares cannot wrap.
    center = mode.astype(xp.float64, copy=False)
    rms = xp.sqrt(xp.mean((observed - center) ** 2))
    distances = xp.sqrt(xp.mean((draws - center) ** 2, axis=1))
    percentile = 100 * xp.mean(distances <= rms)
    return mode, float(rms), float(xp.median(distances)), float(percentile)


def poisson_log_ratio_moments(
    expectation: ArrayLike, prediction: ArrayLike
) -> tuple[float, float]:
    """Exact mean and variance of log p(N|lambda)/p(N|mu), N~Pois(lambda).

    Pixels are independent. Preserve impossible hypotheses and deterministic
    dark pixels without introducing a photon floor.

    Parameters
    ----------
    expectation : array-like
        True nonnegative photon rates for independent pixels.
    prediction : array-like
        Alternative rates on the same detector grid.

    Returns
    -------
    tuple[float, float]
        Expected total log-likelihood loss and its shot-noise variance.
    """
    truth, predicted = xp.broadcast_arrays(
        xp.asarray(expectation, dtype=xp.float64),
        xp.asarray(prediction, dtype=xp.float64),
    )
    if (
        not xp.isfinite(truth).all()
        or not xp.isfinite(predicted).all()
        or xp.any(truth < 0)
        or xp.any(predicted < 0)
    ):
        raise ValueError("Photon rates must be finite and nonnegative")
    if xp.any((truth > 0) & (predicted == 0)):
        return float("inf"), float("inf")
    positive = truth > 0
    rate, alternative = truth[positive], predicted[positive]
    log_ratio = xp.log(rate) - xp.log(alternative)
    return float(special.kl_div(truth, predicted).sum()), float(
        xp.sum(rate * log_ratio**2)
    )
