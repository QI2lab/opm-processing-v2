"""Statistics for simulated camera measurements, photon counts and point responses."""

from __future__ import annotations

from typing import TYPE_CHECKING

from opm_processing.simulation.backend import special, xp

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike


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
        crossings = xp.flatnonzero(curve <= 0.5)
        half = None
        if crossings.size:
            i = int(crossings[0])
            pair = [i, i - 1]  # Interpolate on increasing modulation.
            half = float(xp.interp(xp.asarray(0.5), curve[pair], frequency[pair]))
        profiles[name] = frequency, curve, half
    return profiles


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
