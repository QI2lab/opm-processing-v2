"""Statistics for simulated camera measurements and independent photon counts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from opm_processing.simulation.backend import special, xp

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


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
