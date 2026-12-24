"""Independent camera probabilities for physical validation, in recorded ADU.

Photon arrival is Poisson; electron read noise is Gaussian; the ADC rounds and
saturates. Likelihoods retain the offset and include both censored edge codes.
They are never evaluated on clipped, dark-subtracted pseudo-photon counts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from numpy import errstate
from scipy.stats import poisson

from opm_processing.simulation.backend import ndtr, special, xp

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import ArrayLike

    from opm_processing.simulation.camera import Camera


def _adc_edges(
    codes: xp.ndarray, centers_adu: xp.ndarray, maximum: int
) -> tuple[xp.ndarray, xp.ndarray]:
    """Return half-code edges about the supplied centers, including clipped tails."""
    lower = xp.where(codes == 0, -xp.inf, centers_adu - 0.5)
    upper = xp.where(codes == maximum, xp.inf, centers_adu + 0.5)
    return lower, upper


def read_noise_moments(
    codes: xp.ndarray, calibrated: xp.ndarray, signal_e: float, camera: Camera
) -> tuple[xp.ndarray, xp.ndarray, xp.ndarray, xp.ndarray]:
    """Integrate Gaussian read noise at a fixed charge over the ADC bins.

    Supply all ADC codes and their calibrated values in matching order.
    Return bin probabilities, mean squared ADC error in ADU², and the mean
    and variance of the calibrated values. The fixed charge is measured after
    any column gain and excludes shot noise.
    """
    sigma_adu = camera.read_noise_e / camera.electrons_per_adu
    delta = (
        codes.astype(xp.float64)
        - camera.offset_adu
        - signal_e / camera.electrons_per_adu
    )
    lower, upper = _adc_edges(codes, delta, camera.max_code)
    probability = ndtr(upper / sigma_adu) - ndtr(lower / sigma_adu)
    adc_variance = xp.sum(delta**2 * probability)
    values = calibrated.astype(xp.float64)
    mean = xp.sum(values * probability)
    variance = xp.sum((values - mean) ** 2 * probability)
    return probability, adc_variance, mean, variance


def _count_groups(
    codes: xp.ndarray,
    rates: xp.ndarray,
    gain: xp.ndarray,
    camera: Camera,
    tail_probability: float,
) -> Iterator[tuple[xp.ndarray, xp.ndarray]]:
    """Group similar pixels and yield their indices and possible photon counts."""
    # A bright recorded code can lie far beyond a dim model's Poisson quantile.
    adc_upper = xp.maximum(
        (codes.astype(xp.float64) + 0.5 - camera.offset_adu) * camera.electrons_per_adu,
        0,
    )
    exponents = xp.frexp(xp.maximum(rates, adc_upper / gain))[1]
    order = xp.lexsort(xp.stack((codes, exponents)))
    boundaries = xp.flatnonzero(xp.diff(exponents[order])) + 1
    for group in xp.split(order, boundaries.tolist()):
        # The largest rate bounds the omitted Poisson tail for the entire group.
        # CuPy has no Poisson inverse survival function.
        stop = int(poisson.isf(tail_probability, float(xp.max(rates[group])))) + 1
        upper_counts = (
            adc_upper[group] - camera.read_noise_e * special.ndtri(tail_probability)
        ) / gain[group]
        stop = max(stop, int(xp.ceil(xp.max(upper_counts))))
        yield group, xp.arange(stop + 1, dtype=xp.float64)


def _log_readout(codes: xp.ndarray, charge: xp.ndarray, camera: Camera) -> xp.ndarray:
    """Return log P(ADC code | charge) for each code and possible charge."""
    adc = codes[:, None]
    if camera.read_noise_e == 0:
        return xp.where(adc == camera.adc_codes(charge), 0, -xp.inf)

    centers = adc.astype(xp.float64) - camera.offset_adu
    lower, upper = _adc_edges(adc, centers, camera.max_code)
    lo = (lower * camera.electrons_per_adu - charge) / camera.read_noise_e
    hi = (upper * camera.electrons_per_adu - charge) / camera.read_noise_e
    # Reflect positive intervals to avoid subtracting CDFs near one.
    log_hi = special.log_ndtr(xp.where(lo > 0, -lo, hi))
    log_lo = special.log_ndtr(xp.where(lo > 0, -hi, lo))
    with errstate(divide="ignore", invalid="ignore"):
        return log_hi + xp.log(-xp.expm1(log_lo - log_hi))


def _log_count_mixture(
    rates: xp.ndarray,
    counts: xp.ndarray,
    log_factorial: xp.ndarray,
    log_readout: xp.ndarray,
) -> xp.ndarray:
    """Marginalize each pixel's readout probability over Poisson photon counts."""
    rate = rates[:, None]
    log_poisson = special.xlogy(counts, rate) - rate - log_factorial
    return special.logsumexp(log_poisson + log_readout, axis=1)


def camera_log_likelihood(
    raw: ArrayLike,
    expectation: ArrayLike,
    camera: Camera,
    *,
    tail_probability: float = 1e-13,
) -> xp.ndarray:
    """Evaluate log P(ADC=raw | expected photoelectrons), pixel by pixel.

    For each Poisson count n, integrate the Gaussian readout centered at
    n times the column gain over the observed ADC bin. The first and last
    codes include the clipped tails.
    The only approximation is a Poisson tail of total probability <= the
    specified bound. Summation in log space preserves rare-event likelihoods.

    Parameters
    ----------
    raw : array-like
        Unsigned digitized ADC values.
    expectation : array-like
        Expected detected photoelectrons before read noise and digitization.
    camera : Camera
        Gain, offset, read-noise RMS and ADC depth. A column gain profile
        broadcasts along the last axis, as in digitize().
    tail_probability : float
        Maximum omitted Poisson probability in the latent-count sum.

    Returns
    -------
    xp.ndarray
        Pixelwise log probabilities of the observed ADC values.
    """
    codes, rates, gain = xp.broadcast_arrays(
        xp.asarray(raw),
        xp.asarray(expectation, xp.float64),
        xp.asarray(1.0) if camera.detector_gain_x is None else camera.detector_gain_x,
    )
    if (
        xp.any(codes != xp.rint(codes))
        or xp.any(codes < 0)
        or xp.any(codes > camera.max_code)
        or not xp.isfinite(rates).all()
        or xp.any(rates < 0)
        or not 0 < tail_probability < 1
    ):
        raise ValueError(
            "Require recorded ADC codes, nonnegative rates and a valid tail probability"
        )
    shape = codes.shape
    codes, rates, gain = codes.ravel(), rates.ravel(), gain.ravel()
    result = xp.empty(codes.size, dtype=xp.float64)
    for group, counts in _count_groups(codes, rates, gain, camera, tail_probability):
        log_factorial = special.gammaln(counts + 1)
        batch = max(1, 262144 // counts.size)
        for start in range(0, group.size, batch):
            indices = group[start : start + batch]
            adc = codes[indices]
            if camera.detector_gain_x is None:
                adc, inverse = xp.unique(adc, return_inverse=True)
                charge = counts
            else:
                # Equal ADC codes can have different responses across columns.
                inverse = slice(None)
                charge = counts * gain[indices, None]
            log_readout = _log_readout(adc, charge, camera)
            result[indices] = _log_count_mixture(
                rates[indices], counts, log_factorial, log_readout[inverse]
            )
    return result.reshape(shape)
