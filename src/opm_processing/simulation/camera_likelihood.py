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
    from numpy.typing import ArrayLike

    from opm_processing.simulation.camera import Camera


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
    # The ADC clips both tails into the first and last codes.
    lower = xp.where(codes == 0, -xp.inf, delta - 0.5)
    upper = xp.where(codes == 2**camera.bit_depth - 1, xp.inf, delta + 0.5)
    probability = ndtr(upper / sigma_adu) - ndtr(lower / sigma_adu)
    adc_variance = xp.sum(delta**2 * probability)
    values = calibrated.astype(xp.float64)
    mean = xp.sum(values * probability)
    variance = xp.sum((values - mean) ** 2 * probability)
    return probability, adc_variance, mean, variance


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
    gain = gain.ravel()
    maximum = 2**camera.bit_depth - 1
    if (
        xp.any(codes != xp.rint(codes))
        or xp.any(codes < 0)
        or xp.any(codes > maximum)
        or not xp.isfinite(rates).all()
        or xp.any(rates < 0)
        or camera.read_noise_e < 0
        or camera.electrons_per_adu <= 0
        or not 0 < tail_probability < 1
    ):
        raise ValueError(
            "Require recorded ADC codes, nonnegative rates and valid camera parameters"
        )
    result = xp.empty(codes.size, dtype=xp.float64)
    # Group similar rate/code scales to reuse probabilities. Each group's
    # Poisson upper limit uses its largest rate, so the SAME absolute tail bound
    # holds for every pixel by Poisson stochastic ordering. Every sum still
    # starts at zero, retaining rare low-code events even under a bright model.
    # Include the recorded interval even under a dim prediction: a rare bright
    # code can require n far beyond that prediction's Poisson upper quantile.
    adc_upper = xp.maximum(
        (codes.ravel().astype(xp.float64) + 0.5 - camera.offset_adu)
        * camera.electrons_per_adu,
        0,
    )
    exponents = xp.frexp(xp.maximum(rates.ravel(), adc_upper / gain))[1]
    order = xp.lexsort(xp.stack((codes.ravel(), exponents)))
    boundaries = xp.flatnonzero(xp.diff(exponents[order])) + 1
    for group in xp.split(order, boundaries.tolist()):
        # CuPy has no Poisson inverse survival function.
        stop = (
            int(poisson.isf(tail_probability, float(xp.max(rates.ravel()[group])))) + 1
        )
        # Convert the ADC edge and read-noise margin back to photon counts.
        upper_counts = (
            adc_upper[group] - camera.read_noise_e * special.ndtri(tail_probability)
        ) / gain[group]
        stop = max(stop, int(xp.ceil(xp.max(upper_counts))))
        counts = xp.arange(stop + 1, dtype=xp.float64)
        log_factorial = special.gammaln(counts + 1)
        batch = max(1, 262144 // counts.size)
        for start in range(0, group.size, batch):
            indices = group[start : start + batch]
            adc = codes.ravel()[indices]
            if camera.detector_gain_x is None:
                adc, inverse = xp.unique(adc, return_inverse=True)
                charge = counts
            else:
                # Equal ADC codes can have different responses across columns.
                inverse = slice(None)
                charge = counts * gain[indices, None]
            adc = adc[:, None]
            rate = rates.ravel()[indices, None]
            if camera.read_noise_e == 0:
                digitized = xp.clip(
                    xp.rint(camera.offset_adu + charge / camera.electrons_per_adu),
                    0,
                    maximum,
                )
                log_interval = xp.where(adc == digitized, 0, -xp.inf)
            else:
                lower = (adc - 0.5 - camera.offset_adu) * camera.electrons_per_adu
                upper = (adc + 0.5 - camera.offset_adu) * camera.electrons_per_adu
                lower = xp.where(adc == 0, -xp.inf, lower)
                upper = xp.where(adc == maximum, xp.inf, upper)
                lo = (lower - charge) / camera.read_noise_e
                hi = (upper - charge) / camera.read_noise_e
                # Reflect positive intervals to avoid subtracting CDFs near one.
                log_hi = special.log_ndtr(xp.where(lo > 0, -lo, hi))
                log_lo = special.log_ndtr(xp.where(lo > 0, -hi, lo))
                with errstate(divide="ignore", invalid="ignore"):
                    log_interval = log_hi + xp.log(-xp.expm1(log_lo - log_hi))
            log_poisson = special.xlogy(counts, rate) - rate - log_factorial
            result[indices] = special.logsumexp(
                log_poisson + log_interval[inverse], axis=1
            )
    return result.reshape(codes.shape)
