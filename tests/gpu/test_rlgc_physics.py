"""Reconstruction parameter validation, consensus and stopping criteria."""

import importlib

import numpy as np
import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "invalid,message",
    [
        ({"read_noise": -1}, "read_noise"),
        ({"read_noise": np.nan}, "read_noise"),
        ({"read_noise": 1e20}, "read_noise"),
        ({"detector_response": np.zeros((3, 3))}, "Detector response"),
        ({"detector_response": np.full((3, 3), np.nan)}, "Detector response"),
        ({"image": np.full((3, 3, 3), np.nan)}, "finite"),
        ({"psf": np.zeros((1, 1, 1))}, "positive sum"),
        ({"psf": -np.ones((1, 1, 1))}, "nonnegative"),
        ({"psf": np.ones((2, 1, 1))}, "odd dimensions"),
        ({"scan_upsample_factor": 3, "boundary": "reflect"}, "boundary='zero'"),
    ],
)
def test_reconstruction_rejects_nonphysical_calibration(cupy_gpu, invalid, message):
    """Reject invalid detector counts, optics and noise through the actual solver."""
    from opm_processing.imageprocessing.rlgc import rlgc

    options = {
        "image": np.ones((3, 3, 3), np.float32),
        "psf": np.ones((1, 1, 1), np.float32),
        "crop_scan": 100,
        "max_iterations": 1,
        **invalid,
    }
    with pytest.raises(ValueError, match=message):
        rlgc(**options)


def test_consensus_uses_additive_object_changes(cupy_gpu, monkeypatch):
    """Paper Eqs. (4)–(5): weight before smoothing and freeze zero consensus."""
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    cp = cupy_gpu
    # A delta PSF makes the real optical operators identities. Power-of-two
    # dimensions and initial values keep their FFT input ratios exactly binary.
    observed = cp.asarray([[[3, 1, 101, 1]]], dtype=cp.float32)
    first, second = solver._split_calibrated_counts(
        observed, cp.random.default_rng(42), np.float32(0)
    )
    # Identity optics make each additive half-step exactly 2*half - x.
    # Odd counts ensure unequal halves. Choose x between, on, and below the
    # two half-step targets to exercise negative, zero and positive consensus.
    initial = cp.asarray([[[4, 2, 4, 1]]], dtype=cp.float32)
    assert float(initial.min()) > 0
    expected_product = (2 * first - initial) * (2 * second - initial)
    assert float(expected_product[..., 0].item()) < 0
    assert float(expected_product[..., 1].item()) == 0
    assert float(expected_product[..., 2].item()) > 0

    iterate, calls = solver._iterate_rlgc, 0

    def observe_iterations(observed, shape, forward, adjoint, smooth, *args, **kwargs):
        """Check the actual additive product before production optical smoothing."""

        def observe_smoothing(product, sensitivity):
            nonlocal calls
            calls += 1
            assert cp.get_array_module(product) is cp
            np.testing.assert_allclose(
                cp.asnumpy(product), cp.asnumpy(expected_product), rtol=2e-6
            )
            return smooth(product, sensitivity)

        return iterate(
            observed, shape, forward, adjoint, observe_smoothing, *args, **kwargs
        )

    monkeypatch.setattr(solver, "_iterate_rlgc", observe_iterations)
    actual = solver.rlgc(
        cp.asnumpy(observed),
        np.ones((1, 1, 1), np.float32),
        initial_estimate=cp.asnumpy(initial),
        max_iterations=1,
        limit=0,
        max_delta=0,
        rng_seed=42,
        use_kl=False,
    )
    assert calls == 1
    expected = initial.copy()
    expected[..., 2] = observed[..., 2]
    np.testing.assert_allclose(actual, cp.asnumpy(expected), rtol=2e-6)


@pytest.mark.parametrize(
    "accepted,change,peak,reason",
    [
        (0, 2, 1000, "consensus_fraction"),
        (1, 2, 1000, None),
        (2, 2, 1000, None),
        (1000, 0.5, 1000, "relative_change"),
        (1000, 1, 1000, None),
        (1000, -2, 1000, None),
        (1, 0.5, 1000, "relative_change"),
        (1000, 1e-15, 1e-15, None),
        (1000, 5e-16, 5e-16, "relative_change"),
    ],
)
def test_gc_stopping_uses_prescribed_fraction_and_change_limits(
    cupy_gpu, accepted, change, peak, reason
):
    """Apply strict positive-consensus/absolute-change bounds and denominator floor."""
    from opm_processing.imageprocessing.rlgc import (
        GC_RELATIVE_CHANGE_LIMIT,
        GC_UPDATED_FRACTION_LIMIT,
        _gc_stopping_metrics,
    )

    xp = cupy_gpu
    current = xp.full(1000, peak, dtype=xp.float64)
    previous = current.copy()
    previous[0] -= change
    consensus = xp.zeros(1000)
    consensus[:accepted] = 1
    fraction, delta, actual = _gc_stopping_metrics(
        previous,
        current,
        consensus,
        GC_UPDATED_FRACTION_LIMIT,
        GC_RELATIVE_CHANGE_LIMIT,
    )
    assert GC_UPDATED_FRACTION_LIMIT == GC_RELATIVE_CHANGE_LIMIT == 0.001
    assert fraction == accepted / 1000
    assert delta == pytest.approx(abs(change) / max(peak, 1e-12), rel=2e-15)
    assert actual == reason
