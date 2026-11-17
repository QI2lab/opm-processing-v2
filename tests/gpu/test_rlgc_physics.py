"""Reconstruction physics using the shared fine-Cartesian camera forward model.

Numerical assertions use production operators, SciPy and the shared simulator.
"""

import importlib
import logging
from functools import partial
from itertools import pairwise

import numpy as np
import pytest
from scipy.interpolate import interp1d
from scipy.signal import fftconvolve
from scipy.special import kl_div

from opm_processing.imageprocessing.camera import camera_correct
from tests.simulation.camera import digitize

pytestmark = pytest.mark.unit


def test_scan_chunk_planner_accounts_for_all_channels_and_reuses_crop(
    cupy_gpu, monkeypatch
):
    """Plan from all optical supports once, without allocating a camera volume."""
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    shape = (10000, 256, 1900)
    psfs = ((3, 15, 9), (45, 3, 21))
    padding = solver._axis_linear_fft_padding
    calls = []

    def observe_padding(length, support, **kwargs):
        """Record optical support while executing the actual padding calculation."""
        calls.append((length, support))
        return padding(length, support, **kwargs)

    monkeypatch.setattr(solver, "_axis_linear_fft_padding", observe_padding)
    state = solver.RlgcChunkState()
    first = state.determine_once(shape, psfs)
    assert 1 <= first < shape[0]
    assert calls[:2] == [(256, 15), (1900, 21)]
    assert {support for _, support in calls[2:]} == {45}
    count = len(calls)
    assert state.determine_once(shape, psfs) == first
    assert len(calls) == count


def test_scan_chunk_planner_respects_caller_memory_limit(cupy_gpu):
    """Choose smaller scan crops when the actual CUDA pool budget is reduced."""
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    shape = (10000, 64, 64)
    psfs = ((3, 15, 9), (45, 3, 21))
    pool = cupy_gpu.get_default_memory_pool()
    original_limit = pool.get_limit()
    initial = solver.determine_rlgc_crop_scan(shape, psfs)
    try:
        pool.set_limit(size=pool.used_bytes() + 128 * 1024**2)
        limited = solver.determine_rlgc_crop_scan(shape, psfs)
    finally:
        pool.set_limit(size=original_limit)
    assert 1 <= limited < initial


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


@pytest.mark.parametrize("array_backend", ["gpu", "host"])
@pytest.mark.parametrize(
    "variance, observed_count, expected_multiplier",
    [(0, 90, 2), (4, 94, 2), (2.56, 0, 2.56 / 47.56)],
)
def test_full_data_rl_update_preserves_uniform_photon_rates(
    cupy_gpu,
    optical_psf,
    array_backend,
    variance,
    observed_count,
    expected_multiplier,
):
    """Apply the shared optical adjoint to analytically known uniform rates."""
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    xp = cupy_gpu if array_backend == "gpu" else np
    # A power-of-two constant field has only a DC Fourier coefficient. This
    # isolates scalar calibration arithmetic from mixed-radix FFT roundoff;
    # nonconstant optical-adjoint tests cover the general convolution operator.
    shape = tuple(1 << (2 * size).bit_length() for size in optical_psf.shape)
    convolution = solver._Convolution(optical_psf, shape)

    adjoint = partial(convolution, adjoint=True)
    observed = xp.full(shape, observed_count, dtype=xp.float32)
    denominator = xp.full(shape, 45 + variance, dtype=xp.float32)
    sensitivity = adjoint(xp.ones(shape, dtype=xp.float32))
    actual = solver._full_data_update(
        observed, denominator, adjoint, sensitivity, np.float32(variance)
    )
    first, second = solver._split_calibrated_counts(
        observed, xp.random.default_rng(42), np.float32(variance)
    )
    assert float(first.min()) >= 0 and float(second.min()) >= 0
    half_average = (
        adjoint(2 * first / denominator) + adjoint(2 * second / denominator)
    ) / (2 * sensitivity)
    np.testing.assert_allclose(
        cupy_gpu.asnumpy(half_average),
        cupy_gpu.asnumpy(actual),
        rtol=8 * np.finfo(np.float32).eps,
    )
    if array_backend == "gpu":
        actual = cupy_gpu.asnumpy(actual)
    np.testing.assert_allclose(
        actual, expected_multiplier, rtol=8 * np.finfo(np.float32).eps
    )


@pytest.mark.parametrize("factor", (None, 3), ids=("native", "sparse"))
@pytest.mark.parametrize("nonuniform", (True,))
@pytest.mark.parametrize("storage", ("gpu", "host"))
def test_gc_checkpoint_continues_same_optical_reconstruction(
    cupy_gpu, discrete_optical_case, camera_calibration, factor, nonuniform, storage
):
    """Resume the real optical inverse and random stream without repeated updates."""
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    case, camera = discrete_optical_case, camera_calibration
    observed = camera_correct(
        digitize(case.measured, camera, seed=31),
        camera.offset_adu,
        camera.electrons_per_adu,
    )
    options = {
        "scan_upsample_factor": factor or 1,
        "boundary": "reflect" if factor is None else "zero",
        "detector_response": case.response,
        "read_noise": camera.read_noise_e,
        "storage": storage,
    }
    steps = []
    state = solver._RlgcCheckpoint(slice(3, 7))
    solver._rlgc_once(
        observed,
        case.psf,
        _checkpoint=state,
        callback=lambda step, _: steps.append(step),
        **options,
    )
    assert state.first_kl_stop is not None
    assert state.iterations == state.first_kl_stop + 2
    assert isinstance(state.estimate, np.ndarray)
    if storage == "gpu":
        assert state.rng.bit_generator._state is None
        assert state.rng._binomial_state is None
    budget = state.iterations + 3
    resumed = solver._rlgc_once(
        observed,
        case.psf,
        _checkpoint=state,
        _finalize=True,
        max_iterations=budget,
        callback=lambda step, _: steps.append(step),
        **options,
    )
    uninterrupted = solver.rlgc(
        observed,
        case.psf,
        use_kl=False,
        limit=0,
        max_delta=0,
        max_iterations=budget,
        **options,
    )
    assert steps == list(range(1, budget + 1))
    np.testing.assert_array_equal(resumed, uninterrupted[state.retained_scan])
    assert state.estimate is state.rng is state.rng_buffers is None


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


@pytest.mark.parametrize("storage", ["host", "gpu"])
@pytest.mark.parametrize("normalize_psf", [True, False])
@pytest.mark.parametrize("boundary", ["reflect", "zero"])
def test_kl_preserves_finite_uniform_object(cupy_gpu, storage, normalize_psf, boundary):
    """KL rollback preserves object units at reflected and zero boundaries."""
    from opm_processing.imageprocessing.rlgc import rlgc

    measured = np.asarray([[[800, 1200, 800]]], dtype=np.float32)
    if boundary == "reflect":
        measured.fill(1200)
    if not normalize_psf:
        measured *= 3
    actual = rlgc(
        measured,
        np.ones((1, 1, 3), dtype=np.float32),
        boundary=boundary,
        storage=storage,
        normalize_psf=normalize_psf,
        max_iterations=100,
    )
    np.testing.assert_allclose(actual, 1200, rtol=2e-6, atol=2e-3)


@pytest.mark.parametrize("storage", ["host", "gpu"])
def test_gc_kl_scores_forward_prediction(
    cupy_gpu, storage, caplog, production_forward_predictions
):
    """Score Ax and restore the preceding iterate when both split KL scores rise."""
    from opm_processing.imageprocessing.rlgc import rlgc

    # Starting at M puts normalized x near both high-count data halves.
    # An RL step sharpens x away from M while bringing its blurred prediction
    # closer to M. Object KL and predicted-image KL therefore disagree here.
    initial = np.asarray([[[10000, 20000, 50000]]], dtype=np.float32)
    kernel = np.asarray([[[0.25, 0.5, 0.25]]], dtype=np.float32)
    steps = []
    actual = rlgc(
        initial,
        kernel,
        initial_estimate=initial,
        boundary="zero",
        storage=storage,
        max_iterations=4,
        limit=0,
        max_delta=0,
        rng_seed=42,
        callback=lambda number, values: steps.append(cupy_gpu.asnumpy(values).copy()),
    )
    assert len(steps) == 4
    assert not np.array_equal(steps[0], initial)
    np.testing.assert_array_equal(actual, steps[-1])
    prediction = production_forward_predictions[-1]
    assert (
        kl_div(initial, prediction["prediction"]).sum()
        < kl_div(initial, prediction["baseline_prediction"]).sum()
    )
    # Exercise termination with realizable optical data. The deliberately
    # incompatible data above distinguish prediction KL from object KL, but
    # their positive inverse need not reach a KL minimum.
    observed = fftconvolve(initial, kernel, mode="same").astype(np.float32)
    steps.clear()
    with caplog.at_level(logging.INFO, logger=__name__):
        actual = rlgc(
            observed,
            kernel,
            boundary="zero",
            storage=storage,
            max_iterations=100,
            limit=1,
            max_delta=1,
            rng_seed=42,
            logger=logging.getLogger(__name__),
            callback=lambda number, values: steps.append(
                cupy_gpu.asnumpy(values).copy()
            ),
        )
    assert any("stop=split_kl" in record.getMessage() for record in caplog.records)
    assert len(steps) >= 2
    np.testing.assert_array_equal(actual, steps[-2])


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


@pytest.mark.parametrize("factor", [1, 3, 4])
@pytest.mark.parametrize("crop_scan", [None, 5])
def test_optical_forward_adjoint_matches_scipy(
    cupy_gpu, optical_psf, aperiodic_registration_object, factor, crop_scan
):
    """Check the actual optical operator against independent CPU convolution."""
    cp = cupy_gpu
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    # Displace the calibrated optical origin by one scan sample to ensure the
    # adjoint test also detects using the unflipped, asymmetric PSF.
    psf = np.pad(optical_psf, ((2, 0), (0, 0), (0, 0)))
    psf /= psf.sum()
    shape = (31, 17, 19)
    selection = (slice(None, None, factor), slice(None), slice(None))
    obj = aperiodic_registration_object(shape, seed=34).astype(np.float32)
    measured = aperiodic_registration_object(obj[selection].shape, seed=35).astype(
        np.float32
    )
    obj /= obj.max()
    measured /= measured.max()
    pads = solver._linear_fft_pad_width(shape, psf.shape)
    padded_shape = tuple(n + sum(p) for n, p in zip(shape, pads, strict=False))
    core = solver._observed_region_slices(padded_shape, pads)
    convolve = solver._Convolution(psf, padded_shape, crop_scan=crop_scan)
    padded = cp.zeros(padded_shape, dtype=cp.float32)
    padded[core] = cp.asarray(obj)
    forward = cp.asnumpy(convolve(padded)[core])[selection]
    scattered_gpu = cp.zeros(shape, dtype=cp.float32)
    scattered_gpu[selection] = cp.asarray(measured)
    padded[core] = scattered_gpu
    adjoint = cp.asnumpy(convolve(padded, adjoint=True)[core])
    np.testing.assert_allclose(
        forward, fftconvolve(obj, psf, mode="same")[selection], rtol=2e-5, atol=2e-6
    )
    scattered = np.zeros(shape)
    scattered[selection] = measured
    np.testing.assert_allclose(
        adjoint, fftconvolve(scattered, np.flip(psf), mode="same"), rtol=2e-5, atol=2e-6
    )
    np.testing.assert_allclose(
        np.sum(forward * measured), np.sum(obj * adjoint), rtol=2e-6
    )


@pytest.mark.parametrize("factor", [1, 3, 4])
@pytest.mark.parametrize("nonuniform", [False])
def test_sparse_rl_matches_independent_cpu_updates(
    cupy_gpu, discrete_optical_case, factor, nonuniform
):
    """Retain the original three-update CPU parity bound with explicit initialization."""
    from opm_processing.imageprocessing.rlgc import rlgc

    measured, psf = discrete_optical_case.measured, discrete_optical_case.psf
    shape = ((measured.shape[0] - 1) * factor + 1, *measured.shape[1:])
    mask = np.zeros(shape)
    mask[::factor] = 1
    adjoint_psf = psf[::-1, ::-1, ::-1]
    sensitivity = fftconvolve(mask, adjoint_psf, mode="same")
    scattered = np.zeros(shape)
    scattered[::factor] = measured
    initial = fftconvolve(scattered, adjoint_psf, mode="same") / sensitivity
    expected = initial.copy()
    for _ in range(3):
        ratio = np.zeros(shape)
        ratio[::factor] = measured / fftconvolve(expected, psf, mode="same")[::factor]
        expected *= fftconvolve(ratio, adjoint_psf, mode="same") / sensitivity
    actual = rlgc(
        measured,
        psf,
        scan_upsample_factor=factor,
        boundary="zero",
        gradient_consensus=False,
        max_iterations=3,
        max_delta=0,
        initial_estimate=initial.astype(np.float32),
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("factor", [1, 3], ids=["native", "sparse3"])
def test_physical_specimens_reconstruct_independent_camera_data(
    cupy_gpu,
    physical_camera_sample,
    factor,
):
    """Reconstruct every historical specimen/dose/profile using its proper camera model."""
    from opm_processing.imageprocessing.rlgc import rlgc
    from tests.simulation.camera_likelihood import camera_log_likelihood
    from tests.simulation.forward_model import camera_psf

    case = physical_camera_sample
    observation = case.observation
    camera = observation.microscope.camera
    expected = observation.expectation
    kernel, _ = camera_psf(observation.microscope)
    measured = camera_correct(
        observation.raw[::factor], camera.offset_adu, camera.electrons_per_adu
    )
    np.maximum(measured, 0, out=measured)
    recovered = rlgc(
        measured,
        kernel,
        read_noise=camera.read_noise_e,
        scan_upsample_factor=factor,
        boundary="zero",
    )
    assert recovered.shape == expected.shape
    assert np.isfinite(recovered).all() and recovered.min() >= 0
    positions = np.arange(measured.shape[0]) * factor
    baseline = interp1d(positions, measured, axis=0)(np.arange(expected.shape[0]))
    predicted, blurred = (
        np.maximum(fftconvolve(volume, kernel, mode="same"), 0)
        for volume in (recovered, baseline)
    )
    source_error = kl_div(expected[case.source], predicted[case.source]).sum()
    baseline_error = kl_div(expected[case.source], blurred[case.source]).sum()
    assert np.isfinite([source_error, baseline_error]).all()
    assert source_error < baseline_error
    # Fixed truth-defined source apertures, bounded independently of reconstruction.
    source = np.flatnonzero(case.source)
    indices = source[
        np.linspace(0, source.size - 1, min(source.size, 20000), dtype=int)
    ]
    held_out = digitize(expected.ravel()[indices], camera, seed=case.seed + 1)
    score = camera_log_likelihood(
        held_out, predicted.ravel()[indices], camera
    ) - camera_log_likelihood(held_out, blurred.ravel()[indices], camera)
    assert score.sum() > 0


def test_generated_psf_camera_reconstruction(
    cupy_gpu,
    production_point_acquisition,
    camera_calibration,
):
    """Restore acquired and independent held-out camera likelihood comparisons."""
    from opm_processing.imageprocessing.camera import camera_correct
    from opm_processing.imageprocessing.rlgc import rlgc
    from tests.simulation.camera import digitize
    from tests.simulation.camera_likelihood import camera_log_likelihood

    case = production_point_acquisition
    expected, kernel = case.expectations[-1], case.kernels[3]
    raw = digitize(expected, camera_calibration, seed=42)
    calibrated = camera_correct(
        raw, camera_calibration.offset_adu, camera_calibration.electrons_per_adu
    )
    recovered = rlgc(
        calibrated,
        kernel,
        read_noise=camera_calibration.read_noise_e,
        boundary="zero",
        rng_seed=42,
    )
    assert np.isfinite(recovered).all() and recovered.min() >= 0
    prediction, baseline = (
        np.maximum(fftconvolve(volume, kernel, mode="same"), 0)
        for volume in (recovered, calibrated)
    )
    assert kl_div(expected, prediction).sum() < kl_div(expected, baseline).sum()
    held_out = digitize(expected, camera_calibration, seed=43)
    difference = camera_log_likelihood(
        held_out, prediction, camera_calibration
    ) - camera_log_likelihood(held_out, baseline, camera_calibration)
    assert difference.sum() > 0


@pytest.mark.parametrize("factor", [1, 3, 4], ids=["native", "sparse3", "sparse4"])
@pytest.mark.parametrize(
    "camera_mode", [False, True], ids=["photon_counts", "camera_adc"]
)
def test_native_gc_directional_rayleigh_pair(
    cupy_gpu,
    rayleigh_pair,
    camera_calibration,
    factor,
    camera_mode,
):
    """Retain first-minimum source spacing and native physical peak-position bounds."""
    from scipy.ndimage import map_coordinates
    from scipy.signal import find_peaks

    from opm_processing.imageprocessing.camera import camera_correct
    from opm_processing.imageprocessing.rlgc import rlgc
    from tests.simulation.camera import digitize

    case = rayleigh_pair
    expectation = case.expectation
    if camera_mode:
        expectation = expectation * (3000 / expectation.max())
        raw = digitize(expectation, camera_calibration, seed=31)
        calibrated = camera_correct(
            raw, camera_calibration.offset_adu, camera_calibration.electrons_per_adu
        )
    else:
        calibrated = np.random.default_rng(31).poisson(expectation).astype(np.float32)
    acquired = calibrated[::factor]
    recovered = rlgc(
        acquired,
        case.psf,
        scan_upsample_factor=factor,
        boundary="zero",
        read_noise=camera_calibration.read_noise_e if camera_mode else 0,
    )
    assert recovered.shape == expectation.shape
    assert np.isfinite(recovered).all() and recovered.min() >= 0
    positions = np.arange(acquired.shape[0]) * factor
    baseline = interp1d(positions, acquired, axis=0)(np.arange(positions[-1] + 1))
    predicted, blurred = (
        np.maximum(fftconvolve(volume, case.psf, mode="same"), 0)
        for volume in (recovered, baseline)
    )
    assert kl_div(expectation, predicted).sum() < kl_div(expectation, blurred).sum()
    if factor == 1:
        positions = np.linspace(-2, 2, int(np.ceil(16 * max(abs(case.offset)))) + 1)
        distance = positions * case.separation / 2
        center = (np.array(expectation.shape) - 1) / 2
        coordinates = center[:, None] + case.offset[:, None] * positions
        profile = map_coordinates(
            recovered, coordinates, order=1, mode="constant", cval=0
        )
        peaks, _ = find_peaks(profile)
        for expected in (-case.separation / 2, case.separation / 2):
            candidates = peaks[abs(distance[peaks] - expected) < case.separation / 4]
            assert candidates.size, (case.axis, camera_mode)
            actual = distance[candidates[np.argmax(profile[candidates])]]
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=0,
                atol=case.separation / (2 * max(abs(case.offset))),
            )


@pytest.mark.parametrize("factor", [None, 3], ids=["native", "sparse3"])
@pytest.mark.parametrize("nonuniform", [True])
def test_fft_tiling_preserves_rlgc_updates(
    cupy_gpu, discrete_optical_case, factor, nonuniform
):
    """Retain the old full/tiled bound when only convolution layout changes."""
    from opm_processing.imageprocessing.rlgc import _rlgc_once

    case = discrete_optical_case
    options = {
        "storage": "host",
        "detector_response": case.response,
        "scan_upsample_factor": factor or 1,
        "boundary": "reflect" if factor is None else "zero",
        "max_iterations": 3,
        "use_kl": False,
        "limit": 0,
        "max_delta": 0,
        "rng_seed": 42,
    }
    full = _rlgc_once(case.measured, case.psf, crop_scan=None, **options)
    tiled = _rlgc_once(case.measured, case.psf, crop_scan=5, **options)
    np.testing.assert_allclose(tiled, full, rtol=2e-4, atol=2e-3)


@pytest.mark.parametrize("factor", (1, 3), ids=("native", "sparse3"))
@pytest.mark.parametrize(
    "noisy_extended_scene,crop_scan",
    [
        pytest.param(
            (kind, profile, budget, layout),
            crop,
            id=f"{kind}-{profile}-dose{budget}-{layout}{crop or 50}",
        )
        for kind, budget, profile, tile_crop in (
            ("line-pairs", 0, "uniform", 29),
            ("line-pairs", 1, "edge-taper", 39),
            ("line-pairs", 2, "uniform", 39),
            ("sphere", 0, "edge-taper", 39),
            ("sphere", 1, "uniform", 29),
            ("sphere", 2, "edge-taper", 29),
        )
        for layout, crop in (("whole", None), ("tiled", tile_crop))
    ],
    indirect=["noisy_extended_scene"],
    scope="session",
)
def test_tiled_gc_recovers_noisy_extended_objects_without_rl_noise(
    cupy_gpu,
    noisy_extended_scene,
    factor,
    crop_scan,
    caplog,
    production_forward_predictions,
    monkeypatch,
):
    """Check KL-selected source recovery and vacuum noise against iteration-matched RL."""
    import re

    from ryomen import Slicer

    from opm_processing.imageprocessing.rlgc import rlgc
    from tests.simulation.forward_model import camera_psf

    microscope, expectation, raw, source, dark = noisy_extended_scene
    assert raw.shape == (50 if crop_scan is None else 200, 256, 1900)
    psf, _ = camera_psf(microscope)
    camera = microscope.camera
    observed = camera_correct(
        raw[::factor], camera.offset_adu, camera.electrons_per_adu
    )
    # Sparse acquisition ends at native plane 48 or 198. Preserve the original
    # physical origin and compare only the fine grid between acquired endpoints.
    fine_scan = (observed.shape[0] - 1) * factor + 1
    expectation, source, dark = (
        array[:fine_scan] for array in (expectation, source, dark)
    )
    assert fine_scan == raw.shape[0] - (factor == 3)
    assert observed.size >= 1_000_000
    options = {
        "crop_scan": source.shape[0] if crop_scan is None else crop_scan,
        "scan_upsample_factor": factor,
        "boundary": "reflect" if factor == 1 else "zero",
        "read_noise": camera.read_noise_e,
    }
    logger = logging.getLogger(__name__)
    caplog.set_level(logging.INFO, logger=__name__)
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    slicers = []

    def observe_slicer(*args, **kwargs):
        """Record the real Ryomen layout without replacing its crops."""
        result = Slicer(*args, **kwargs)
        slicers.append((kwargs["crop_size"], kwargs["overlap"], len(result)))
        return result

    with monkeypatch.context() as execution:
        execution.setattr(solver, "Slicer", observe_slicer)
        recovered = rlgc(observed, psf, logger=logger, **options)
    assert recovered.shape == source.shape
    measured = production_forward_predictions[-1]
    chunks = measured["chunks"]
    messages = "\n".join(
        record.getMessage() for record in caplog.records if record.name == __name__
    )
    stops = re.findall(r"stop=([^ ]+) iterations=(\d+)", messages)
    assert stops and {reason for reason, _ in stops} == {
        "split_kl" if crop_scan is None else "shared_split_kl"
    }
    iterations = {int(number) for _, number in stops}
    assert len(iterations) == 1
    iterations = iterations.pop()
    retained = sorted(
        {
            (int(start), int(stop))
            for start, stop in re.findall(
                r"retained_fine_scan=\[(\d+):(\d+)\]", messages
            )
        }
    )
    boundaries = {stop for _, stop in retained if stop < source.shape[0]}
    if crop_scan is not None:
        ((crop, overlap, count),) = slicers
        assert iterations == max(record["first_kl_stop"] for record in chunks)
        assert count >= 3 and 3 <= len(chunks) <= count
        assert crop[0] < observed.shape[0]
        # Ryomen plans scan coordinates on a 1x1 proxy; the solver still
        # receives full camera YX, checked against its actual observations below.
        assert crop[1:] == (1, 1) and overlap[0] > 0
        assert retained[0][0] == 0 and retained[-1][1] == source.shape[0]
        assert all(left[1] == right[0] for left, right in pairwise(retained))
        assert sum(source[b - 1].any() and source[b].any() for b in boundaries) >= 2
        assert retained[-1][1] - retained[-1][0] < retained[0][1] - retained[0][0]
    else:
        assert not slicers and len(chunks) == 1
    for record in chunks:
        assert record["updates"] == list(range(1, len(record["updates"]) + 1))
        assert iterations <= len(record["updates"]) <= iterations + 2
        assert 1 <= record["visits"] <= 2
        assert record["shared"] == (crop_scan is not None)
        if crop_scan is not None:
            # Native observations include their reflected computational halo;
            # sparse observations retain only actual camera samples.
            object_scan = record["object_shape"][0]
            assert object_scan < source.shape[0]
            if factor == 1:
                pads = solver._linear_fft_pad_width(
                    (crop[0], *observed.shape[1:]), psf.shape
                )
                assert object_scan <= crop[0] + sum(pads[0])
                assert record["observed_shape"][1:] == tuple(
                    size + sum(pad)
                    for size, pad in zip(observed.shape[1:], pads[1:], strict=True)
                )
            else:
                assert record["observed_shape"][0] <= crop[0] + 1
                assert record["observed_shape"][1:] == observed.shape[1:]
                assert object_scan <= crop[0] * factor + 1
            assert record["object_shape"][1:] == record["observed_shape"][1:]
    # Nearest acquired samples on either side, including every refined-grid
    # phase. PSF-support neighborhoods overlap throughout these small chunks.
    interface = np.zeros(source.shape[0], dtype=bool)
    for boundary_index in boundaries:
        interface[boundary_index - factor : boundary_index + factor] = True
    logger.info(
        "crop_scan=%s shape=%s psf_shape=%s boundaries=%s iterations=%d",
        crop_scan,
        source.shape,
        psf.shape,
        sorted(boundaries),
        iterations,
    )
    ordinary = rlgc(
        observed,
        psf,
        gradient_consensus=False,
        use_kl=False,
        max_iterations=iterations,
        limit=0,
        max_delta=0,
        **options,
    )
    predicted = measured["prediction"]
    baseline_prediction = measured["baseline_prediction"]
    aperture = source[::factor]
    regions = (
        (("source", np.ones(source.shape[0], dtype=bool)),)
        if crop_scan is None
        else (("interface", interface), ("interior", ~interface))
    )
    for name, scan_mask in regions:
        region = aperture & scan_mask[::factor, None, None]
        assert region.any(), name
        true = expectation[::factor][region]
        actual = predicted[region]
        blurred = baseline_prediction[region]
        gc_error = kl_div(true, actual).sum(dtype=np.float64)
        baseline_error = kl_div(true, blurred).sum(dtype=np.float64)
        logger.info(
            "crop_scan=%s region=%s acquired_samples=%d kl_gc=%.9g kl_baseline=%.9g bias_e=%.9g rmse_e=%.9g",
            crop_scan,
            name,
            region.sum(),
            gc_error,
            baseline_error,
            np.mean(actual - true, dtype=np.float64),
            np.sqrt(np.mean((actual - true) ** 2, dtype=np.float64)),
        )
        assert gc_error < baseline_error, (name, gc_error, baseline_error)
    for phase in range(factor):
        aperture = source[phase::factor]
        assert aperture.any()
        background = dark[phase::factor]
        assert background.any()
        gc_noise = np.std(recovered[phase::factor][background], dtype=np.float64)
        rl_noise = np.std(ordinary[phase::factor][background], dtype=np.float64)
        logger.info(
            "phase=%d dark_std_gc=%.6g dark_std_rl=%.6g",
            phase,
            gc_noise,
            rl_noise,
        )
        assert gc_noise <= rl_noise, (phase, gc_noise, rl_noise)
