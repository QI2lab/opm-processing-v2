"""Detector response and calibrated intensities in the reconstruction operator."""

import importlib
from contextlib import nullcontext

import numpy as np
import pytest
from scipy.special import kl_div


@pytest.mark.unit
@pytest.mark.parametrize("use_kl,factor", [(True, 1), (False, 1), (True, 2)])
def test_mirror_response_tracks_haloed_chunks(cupy_gpu, use_kl, factor):
    """Varying sensitivity must recover uniform fluorescence across chunk boundaries."""
    from opm_processing.imageprocessing.rlgc import rlgc

    response = np.broadcast_to(
        np.arange(1, 18, dtype=np.float32)[:, None, None], (17, 8, 9)
    )
    result = rlgc(
        100 * response,
        np.ones((1, 1, 1), np.float32),
        detector_response=response,
        crop_scan=4,
        use_kl=use_kl,
        scan_upsample_factor=factor,
        boundary="reflect" if factor == 1 else "zero",
        max_iterations=2,
        verbose=0,
    )
    assert result[::factor].shape == response.shape
    np.testing.assert_allclose(result[::factor], 100, rtol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize(
    "factor,pad_yx,nonuniform,kl_history,read_noise,storage",
    [
        (None, True, True, True, 0, "gpu"),
        (None, True, True, True, 1.6, "gpu"),
        (None, True, True, True, 1.6, "host"),
        (None, False, True, True, 1.6, "gpu"),
        (None, False, True, True, 1.6, "host"),
        (None, True, False, True, 1.6, "gpu"),
        (None, True, True, False, 1.6, "gpu"),
        (1, True, True, True, 1.6, "gpu"),
        (1, True, True, True, 1.6, "host"),
        (3, True, True, True, 1.6, "gpu"),
        (3, True, True, True, 1.6, "host"),
        (3, True, True, False, 1.6, "host"),
    ],
    ids=[
        "photons",
        "read-noise",
        "host",
        "unpadded-yx",
        "host-unpadded-yx",
        "unity-response",
        "iteration-cap",
        "zero-boundary",
        "host-zero-boundary",
        "sparse3",
        "host-sparse3",
        "host-sparse3-iteration-cap",
    ],
)
def test_tiled_consensus_recovers_known_blurred_object(
    cupy_gpu,
    factor,
    pad_yx,
    nonuniform,
    kl_history,
    read_noise,
    storage,
    discrete_optical_case,
    production_forward_predictions,
):
    """Three GC updates reduce known-object camera loss on each storage layout."""
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    case = discrete_optical_case
    options = {
        "use_kl": kl_history,
        "max_iterations": 3,
        "limit": 0,
        "max_delta": 0,
        "detector_response": case.response,
        "read_noise": read_noise,
        "rng_seed": 42,
        "scan_upsample_factor": factor or 1,
        "boundary": "reflect" if factor is None else "zero",
        "pad_yx": pad_yx,
        "storage": storage,
    }
    for chunk in (None, 2):
        recovered = solver.rlgc(case.measured, case.psf, crop_scan=chunk, **options)
        assert recovered.shape == case.truth.shape
        measured = production_forward_predictions[-1]
        baseline = measured["baseline_prediction"]
        expected = case.expectation[:: (factor or 1)]
        assert (
            kl_div(expected, measured["prediction"]).sum()
            < kl_div(expected, baseline).sum()
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "scan_planes,detector_shape,crop_scan,storage,gpu_budget,allocator",
    [
        (1, (16, 4), 3, "gpu", None, None),
        (1, (16, 4), 3, "host", None, None),
        (7, (16, 4), 3, "gpu", None, None),
        (7, (16, 4), 3, "host", None, None),
        (7, (16, 4), 20, "gpu", None, None),
        (32, (256, 256), 3, "gpu", None, None),
        (32, (256, 256), 20, "gpu", None, None),
        (32, (256, 256), 20, "host", None, None),
        (32, (256, 256), 20, "gpu", 128 * 1024**2, "isolated"),
        (32, (256, 256), None, "gpu", 128 * 1024**2, "default"),
        (32, (256, 256), 20, "gpu", 128 * 1024**2, "late-isolated"),
    ],
    ids=[
        "single-plane",
        "host-single-plane",
        "short",
        "host-short",
        "whole-short",
        "small-chunks",
        "large-chunks",
        "host-large-chunks",
        "limited-cuda-pool",
        "limited-default-pool",
        "limited-after-first-update",
    ],
)
def test_nonuniform_response_preserves_uniform_fluorescence(
    cupy_gpu,
    scan_planes,
    crop_scan,
    detector_shape,
    storage,
    gpu_budget,
    allocator,
    monkeypatch,
    uniform_response_case,
):
    """Preserve known fluorescence while bounding actual per-chunk solver state."""
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    states = []
    plan_keys = set()
    iterate = solver._iterate_rlgc
    late_limit = allocator == "late-isolated"
    limited_after_update = failed_after_update = False

    def observe_state(observed, shape, *args, **kwargs):
        """Inspect real allocations and execute the unmodified numerical engine."""
        nonlocal failed_after_update
        cache = cupy_gpu.fft.config.get_plan_cache()
        if states and shape != states[-1][1]:
            assert plan_keys.isdisjoint(key for key, _ in cache)
        assert (cupy_gpu.get_array_module(observed) is np) == (storage == "host")
        try:
            result = iterate(observed, shape, *args, **kwargs)
        except cupy_gpu.cuda.memory.OutOfMemoryError:
            if late_limit:
                assert limited_after_update
                failed_after_update = True
            raise
        states.append((observed.shape, shape))
        # Keep keys alone: retaining plan objects would itself retain GPU memory.
        plan_keys.clear()
        plan_keys.update(key for key, _ in cache)
        return result

    monkeypatch.setattr(solver, "_iterate_rlgc", observe_state)

    case = uniform_response_case
    response, truth, psf, measured = case.response, case.truth, case.psf, case.measured
    restored = np.empty_like(truth)
    written = 0

    def collect_chunk(core, start, stop):
        """Consume actual finalized cores and require complete ordered coverage."""
        nonlocal written
        assert start == written
        assert core.shape == (stop - start, *truth.shape[1:])
        restored[start:stop] = core
        written = stop

    successful_crops = []
    pool = (
        cupy_gpu.get_default_memory_pool()
        if allocator == "default"
        else cupy_gpu.cuda.MemoryPool()
        if gpu_budget is not None
        else None
    )
    original_limit = pool.get_limit() if pool is not None else None
    if pool is not None:
        pool.set_limit(size=4 * gpu_budget if late_limit else gpu_budget)

    def limit_after_update(iteration, reconstruction):
        """Reduce the real allocator budget after a real reconstruction update."""
        nonlocal limited_after_update
        if not limited_after_update:
            assert iteration == 1
            limited_after_update = True
            pool.free_all_blocks()
            pool.set_limit(size=gpu_budget)

    allocator = (
        cupy_gpu.cuda.using_allocator(pool.malloc)
        if pool is not None
        else nullcontext()
    )
    try:
        with allocator:
            result = solver.rlgc(
                measured,
                psf,
                crop_scan=crop_scan,
                detector_response=response,
                verbose=0,
                storage=storage,
                on_successful_crop_scan=successful_crops.append,
                on_reconstructed_chunk=collect_chunk,
                callback=limit_after_update if late_limit else None,
            )
    finally:
        if pool is not None:
            assert pool.get_limit() == gpu_budget
            pool.free_all_blocks()
            pool.set_limit(size=original_limit)
    assert result is None
    if late_limit:
        assert limited_after_update and failed_after_update
    assert written == truth.shape[0]
    np.testing.assert_allclose(restored, truth, rtol=2e-6, atol=2e-3)
    (successful_crop,) = successful_crops
    if gpu_budget is not None:
        assert successful_crop < (scan_planes if crop_scan is None else crop_scan)
        assert len({shape for _, shape in states}) > 1
    chunk_shape = (
        min(scan_planes, successful_crop + 2 * psf.shape[0]),
        *detector_shape,
    )
    padding = solver._linear_fft_pad_width(chunk_shape, psf.shape)
    state_bound = tuple(n + sum(p) for n, p in zip(chunk_shape, padding, strict=True))
    # Short inputs can fit one haloed chunk. Larger inputs must still use
    # multiple bounded states, including after real allocation fallback.
    assert states
    if chunk_shape[0] < scan_planes:
        assert len(states) > 1
    assert all(
        np.all(np.asarray(observed) <= state_bound)
        and np.all(np.asarray(reconstruction) <= state_bound)
        for observed, reconstruction in states
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "scan_factor", [None, 1, 3], ids=["planar", "native", "refined"]
)
@pytest.mark.parametrize("crop_scan", [None, 2], ids=["full", "chunked"])
def test_calibrated_input_preserves_subcount_intensity(
    cupy_gpu, scan_factor, crop_scan
):
    """Retain calibrated values and acquired-plane coordinates under identity optics."""
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")

    observed = np.broadcast_to(
        np.array((-0.4, 31.9, 64.1, 80000.2), np.float32), (8, 4)
    )
    expected = np.broadcast_to(np.array((0, 31.9, 64.1, 80000.2), np.float32), (8, 4))
    psf = np.ones((1, 1), np.float32)
    if scan_factor is not None:
        # Distinct planes expose a shifted chunk or sampling phase while
        # retaining the original calibrated-count range and float32 bound.
        observed = np.linspace(0.5, 1, 11, dtype=np.float32)[:, None, None] * observed
        target = np.zeros(((observed.shape[0] - 1) * scan_factor + 1, 8, 4), np.float32)
        target[::scan_factor] = np.maximum(observed, 0)
        expected = target
        psf = psf[None]
    actual = solver.rlgc(
        observed,
        psf,
        crop_scan=crop_scan,
        scan_upsample_factor=scan_factor or 1,
        boundary="reflect" if scan_factor is None else "zero",
        gradient_consensus=False,
        max_iterations=1,
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=0.02)
