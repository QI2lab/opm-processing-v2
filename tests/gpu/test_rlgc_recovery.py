"""Original point, planar, camera-noise and dim-background recovery checks."""

import importlib

import numpy as np
import pytest
from scipy import ndimage
from skimage.metrics import normalized_root_mse

from opm_processing.imageprocessing.camera import camera_correct


@pytest.mark.unit
def test_rlgc_gpu_deconvolution_improves_synthetic_point_sample(cupy_gpu, monkeypatch):
    """End-to-end GPU deconvolution must improve recovery of point emitters."""
    del cupy_gpu  # The fixture has already proved that device 0 executes CUDA.
    rlgc = importlib.import_module("opm_processing.imageprocessing.rlgc")
    rng = np.random.default_rng(31)

    zz, yy, xx = np.mgrid[-2:3, -3:4, -3:4]
    psf = np.exp(-(zz**2 / 1.1**2 + yy**2 / 2.0**2 + xx**2 / 2.0**2) / 2)
    psf = (psf / psf.sum()).astype(np.float32)
    truth = np.zeros((9, 35, 37), dtype=np.float32)
    truth[2, 9, 10] = 1800
    truth[4, 18, 27] = 2400
    truth[6, 26, 17] = 2100
    noiseless = ndimage.convolve(truth, psf, mode="reflect")
    observed = rng.poisson(noiseless + 0.25).astype(np.float32)

    restored = rlgc.rlgc(
        observed,
        psf,
        gpu_id=0,
        rng_seed=17,
        limit=0.02,
        max_delta=0.005,
        release_memory=False,
    )

    assert restored.shape == truth.shape
    assert restored.dtype == np.float32
    assert np.isfinite(restored).all()
    assert restored.min() >= -1e-4

    assert normalized_root_mse(truth, restored) < 0.85 * normalized_root_mse(
        truth, observed
    )
    # Shape recovery alone can conceal a factor-of-two photon gain.
    np.testing.assert_allclose(restored.sum(), observed.sum(), rtol=0.1)
    assert np.mean((restored - truth) ** 2) < np.mean((observed - truth) ** 2)
    rlgc.clear_rlgc_caches(clear_memory_pool=True)

    split = rlgc._split_calibrated_counts
    calls = 0

    def permute_halves(*args, **kwargs):
        """Relabel actual count halves without changing their values or RNG draws."""
        nonlocal calls
        halves = split(*args, **kwargs)
        calls += 1
        return halves[::-1] if calls % 2 else halves

    monkeypatch.setattr(rlgc, "_split_calibrated_counts", permute_halves)
    permuted = rlgc.rlgc(
        observed, psf, gpu_id=0, rng_seed=17, limit=0.02, max_delta=0.005
    )
    assert calls > 2
    np.testing.assert_allclose(permuted, restored, rtol=1e-6, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("scan_planes", [1, 5])
def test_rlgc_preserves_smooth_low_count_background(cupy_gpu, scan_planes):
    """Local stopping must preserve resolved background instead of flat patches."""
    rlgc = importlib.import_module("opm_processing.imageprocessing.rlgc")
    yy, xx = np.mgrid[:64, :96]
    background = 1.5 + 0.3 * np.sin(2 * np.pi * xx / 96)
    background += 0.15 * np.cos(2 * np.pi * yy / 64)
    truth = np.broadcast_to(background, (scan_planes, 64, 96)).astype(np.float32)
    zz, py, px = np.mgrid[-1:2, -5:6, -5:6]
    psf = np.exp(-(zz**2 + (py**2 + px**2) / 2.5**2) / 2)
    if scan_planes == 1:
        psf = psf[1:2]
    psf = (psf / psf.sum()).astype(np.float32)
    observed = ndimage.convolve(truth, psf, mode="reflect")

    restored = rlgc.rlgc(observed, psf, max_delta=0.1)

    assert np.isfinite(restored).all()
    assert restored.min() >= 0
    assert float(np.sqrt(np.mean((restored - truth) ** 2))) < 0.04
    assert np.mean(np.abs(restored - observed.mean()) < 1e-5) < 0.001
    np.testing.assert_allclose(restored.mean(), truth.mean(), rtol=0.01)


@pytest.mark.unit
@pytest.mark.parametrize(
    "read_noise_e", [0.7, 1.0, 1.6], ids=["ultra-quiet", "standard", "fast"]
)
def test_rlgc_recovers_dim_emitter_with_camera_noise(cupy_gpu, read_noise_e):
    """Recover a known emitter across calibrated camera-noise realizations.

    Parameters
    ----------
    cupy_gpu
        Fixture requiring a working CUDA device.
    read_noise_e : float
        RMS electron read noise before ADC conversion. Three independent shot
        and read-noise draws check individual object error, concentration and
        absolute fluorescence, then the mean differential fluorescence.
    """
    rlgc = importlib.import_module("opm_processing.imageprocessing.rlgc")
    flux_ratios = []
    for seed in (7, 31, 83):
        rng = np.random.default_rng(seed)
        zz, yy, xx = np.mgrid[-3:4, -6:7, -6:7]
        psf = np.exp(
            -0.5 * ((zz / 1.2) ** 2 + ((yy + 2 * zz) / 2) ** 2 + (xx / 2) ** 2)
        )
        psf = (psf / psf.sum()).astype(np.float32)
        truth = np.zeros((9, 48, 64), dtype=np.float32)
        truth[4, 24, 32] = 100
        # Hamamatsu C15440-20UP: 0.24 electrons/ADU, 100 ADU offset,
        # 0.7/1.0/1.6 electrons RMS read noise across the three scan modes.
        # See the manufacturer's
        # ORCA-Fusion/ORCA-Fusion BT technical note, specifications, page 15:
        # https://www.hamamatsu.com/content/dam/hamamatsu-photonics/sites/documents/99_SALES_LIBRARY/sys/SCAS0138E_C14440-20UP_tec.pdf
        # Shot noise acts on electrons before ADC conversion. Multiplying a
        # Poisson draw by 0.24 instead would incorrectly reduce its variance.
        background_electrons = rng.poisson(1.5, truth.shape)
        background_electrons = background_electrons + rng.normal(
            0, read_noise_e, truth.shape
        )
        injected = rng.poisson(ndimage.convolve(truth, psf, mode="reflect")).astype(
            np.float32
        )

        def calibrate_camera(electrons):
            """Digitize electron charge, then apply the pipeline's camera calibration."""
            adu = np.clip(np.rint(100 + electrons / 0.24), 0, 65535).astype(np.uint16)
            return np.maximum(camera_correct(adu, 100, 0.24), 0)

        background = calibrate_camera(background_electrons)
        observed = calibrate_camera(background_electrons + injected)
        restored_background = rlgc.rlgc(
            background, psf, rng_seed=seed, read_noise=read_noise_e, max_iterations=60
        )
        restored = rlgc.rlgc(
            observed, psf, rng_seed=seed, read_noise=read_noise_e, max_iterations=60
        )
        response = restored - restored_background

        # Score the complete estimate against the expected object, not a sampled
        # noise realization. Paired subtraction below cancels retained background
        # grain and cannot establish whole-image reconstruction accuracy by itself.
        expected_object = truth.astype(np.float64) + 1.5
        observed_mse = np.mean((observed - expected_object) ** 2)
        restored_mse = np.mean((restored - expected_object) ** 2)
        assert restored_mse < observed_mse, {
            "restored_mse": restored_mse,
            "observed_mse": observed_mse,
        }
        assert np.mean((restored_background.astype(np.float64) - 1.5) ** 2) < np.mean(
            (background.astype(np.float64) - 1.5) ** 2
        )

        # Paired background subtraction isolates the response to the known emitter.
        # The core contains the emitter's true location, so useful deconvolution
        # must move signal into it. A no-op cannot pass this strict improvement.
        core = (slice(3, 6), slice(22, 27), slice(30, 35))
        # Compare concentration with the actually measured blurred signal. Keep
        # the flux bound against the injected electron count, including any signal
        # lost during camera calibration's clipping of negative measurements.
        measured_signal = observed - background
        core_gain = float(response[core].sum() / measured_signal[core].sum())
        flux_ratio = float(response.sum() / injected.sum())
        assert core_gain > 1.0, {"core_gain": core_gain, "flux_ratio": flux_ratio}
        flux_ratios.append(flux_ratio)
        np.testing.assert_allclose(restored.sum(), observed.sum(), rtol=0.01)
        np.testing.assert_allclose(
            restored_background.sum(), background.sum(), rtol=0.01
        )
        assert np.isfinite(restored).all()
        assert restored.min() >= 0
    # Independently stopped nonlinear reconstructions need not conserve the
    # flux of their difference for each draw. Check its expected response
    # across realizations, without fitting a gain to any reconstruction.
    np.testing.assert_allclose(np.mean(flux_ratios), 1.0, rtol=0.2)


@pytest.mark.unit
@pytest.mark.parametrize("singleton_z", [False, True])
def test_rlgc_2d_recovers_points_using_central_psf(
    cupy_gpu, planar_point_model, singleton_z
):
    """Run the real wrapper and solver against independently blurred YX truth."""
    rlgc = importlib.import_module("opm_processing.imageprocessing.rlgc")
    truth, central, skewed_psf = planar_point_model
    observed = (
        np.random.default_rng(31)
        .poisson(ndimage.convolve(truth, central, mode="reflect") + 0.25)
        .astype(np.float32)
    )
    if singleton_z:
        observed = observed[None]
        truth = truth[None]
    restored = rlgc.rlgc(observed, skewed_psf, limit=0.02, max_delta=0.005)
    assert restored.shape == truth.shape
    assert restored.dtype == np.float32
    assert np.mean((restored - truth) ** 2) < np.mean((observed - truth) ** 2)
    np.testing.assert_allclose(restored.sum(), observed.sum(), rtol=0.1)
    np.testing.assert_array_equal(
        np.unravel_index(np.argmax(restored), restored.shape),
        np.unravel_index(np.argmax(truth), truth.shape),
    )


@pytest.mark.unit
def test_chunked_deskew_with_gpu_deconvolution_improves_ground_truth(
    cupy_gpu,
    hollow_shell_deskew,
    small_cpu_kernels,
    monkeypatch,
):
    """Retain shell correlation and wall-width recovery after chunked RLGC."""
    from scipy.signal import peak_widths

    from opm_processing.imageprocessing.opmtools import (
        deskew_coverage,
        orthogonal_deskew,
    )

    case = hollow_shell_deskew
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    reconstruct = solver._rlgc_once
    chunks = []

    def observe_chunk(image, psf, *args, **kwargs):
        """Observe actual solver calls without changing any numerical result."""
        chunks.append(image.shape)
        return reconstruct(image, psf, *args, **kwargs)

    monkeypatch.setattr(solver, "_rlgc_once", observe_chunk)
    recovered = solver.rlgc(case.observed, case.psf, crop_scan=5)
    assert len(chunks) > 1
    baseline, actual = (
        orthogonal_deskew(volume, **case.geometry, downsample_factor=1)
        for volume in (case.observed, recovered)
    )
    assert actual.shape == case.truth.shape
    support = np.broadcast_to(
        deskew_coverage(case.observed.shape, actual.shape, **case.geometry)[..., None]
        > 0,
        actual.shape,
    )
    correlations = [
        np.corrcoef(volume[support], case.truth[support])[0, 1]
        for volume in (baseline, actual)
    ]
    assert correlations[1] > correlations[0] + 0.01
    z, y = (round(value) for value in case.center[:2])
    wall = round(case.center[2] + case.radii[2])
    widths = []
    for volume in (case.truth, baseline, actual):
        profile = volume[z, y, wall - 5 : wall + 6]
        peak = int(np.argmax(profile))
        widths.append(peak_widths(profile, [peak], rel_height=0.5)[0][0])
    reference_width, baseline_width, recovered_width = widths
    assert recovered_width < baseline_width
    assert abs(recovered_width - reference_width) < abs(
        baseline_width - reference_width
    )
