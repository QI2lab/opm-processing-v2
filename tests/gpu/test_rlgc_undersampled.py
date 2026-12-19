"""Restored object, missing-plane and flux bounds from the original sparse tests."""

import importlib
import json

import numpy as np
import pytest
from scipy import signal
from scipy.interpolate import interp1d
from skimage.metrics import normalized_root_mse

from opm_processing.imageprocessing.opmpsf import get_skewed_coords


def _blur(truth, psf):
    """Form nonnegative expectations with independent SciPy linear convolution."""
    return np.maximum(signal.fftconvolve(truth.astype(np.float64), psf, mode="same"), 0)


@pytest.mark.unit
@pytest.mark.parametrize("factor", [3, 4])
@pytest.mark.parametrize("poisson", [False, True], ids=["noise_free", "photon_noise"])
def test_physical_full_and_undersampled_rl(
    cupy_gpu, reconstruction_psf, specimen, factor, poisson
):
    """Recover physical features and missing planes relative to full-data RL."""
    optical_psf = reconstruction_psf(0.61, 0.2)
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    truth, beads = specimen
    expectation = _blur(truth, optical_psf)
    rng = np.random.default_rng(610)
    full_data = rng.poisson(expectation) if poisson else expectation
    sparse_data = full_data[::factor].copy()
    kwargs = {"gradient_consensus": False, "max_iterations": 60, "max_delta": 0}
    dense = solver.rlgc(
        full_data, optical_psf, **kwargs, scan_upsample_factor=1, boundary="zero"
    )
    recovered = solver.rlgc(
        sparse_data, optical_psf, **kwargs, scan_upsample_factor=factor, boundary="zero"
    )
    center = optical_psf.shape[0] // 2
    coarse_psf = optical_psf[center % factor :: factor].copy()
    coarse_psf /= coarse_psf.sum()
    native = solver.rlgc(
        sparse_data, coarse_psf, **kwargs, scan_upsample_factor=1, boundary="zero"
    )
    native_interpolated = interp1d(np.arange(native.shape[0]), native, axis=0)(
        np.arange((native.shape[0] - 1) * factor + 1) / factor
    )
    baseline = interp1d(np.arange(sparse_data.shape[0]), sparse_data, axis=0)(
        np.arange((sparse_data.shape[0] - 1) * factor + 1) / factor
    )
    assert recovered.shape == truth.shape
    assert recovered.dtype == np.float32
    assert np.isfinite(recovered).all() and np.min(recovered) >= 0
    missing = np.arange(truth.shape[0]) % factor != 0
    reblurred = _blur(recovered, optical_psf)
    metrics = {
        "scan_step_um": 0.2 * factor,
        "dense_nrmse": normalized_root_mse(truth, dense),
        "undersampled_nrmse": normalized_root_mse(truth, recovered),
        "native_coarse_rl_nrmse": normalized_root_mse(truth, native_interpolated),
        "interpolation_nrmse": normalized_root_mse(truth, baseline),
        "difference_from_dense_rl": normalized_root_mse(dense, recovered),
        "missing_planes_nrmse": normalized_root_mse(truth[missing], recovered[missing]),
        "missing_planes_interpolation_nrmse": normalized_root_mse(
            truth[missing], baseline[missing]
        ),
        "missing_planes_reblur_nrmse": normalized_root_mse(
            expectation[missing], reblurred[missing]
        ),
        "dense_reblur_nrmse": normalized_root_mse(
            expectation, _blur(dense, optical_psf)
        ),
        "measured_planes_reblur_nrmse": normalized_root_mse(
            expectation[::factor], reblurred[::factor]
        ),
        "flux_ratio": float(recovered.sum() / truth.sum()),
    }
    xyz = get_skewed_coords(truth.shape, 0.115, 0.2, np.deg2rad(30))
    xyz = tuple(coordinate - coordinate.mean() for coordinate in xyz)
    errors = []
    for bead in beads:
        region = (
            sum(((coord - c) ** 2 for coord, c in zip(xyz, bead, strict=False)))
            < 0.6**2
        )
        mass = recovered * region
        centroid = np.array([np.sum(mass * coord) / mass.sum() for coord in xyz])
        truth_mass = truth * region
        truth_centroid = np.array(
            [np.sum(truth_mass * coord) / truth_mass.sum() for coord in xyz]
        )
        errors.append(float(np.linalg.norm(centroid - truth_centroid)))
    metrics["bead_centroid_errors_um"] = errors
    print(json.dumps(metrics))
    assert metrics["dense_nrmse"] < metrics["interpolation_nrmse"] * 0.8
    assert metrics["undersampled_nrmse"] < metrics["interpolation_nrmse"] * 0.9
    assert metrics["undersampled_nrmse"] < metrics["native_coarse_rl_nrmse"] * 0.95
    assert metrics["undersampled_nrmse"] < metrics["dense_nrmse"] * 1.6
    assert metrics["difference_from_dense_rl"] < 0.15
    assert (
        metrics["missing_planes_nrmse"]
        < metrics["missing_planes_interpolation_nrmse"] * 0.9
    )
    assert metrics["missing_planes_reblur_nrmse"] < 0.1
    assert metrics["measured_planes_reblur_nrmse"] < 0.1
    assert (
        metrics["measured_planes_reblur_nrmse"] < 1.25 * metrics["dense_reblur_nrmse"]
    )
    assert 0.95 < metrics["flux_ratio"] < 1.05
    assert max(errors) < 0.12


@pytest.mark.unit
def test_physical_gradient_consensus(cupy_gpu, reconstruction_psf, specimen):
    """Exercise the reused GC loop with photon noise and unmeasured planes."""
    optical_psf = reconstruction_psf(0.61, 0.2)
    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    truth, beads = specimen
    data = np.random.default_rng(32).poisson(_blur(truth, optical_psf))
    results = []
    for factor in (1, 3):
        reconstructed = solver.rlgc(
            data[::factor],
            optical_psf,
            max_iterations=60,
            scan_upsample_factor=factor,
            boundary="zero",
        )
        assert reconstructed.shape == truth.shape
        assert np.isfinite(reconstructed).all() and reconstructed.min() >= 0
        assert abs(reconstructed.sum() / truth.sum() - 1) < 0.1
        coordinates = get_skewed_coords(truth.shape, 0.115, 0.2, np.deg2rad(30))
        coordinates = tuple(value - value.mean() for value in coordinates)
        for bead in beads:
            region = (
                sum(
                    (value - center) ** 2
                    for value, center in zip(coordinates, bead, strict=True)
                )
                < 0.6**2
            )
            mass, reference = reconstructed * region, truth * region
            assert mass.sum() > 0
            centroid = np.array(
                [np.sum(mass * value) / mass.sum() for value in coordinates]
            )
            expected = np.array(
                [np.sum(reference * value) / reference.sum() for value in coordinates]
            )
            assert np.linalg.norm(centroid - expected) < 0.15
        assert normalized_root_mse(truth, reconstructed) < 0.9 * normalized_root_mse(
            truth,
            interp1d(np.arange(data[::factor].shape[0]), data[::factor], axis=0)(
                np.arange((data[::factor].shape[0] - 1) * factor + 1) / factor
            ),
        )
        results.append(reconstructed)
    assert normalized_root_mse(truth, results[1]) < 1.6 * normalized_root_mse(
        truth, results[0]
    )


@pytest.mark.unit
def test_sparse_optical_beads_recover_flux_and_predict_withheld_planes(
    cupy_gpu, complete_sparse_optical_volume, reconstruction_psf
):
    """Check acquisition-grid accuracy independently of disk writing and deskewing."""
    from opm_processing.imageprocessing.camera import camera_correct
    from tests.simulation.camera import digitize

    solver = importlib.import_module("opm_processing.imageprocessing.rlgc")
    case = complete_sparse_optical_volume
    truth, expectation, camera = case.truth, case.expectation, case.camera
    known_psf = reconstruction_psf(0.637, 0.4)
    raw = digitize(expectation[::2], camera, seed=637)
    photons = camera_correct(raw, camera.offset_adu, camera.electrons_per_adu)
    recovered = solver.rlgc(
        photons,
        known_psf,
        scan_upsample_factor=2,
        boundary="zero",
        read_noise=camera.read_noise_e,
    )
    assert recovered.shape == truth.shape
    baseline = interp1d(np.arange(photons.shape[0]), photons, axis=0)(
        np.arange((photons.shape[0] - 1) * 2 + 1) / 2
    )
    metrics = {
        "truth_nrmse": normalized_root_mse(truth, recovered),
        "interpolation_nrmse": normalized_root_mse(truth, baseline),
        "withheld_prediction_nrmse": normalized_root_mse(
            expectation[1::2], _blur(recovered, known_psf)[1::2]
        ),
        "flux_ratio": float(recovered.sum() / truth.sum()),
    }
    print(json.dumps(metrics))
    assert metrics["truth_nrmse"] < 0.9 * metrics["interpolation_nrmse"]
    assert metrics["withheld_prediction_nrmse"] < 0.2
    assert 0.9 < metrics["flux_ratio"] < 1.1


@pytest.mark.unit
@pytest.mark.parametrize(
    "axis,displacement", [("x", (0, 0, 12)), ("y", (8, 0, 0)), ("z", (-12, 24, 0))]
)
@pytest.mark.parametrize("photons_per_point", (10000, 100000))
@pytest.mark.parametrize("factor", (1, 3, 4), ids=("native", "sparse3", "sparse4"))
def test_native_gc_two_point_resolution(
    cupy_gpu, reconstruction_psf, axis, displacement, photons_per_point, factor
):
    """Preserve the original widest-pair flux and physical peak-position bounds."""
    from scipy.ndimage import map_coordinates
    from scipy.signal import find_peaks

    from opm_processing.imageprocessing.rlgc import rlgc

    psf = reconstruction_psf(0.637, 0.2)
    truth = np.zeros((73, 81, 49), np.float32)
    displacement = np.array(displacement)
    origin = np.array(truth.shape) // 2
    left = origin - displacement // 2
    right = left + displacement
    center = (left + right) / 2
    offset = displacement / 2
    truth[tuple(left)] = truth[tuple(right)] = photons_per_point
    expectation = _blur(truth, psf)
    observed = np.random.default_rng(31).poisson(expectation).astype(np.float32)
    recovered = rlgc(
        observed[::factor],
        psf,
        scan_upsample_factor=factor,
        boundary="reflect" if factor == 1 else "zero",
        max_iterations=60,
    )
    assert np.isfinite(recovered).all() and recovered.min() >= 0
    np.testing.assert_allclose(recovered.sum(), truth.sum(), rtol=0.1)
    physical_offset = np.array(
        (
            offset[2] * 0.115,
            offset[0] * 0.2 + offset[1] * 0.115 * np.cos(np.pi / 6),
            offset[1] * 0.115 * np.sin(np.pi / 6),
        )
    )
    separation = 2 * np.linalg.norm(physical_offset)
    positions = np.linspace(-2, 2, int(np.ceil(16 * np.max(np.abs(offset)))) + 1)
    distance = positions * separation / 2
    coordinates = center[:, None] + offset[:, None] * positions
    profile = map_coordinates(recovered, coordinates, order=1, mode="constant", cval=0)
    peaks, _ = find_peaks(profile)
    for expected in (-separation / 2, separation / 2):
        candidates = peaks[np.abs(distance[peaks] - expected) < separation / 4]
        assert candidates.size, (axis, factor, photons_per_point)
        actual = distance[candidates[np.argmax(profile[candidates])]]
        np.testing.assert_allclose(
            actual, expected, atol=separation / (2 * max(abs(offset))), rtol=0
        )
