"""Calibration values and analytical operands for independent operator tests."""

import json
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from tests.simulation.camera import Camera

CHANNELS_NM = (405, 488, 561, 637, 730)
SCAN_STEPS_UM = (0.4, 0.8, 1.2)


@dataclass(frozen=True)
class Microscope:
    """Optics, detector geometry and camera calibration; lengths are micrometers."""

    fine_spacing_um: float
    pixel_size_um: float
    scan_step_um: float
    angle_deg: float
    wavelength_um: float
    numerical_aperture: float
    pixel_samples: int
    psf_half_extent_zyx_um: tuple[float, float, float]
    camera: Camera
    psf_parameters: tuple[tuple[str, float], ...]
    psf_depth_um: float


def freeze_metadata(value):
    """Protect cached physical metadata without sharing mutable lists or mappings."""
    if isinstance(value, dict):
        return MappingProxyType(
            {key: freeze_metadata(item) for key, item in value.items()}
        )
    if isinstance(value, (tuple, list)):
        return tuple(freeze_metadata(item) for item in value)
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
    return value


@dataclass(frozen=True)
class AnalyticalCameraField:
    """Known analytical concentration on an immutable physical Cartesian grid."""

    axes: tuple[np.ndarray, ...]
    field: np.ndarray
    shape: tuple[int, int, int]
    center: tuple[float, float, float]


@pytest.fixture(scope="session")
def simulation_parameters():
    """Load the shared physical acquisition and specimen configuration."""
    return freeze_metadata(
        json.loads(
            (Path(__file__).resolve().parent / "configs/simulation.json").read_text()
        )
    )


@pytest.fixture(
    scope="session",
    params=["points", "sphere", "spheres", "siemens-star", "line-pairs"],
)
def optical_scene(request, simulation_parameters):
    """Share one full-size, read-only Cartesian specimen across optical settings."""
    from tests.simulation.lab_scene import make_lab_scene

    scene = make_lab_scene(request.param, simulation_parameters)
    scene.density.setflags(write=False)
    return scene


@pytest.fixture(
    scope="package",
    params=[
        pytest.param((step, profile, nm), id=f"{step}-{profile}-{nm}")
        for step in SCAN_STEPS_UM
        for profile in ("uniform", "edge-taper", "edge-taper-dip")
        for nm in CHANNELS_NM
    ],
)
def optical_plane(request, optical_scene, simulation_parameters):
    """Share one full-field rate image across optical and camera tests."""
    from scipy.fft import set_workers

    from tests.simulation.optics import optical_scan

    step, profile, nm = request.param
    with set_workers(4):
        plane = next(
            optical_scan(
                optical_scene,
                simulation_parameters,
                excitation_nm=nm,
                emission_nm=nm,
                profile=profile,
                scan_step_um=step,
                scan_indices=(1,),
                source_rate_per_ms=simulation_parameters["optics"][
                    "source_rate_per_ms"
                ],
            )
        )
    plane.photons_per_ms.setflags(write=False)
    return step, plane


@pytest.fixture(scope="session")
def camera_calibration(simulation_parameters):
    """Use the ORCA-Fusion BT readout calibration and sensor region."""
    return Camera(
        **simulation_parameters["microscope"]["camera"],
        shape_yx=simulation_parameters["camera_shape_yx"],
    )


@pytest.fixture(scope="session")
def microscope_parameters(simulation_parameters, camera_calibration):
    """Provide immutable microscope settings from the shared acquisition calibration."""
    options = dict(simulation_parameters["microscope"], camera=camera_calibration)
    options["psf_half_extent_zyx_um"] = tuple(options["psf_half_extent_zyx_um"])
    return Microscope(**options)


@pytest.fixture
def optical_psf(microscope_parameters, production_psf_parameters):
    """Use the production kernel for the solver's convolution and adjoint checks."""
    from opm_processing.imageprocessing.opmpsf import generate_skewed_psf

    p = microscope_parameters
    kernel = generate_skewed_psf(
        p.wavelength_um,
        p.pixel_size_um,
        p.scan_step_um,
        p.angle_deg,
        parameters=production_psf_parameters,
    )
    return (kernel / kernel.sum()).astype(np.float32)


@pytest.fixture(scope="session")
def ideal_photon_camera(camera_calibration):
    """Use the shared camera digitizer for ideal, unsigned photon observations."""
    return replace(
        camera_calibration, read_noise_e=0, electrons_per_adu=1, offset_adu=0
    )


@pytest.fixture
def camera_adc_case(mean, noise, camera_calibration):
    """Compare calibrated pixel draws with independent exact ADC moments."""
    from tests.simulation.camera import digitize
    from tests.simulation.camera_statistics import adc_moments

    camera = replace(camera_calibration, read_noise_e=noise)
    raw = digitize(
        np.full(1_000_000, float(mean)), camera, seed=637 if mean == 0 else 31
    )
    return SimpleNamespace(raw=raw, camera=camera, moments=adc_moments(mean, camera))


@pytest.fixture
def measured_psf_calibration(tmp_path, psf_format):
    """Persist prescribed normalized calibration pixels through actual file writers."""
    import tifffile

    path = tmp_path / f"measured_psf.{psf_format}"
    kernel = np.arange(1, 28, dtype=np.float32).reshape(3, 3, 3)
    kernel /= kernel.sum()

    write = (
        partial(np.save, path)
        if psf_format == "npy"
        else partial(tifffile.imwrite, path, photometric="minisblack", metadata=None)
    )
    write(kernel)
    return SimpleNamespace(path=path, kernel=kernel, write=write)


@pytest.fixture
def uniform_response_case(scan_planes, detector_shape):
    """Share prescribed constant fluorescence and an asymmetric detector response."""
    from scipy import ndimage

    response = np.broadcast_to(
        np.tile(np.array((0.25, 0.5, 1, 2), np.float32), detector_shape[1] // 4),
        detector_shape,
    )
    truth = np.full((scan_planes, *response.shape), 1200, np.float32)
    psf = np.ones((1 if scan_planes == 1 else 3, 3, 3), np.float32)
    psf /= psf.sum()
    measured = ndimage.convolve(truth, psf, mode="reflect") * response
    return SimpleNamespace(response=response, truth=truth, psf=psf, measured=measured)


@pytest.fixture(scope="session")
def linear_camera_field():
    """Known concentration ramp, with an even row count and shifted XYZ origin."""
    axes = tuple(np.linspace(-5, 5, 101) for _ in range(3))
    z, y, x = np.meshgrid(*axes, indexing="ij", sparse=True)
    return AnalyticalCameraField(
        axes=freeze_metadata(axes),
        field=freeze_metadata(100 + 2 * x + 3 * y + 5 * z),
        shape=(7, 12, 9),
        center=(0.03, -0.12, 0.21),
    )


@pytest.fixture(scope="session")
def quadratic_camera_field():
    """Share a quadratic irradiance with a known trilinear interpolation bound."""
    axes = tuple(np.arange(-40, 41) * 0.0025 for _ in range(3))
    z, y, x = np.meshgrid(*axes, indexing="ij", sparse=True)
    return AnalyticalCameraField(
        axes=freeze_metadata(axes),
        field=freeze_metadata(10 + 2 * x**2 + y**2 + z**2),
        shape=(1, 1, 1),
        center=(0, 0, 0),
    )


@pytest.fixture
def discrete_optical_case(factor, nonuniform):
    """Blur a prescribed positive 3D object for full and tiled operator units."""
    from scipy import ndimage

    scan, row, column = np.indices((31, 24, 26), dtype=float)
    truth = (
        100 + 50 * np.cos(scan / 3) ** 2 + 30 * np.sin((row + column) / 4) ** 2
    ).astype(np.float32)
    psf = np.arange(1, 28, dtype=np.float32).reshape(3, 3, 3)
    psf /= psf.sum()
    response = (
        np.broadcast_to(np.linspace(0.3, 2, truth.shape[-1]), truth.shape[-2:])
        if nonuniform
        else np.ones(truth.shape[-2:])
    )
    boundary = "reflect" if factor is None else "constant"
    expectation = ndimage.convolve(truth, psf, mode=boundary) * response
    measured = expectation if factor is None else expectation[::factor]
    return SimpleNamespace(
        measured=measured.astype(np.float32),
        psf=psf,
        response=response,
        truth=truth,
        expectation=expectation,
    )


@pytest.fixture
def production_psf_parameters(microscope_parameters):
    """Provide explicit optical support and taper calibration for generated kernels."""
    microscope = microscope_parameters
    return {
        "lens": dict(microscope.psf_parameters, NA=microscope.numerical_aperture),
        "skewed_depth_um": 0.0,
        "projection_depth_um": 0.0,
        "projection_nz": 3,
        "projection_dz_um": microscope.fine_spacing_um,
        "projection_nxy": 15,
        "taper_sigma_px_3d": 4.0,
        "taper_sigma_px_2d": 4.0,
        "depth_scale_um": 100.0,
        "depth_width_scale": 4.0,
        "support_fwhms": 4.0,
        "grid_oversampling": 2,
    }
