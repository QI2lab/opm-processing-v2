"""Shared simulation settings and complete scans for each target and ROI."""

import json
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from tests.simulation.camera import Camera

GEOMETRIES = ("points", "sphere", "spheres", "siemens-star", "line-pairs")
CHANNELS_NM = (488, 637)
PROFILES = ("uniform", "edge-taper", "edge-taper-dip")
SCAN_STEPS_UM = (0.4, 0.8, 1.2)
EXPOSURES_MS = (0.5, 10.0)
SCAN_MODES = ("mirror", "stage")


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


PARAMETERS = freeze_metadata(
    json.loads((Path(__file__).parent / "configs/simulation.json").read_text())
)


@pytest.fixture(scope="session")
def simulation_parameters():
    """Share the same configuration used to enumerate the mosaic positions."""
    return PARAMETERS


@pytest.fixture(scope="session", params=GEOMETRIES)
def scene_name(request):
    """Select the target independently of rendering or saving it."""
    return request.param


@pytest.fixture(scope="session")
def lab_scene_factory(simulation_parameters):
    """Reuse the same Cartesian density across positions and optical settings."""
    from tests.simulation.lab_scene import make_lab_scene

    @lru_cache(maxsize=1)
    def create(name):
        scene = make_lab_scene(name, simulation_parameters)
        scene.density.setflags(write=False)
        return scene

    return create


@pytest.fixture(
    scope="session",
    params=[
        pytest.param((name, (z, x)), id=f"{name}-z{z}-x{x}")
        for name in GEOMETRIES
        for z, x in np.ndindex(
            PARAMETERS["lab_scenes"]["roi_count_zx"] if name == "spheres" else (1, 1)
        )
    ],
)
def scene_roi(request):
    """Keep one complete 3D field in memory at a time."""
    return request.param


@pytest.fixture(
    scope="package",
    params=[
        pytest.param((step, profile, nm), id=f"{step}-{profile}-{nm}")
        for step in SCAN_STEPS_UM
        for profile in PROFILES
        for nm in CHANNELS_NM
    ],
)
def optical_settings(request):
    """Use one wavelength for both excitation and emission in each scan."""
    return request.param


@pytest.fixture(scope="module", params=EXPOSURES_MS)
def exposure_ms(request):
    """Select the camera integration time."""
    return request.param


@pytest.fixture(scope="module", params=SCAN_MODES)
def scan_mode(request):
    """Select the acquisition mode recorded by opm-v2."""
    return request.param


@pytest.fixture(scope="package")
def render_scan(optical_settings, simulation_parameters):
    """Bind the selected illumination and detection settings to the optical scan."""
    from tests.simulation.optics import optical_scan

    step, profile, nm = optical_settings
    return partial(
        optical_scan,
        config=simulation_parameters,
        excitation_nm=nm,
        emission_nm=nm,
        profile=profile,
        scan_step_um=step,
        source_rate_per_ms=simulation_parameters["optics"]["source_rate_per_ms"],
    )


@pytest.fixture(scope="package")
def optical_volume(scene_roi, lab_scene_factory, render_scan):
    """Render every plane once for the camera exposures and acquisition orders."""
    from scipy.fft import set_workers

    name, roi_zx = scene_roi
    with set_workers(4):
        planes = tuple(render_scan(lab_scene_factory(name), roi_zx=roi_zx))
    for plane in planes:
        plane.photons_per_ms.setflags(write=False)
    return planes


@pytest.fixture(scope="module")
def capture_scan(camera_calibration, exposure_ms):
    """Digitize successive planes with a reproducible noise stream per position."""
    from tests.simulation.camera import capture

    def frames(planes, roi_zx):
        rng = np.random.default_rng((round(exposure_ms * 1000), *roi_zx))
        for plane in planes:
            yield capture(plane, camera_calibration, exposure_ms=exposure_ms, rng=rng)

    return frames


@pytest.fixture(scope="module")
def camera_volume(optical_volume, capture_scan, scene_roi, scan_mode):
    """Share a complete read-only scan in the acquisition's raw frame order."""
    _, roi_zx = scene_roi
    planes = optical_volume[::-1] if scan_mode == "stage" else optical_volume
    frames = np.stack(tuple(capture_scan(planes, roi_zx)))
    frames.setflags(write=False)
    return frames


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
