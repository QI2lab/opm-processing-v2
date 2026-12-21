"""Shared simulation settings and complete scans for each target and ROI."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from opm_processing.simulation import load_config, simulate_acquisition

GEOMETRIES = ("points", "sphere", "spheres", "siemens-star", "line-pairs")
CHANNELS_NM = (488, 637)
PROFILES = ("uniform", "edge-taper", "edge-taper-dip")
SCAN_STEPS_UM = (0.4, 0.8, 1.2)
EXPOSURES_MS = (0.5, 10.0)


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


PARAMETERS = freeze_metadata(load_config())


@pytest.fixture(scope="session")
def simulation_parameters():
    """Share the same configuration used to enumerate the mosaic positions."""
    return PARAMETERS


@pytest.fixture(scope="session")
def saved_acquisitions(tmp_path_factory, simulation_parameters):
    """Share new OME-Zarr scans or reuse those in OPM_SIMULATION_DIR when set."""
    existing = os.environ.get("OPM_SIMULATION_DIR")
    directory = Path(existing) if existing else tmp_path_factory.mktemp("simulation")

    @cache
    def acquire(target, settings, exposure_ms, mode):
        step, profile, nm = settings
        name = f"{target}_{profile}_{nm}nm_{step}um_{exposure_ms}ms_{mode}.ome.zarr"
        if existing:
            return directory / name
        return simulate_acquisition(
            directory / name,
            target,
            wavelength_nm=nm,
            profile=profile,
            scan_step_um=step,
            exposure_ms=exposure_ms,
            mode=mode,
            config=simulation_parameters,
        )

    return acquire


@pytest.fixture(scope="session")
def lab_scene_factory(simulation_parameters):
    """Reuse the same Cartesian density across positions and optical settings."""
    from opm_processing.simulation.lab_scene import make_lab_scene

    @cache
    def create(name):
        scene = make_lab_scene(name, simulation_parameters)
        if isinstance(scene.density, np.ndarray):
            scene.density.setflags(write=False)
        return scene

    return create


@pytest.fixture(
    scope="package",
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
    scope="session",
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


@pytest.fixture(scope="package")
def lab_scene(lab_scene_factory, scene_roi):
    """Use the same specimen for the camera scan and the feature mask."""
    return lab_scene_factory(scene_roi[0])


@pytest.fixture(scope="package")
def optical_volume(lab_scene, scene_roi, optical_settings, simulation_parameters):
    """Reuse one full fine-grid ROI across both exposures."""
    from opm_processing.simulation.optics import render_scan

    step, profile, nm = optical_settings
    return render_scan(
        lab_scene,
        simulation_parameters,
        wavelength_nm=nm,
        profile=profile,
        scan_step_um=step,
        roi_zx=scene_roi[1],
    )


@pytest.fixture(scope="module")
def camera_volume(optical_volume, camera_calibration, scene_roi, exposure_ms):
    """Digitize the complete ROI in optical plane order."""
    from opm_processing.simulation.camera import capture_scan

    return capture_scan(
        optical_volume,
        camera_calibration,
        exposure_ms=exposure_ms,
        roi_zx=scene_roi[1],
    )


@pytest.fixture(scope="session")
def camera_calibration(simulation_parameters):
    """Use the ORCA-Fusion BT readout calibration and sensor region."""
    from opm_processing.simulation.camera import Camera

    return Camera.from_config(simulation_parameters)
