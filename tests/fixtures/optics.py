"""Shared simulation settings and complete scans for each target and ROI."""

from __future__ import annotations

import os
from collections import defaultdict
from functools import cache
from itertools import product
from pathlib import Path
from types import MappingProxyType
from typing import get_args

import numpy as np
import pytest

from opm_processing.simulation import (
    PROJECTION_STEP_UM,
    load_config,
    simulate_acquisitions,
)
from opm_processing.simulation.backend import xp
from opm_processing.simulation.camera import ScanMode
from opm_processing.simulation.lab_scene import Target, scene_layout
from opm_processing.simulation.optics import Profile

GEOMETRIES = get_args(Target)
CHANNELS_NM = (488, 637)
PROFILES = get_args(Profile)
SCAN_STEPS_UM = (0.4, 0.8, 1.2)
EXPOSURES_MS = (0.5, 10.0)
PROJECTION_EXPOSURES_MS = (0.5,)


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
SCENE_POSITIONS = {
    name: tuple(xp.ndindex(scene_layout(name, PARAMETERS)["roi_count_zyx"]))
    for name in GEOMETRIES
}


def roi_case(target, roi, label):
    """All ROIs for a target share one acquisition."""
    return pytest.param(
        (target, roi), id=label, marks=pytest.mark.simulation_input(target=target)
    )


def input_cases(**axes):
    """Use the same parameter values for each test and its acquisition plan."""
    return [
        pytest.param(
            *values,
            marks=pytest.mark.simulation_input(**dict(zip(axes, values, strict=True))),
        )
        for values in product(*axes.values())
    ]


point_roi = pytest.mark.parametrize(
    "scene_roi", [roi_case("points", (0, 0, 0), "points")], indirect=True
)
scan_modes = pytest.mark.parametrize("mode", input_cases(mode=get_args(ScanMode)))


def acquisition_name(target, settings, exposure_ms, mode, *, gain=False):
    """Name a simulator store consistently for generation and reuse."""
    step, profile, nm = settings
    suffix = "_column-gain" if gain else ""
    return f"{target}_{profile}_{nm}nm_{step}um{suffix}_{exposure_ms}ms_{mode}.ome.zarr"


def position_image(root, position):
    """Open just the requested position in the recorded OME series order."""
    count = root.attrs["opm_v2"]["index_sizes"]["p"]
    if count == 1:
        return root
    series = root["OME"].ome_metadata().series
    assert len(series) == count
    return root[series[position]]


def open_simulation(path, target, settings, exposure_ms, mode, config):
    """Open a saved simulation only if its settings match the requested acquisition."""
    from opm_v2.utils.metadata_serialization import json_metadata
    from yaozarrs import open_group

    root = open_group(path)
    opm = root.attrs["opm_v2"]
    recorded = opm["configuration"]
    if recorded.get("simulation") != json_metadata(config):
        raise ValueError(f"Missing or different simulator configuration in {path}")
    image = position_image(root, 0)
    event = image.attrs["ome_writers"]["frame_metadata"][0]["event_metadata"]
    stored_mode = recorded["acq_config"]["opm_mode"]
    step = (
        recorded["scan_step_um"]
        if stored_mode == "projection"
        else image.ome_metadata().multiscales[0].datasets[0].scale_transform.scale[2]
    )
    scan_step, profile, nm = settings
    if (
        recorded["target"] != target
        or opm["index_sizes"]["p"] != len(SCENE_POSITIONS[target])
        or recorded["profile"] != profile
        or stored_mode != mode
        or step != scan_step
        or event["DAQ"]["current_channel"] != f"{nm}nm"
        or event["Camera"]["exposure_ms"] != exposure_ms
    ):
        raise ValueError(f"Acquisition settings differ in {path}")
    return root


@pytest.fixture(scope="session")
def simulation_parameters():
    """Share the same configuration used to enumerate the mosaic positions."""
    return PARAMETERS


def scan_input(target, step, profile, nm, ms, mode, *, gain=False):
    """Declare one saved camera output for an optical setup."""
    yield (target, (step, profile, nm), gain), (mode, ms)


_OUTPUTS = pytest.StashKey[dict]()


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Batch only the acquisition requests explicitly marked on selected cases."""
    requested = defaultdict(set)
    for item in items:
        case = {}
        for mark in item.iter_markers("simulation_input"):
            case.update(mark.kwargs)
        plan = case.pop("plan", None)
        if plan is not None:
            for key, output in plan(**case):
                requested[key].add(output)
    config.stash[_OUTPUTS] = {
        key: frozenset(outputs) for key, outputs in requested.items()
    }


@pytest.fixture(scope="session")
def selected_outputs(pytestconfig):
    """Return the planned variants plus the current request, without mutating the plan."""
    planned = pytestconfig.stash[_OUTPUTS]

    def outputs(key, mode, ms):
        return planned.get(key, frozenset()) | {(mode, ms)}

    return outputs


@pytest.fixture(scope="session")
def saved_acquisitions(
    selected_outputs, tmp_path_factory, simulation_parameters, lab_scene_factory
):
    """Share new OME-Zarr scans or reuse those in OPM_SIMULATION_DIR when set."""
    existing = os.environ.get("OPM_SIMULATION_DIR")
    directory = tmp_path_factory.mktemp("simulation")
    saved = {}

    def acquire(target, settings, exposure_ms, mode, *, detector_gain_x=None):
        step, profile, nm = settings
        gain = detector_gain_x is not None
        key = target, settings, gain
        if (key, mode, exposure_ms) in saved:
            return saved[key, mode, exposure_ms]
        config = simulation_parameters
        if existing and not gain:
            path = Path(existing) / acquisition_name(
                target, settings, exposure_ms, mode
            )
            open_simulation(path, target, settings, exposure_ms, mode, config)
            saved[key, mode, exposure_ms] = path
            return path
        if gain:
            microscope = config["microscope"]
            camera = dict(microscope["camera"], detector_gain_x=detector_gain_x)
            config = dict(config, microscope=dict(microscope, camera=camera))
        paths = {
            (kind, ms): directory
            / acquisition_name(target, settings, ms, kind, gain=gain)
            for kind, ms in selected_outputs(key, mode, exposure_ms)
            if (key, kind, ms) not in saved
        }
        simulate_acquisitions(
            paths,
            lab_scene_factory(target),
            config,
            wavelength_nm=nm,
            profile=profile,
            scan_step_um=step,
        )
        for (kind, ms), path in paths.items():
            saved[key, kind, ms] = path
        return saved[key, mode, exposure_ms]

    return acquire


@pytest.fixture(scope="session")
def lab_scene_factory(simulation_parameters):
    """Keep only the current specimen across positions and optical settings."""
    from opm_processing.simulation.lab_scene import make_lab_scene

    scene = None

    def create(name):
        nonlocal scene
        if scene is not None and scene.kind == name:
            return scene
        scene = None  # Release the previous density before building the next one.
        scene = make_lab_scene(name, simulation_parameters)
        if isinstance(scene.density, np.ndarray):
            scene.density.setflags(write=False)
        return scene

    return create


@pytest.fixture(
    scope="package",
    params=[
        roi_case(name, (z, y, x), f"{name}-z{z}-y{y}-x{x}")
        for name in GEOMETRIES
        for z, y, x in SCENE_POSITIONS[name]
    ],
)
def scene_roi(request):
    """Keep one complete 3D field in memory at a time."""
    return request.param


def optical_case(step, profile, nm, *, label=None):
    """Attach the optical settings to the same parameter used by the renderer."""
    return pytest.param(
        (step, profile, nm),
        id=label or f"{step}-{profile}-{nm}",
        marks=pytest.mark.simulation_input(step=step, profile=profile, nm=nm),
    )


def optical_cases(steps):
    """Pair each supported scan step with every profile and wavelength."""
    return [
        optical_case(step, profile, nm)
        for step in steps
        for profile in PROFILES
        for nm in CHANNELS_NM
    ]


projection_settings = pytest.mark.parametrize(
    "optical_settings", optical_cases((PROJECTION_STEP_UM,)), indirect=True
)


@pytest.fixture(scope="session", params=optical_cases(SCAN_STEPS_UM))
def optical_settings(request):
    """Use one wavelength for both excitation and emission in each scan."""
    return request.param


@pytest.fixture(scope="module", params=input_cases(ms=EXPOSURES_MS))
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
        roi_zyx=scene_roi[1],
    )


@pytest.fixture(scope="module")
def camera_volume(optical_volume, camera_calibration, scene_roi, exposure_ms):
    """Digitize the complete ROI in optical plane order."""
    from opm_processing.simulation.camera import capture_scan

    return capture_scan(
        optical_volume,
        camera_calibration,
        exposure_ms=exposure_ms,
        roi_zyx=scene_roi[1],
    )


@pytest.fixture(scope="session")
def camera_calibration(simulation_parameters):
    """Use the ORCA-Fusion BT readout calibration and sensor region."""
    from opm_processing.simulation.camera import Camera

    return Camera.from_config(simulation_parameters)


@pytest.fixture(scope="package")
def illumination_fields(simulation_parameters, camera_calibration):
    """Sample each simulator profile at the detector pixel centers."""
    from opm_processing.simulation.optics import illumination_profile

    shape = camera_calibration.shape_yx
    width = shape[1]
    pitch = simulation_parameters["microscope"]["pixel_size_um"]
    x_um = (xp.arange(width) - (width - 1) / 2) * pitch
    return {
        profile: xp.broadcast_to(
            illumination_profile(x_um, width * pitch, profile, simulation_parameters),
            shape,
        )
        for profile in PROFILES
    }


@pytest.fixture(scope="package")
def cartesian_z_um(simulation_parameters, camera_calibration):
    """Sample the Cartesian reference at the centers of paired Z planes."""
    from opm_processing.simulation.scan import cartesian_reference_grid

    microscope = simulation_parameters["microscope"]
    z_um, _, _ = cartesian_reference_grid(
        (1, *camera_calibration.shape_yx),
        microscope["pixel_size_um"],
        microscope["scan_step_um"],
        microscope["angle_deg"],
    )
    return z_um


@pytest.fixture(scope="package")
def cartesian_capture(simulation_parameters, camera_calibration):
    """Use an independent noise stream for the reference microscope."""
    from opm_processing.simulation.camera import capture_scan
    from opm_processing.simulation.optics import cartesian_projection, cartesian_scan

    def capture(scene, exposure_ms, *, roi_zyx=(0, 0, 0), projection=False, **settings):
        planes = cartesian_scan(
            scene, simulation_parameters, roi_zyx=roi_zyx, **settings
        )
        if projection:
            planes = (cartesian_projection(planes),)
        return capture_scan(
            planes, camera_calibration, exposure_ms=exposure_ms, roi_zyx=roi_zyx, seed=1
        )

    return capture


@pytest.fixture(scope="package")
def cartesian_projections(lab_scene_factory, cartesian_capture, cartesian_z_um):
    """Digitize the blurred Cartesian Z sum at the projection exposures for each ROI."""

    @cache
    def render(target, profile, wavelength_nm, roi):
        return {
            ms: cartesian_capture(
                lab_scene_factory(target),
                ms,
                wavelength_nm=wavelength_nm,
                z_um=cartesian_z_um,
                profile=profile,
                roi_zyx=roi,
                projection=True,
            )[0]
            for ms in PROJECTION_EXPOSURES_MS
        }

    return render


@pytest.fixture(scope="package")
def cartesian_point_projections(cartesian_projections):
    """Keep the simulator's fixed 488 nm point reference across scan steps."""
    images = cartesian_projections("points", "uniform", 488, (0, 0, 0))
    return {ms: image.astype(xp.float64) for ms, image in images.items()}
