"""Compose complete simulated acquisitions for on-disk integration inputs."""

from hashlib import sha256

import numpy as np
import pytest


@pytest.fixture(scope="session")
def _saved_scans():
    """Share finalized stores and their pixel checksums within one pytest run."""
    return {}


@pytest.fixture(scope="module")
def saved_acquisition(
    tmp_path_factory,
    _saved_scans,
    simulation_parameters,
    scene_name,
    lab_scene_factory,
    optical_settings,
    render_scan,
    camera_calibration,
    exposure_ms,
    capture_scan,
    scan_mode,
):
    """Stream every ROI into one single-wavelength opm-v2 acquisition."""
    from scipy.fft import set_workers

    from tests.simulation.optics import scan_axes
    from tests.simulation.saving import save_acquisition

    key = scene_name, optical_settings, exposure_ms, scan_mode
    if key in _saved_scans:
        return _saved_scans[key]

    scene = lab_scene_factory(scene_name)
    step, profile, nm = optical_settings
    scans, _, _ = scan_axes(scene, simulation_parameters, step)
    positions = tuple(np.ndindex(len(scene.roi_z_um), len(scene.roi_x_um)))
    sizes = {"t": 1, "p": len(positions), "z": len(scans), "c": 1}
    reverse = scan_mode == "stage"
    p = simulation_parameters["microscope"]
    events = _camera_events(
        scene,
        positions,
        scans,
        scan_mode,
        nm,
        step,
        exposure_ms,
        camera_calibration,
        p["angle_deg"],
    )
    config = {"opm_mode": scan_mode}
    if len(positions) > 1:
        depth, lateral = simulation_parameters["lab_scenes"]["overlap_zx"]
        config["Positions"] = {"z_axis_overlap": depth, "tile_axis_overlap": lateral}

    checksum = sha256()

    def frames():
        """Retain only the current image and a digest of the original camera bytes."""
        for roi in positions:
            planes = render_scan(scene, roi_zx=roi, reverse=reverse)
            for image in capture_scan(planes, roi):
                checksum.update(image)
                yield image

    name = f"{scene_name}_{profile}_{nm}nm_{step}um_{exposure_ms}ms_{scan_mode}"
    path = tmp_path_factory.mktemp("simulation") / f"{name}.ome.zarr"
    with set_workers(4):
        save_acquisition(
            path,
            frames(),
            events=events,
            index_sizes=sizes,
            acquisition_order=tuple(sizes),
            pixel_size_um=p["pixel_size_um"],
            acquisition_metadata={
                "acq_config": config,
                "target": scene_name,
                "profile": profile,
            },
        )
    _saved_scans[key] = path, checksum.digest()
    return _saved_scans[key]


def _camera_events(scene, positions, scans, mode, nm, step, exposure_ms, camera, angle):
    """Record positive stage X motion opposite image Y and fixed mirror-stage positions."""
    from useq import MDAEvent

    events = []
    for position, (z, x) in enumerate(positions):
        for index, scan in enumerate(scans):
            events.append(
                MDAEvent(
                    index={"t": 0, "p": position, "z": index, "c": 0},
                    exposure=exposure_ms,
                    metadata={
                        "DAQ": {
                            "mode": mode,
                            "current_channel": f"{nm}nm",
                            "scan_axis_step_um": step,
                        },
                        "Camera": {
                            "offset": camera.offset_adu,
                            "e_to_ADU": camera.electrons_per_adu,
                            "read_noise_e": camera.read_noise_e,
                        },
                        "OPM": {"angle_deg": angle},
                        "Stage": {
                            "x_pos": float(scan) if mode == "stage" else 0.0,
                            "y_pos": float(scene.roi_x_um[x]),
                            "z_pos": -float(scene.roi_z_um[z]),
                        },
                    },
                )
            )
    return events
