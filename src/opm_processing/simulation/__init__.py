"""Generate computational OPM images and opm-v2 OME-Zarr acquisitions."""

from __future__ import annotations

import gc
import json
from contextlib import ExitStack
from importlib.resources import files
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path

    import numpy as np

    from opm_processing.simulation.camera import AcquisitionMode, Camera, SensorPlane
    from opm_processing.simulation.lab_scene import LabScene, Target
    from opm_processing.simulation.optics import Profile

    WritersByExposure = dict[float, list[Callable[[np.ndarray], None]]]

PROJECTION_STEP_UM = 0.4


def clear_simulation_caches() -> None:
    """Release camera weights, FFT plans and unused memory between acquisitions."""
    from opm_processing.simulation.backend import gpu, release_buffers, xp
    from opm_processing.simulation.camera import pixel_weights

    pixel_weights.cache_clear()
    if gpu:
        xp.fft.config.get_plan_cache().clear()
        gc.collect()
        release_buffers()


def _validate_scan_step(mode: AcquisitionMode, scan_step_um: float) -> None:
    """Keep the simulated projection sweep and its recorded spacing consistent."""
    if mode == "projection" and scan_step_um != PROJECTION_STEP_UM:
        raise ValueError(
            f"Projection mode requires a {PROJECTION_STEP_UM} µm scan step"
        )


def load_config() -> dict:
    """Derive the specimen pixel pitch to the nearest nanometer from both relays."""
    config = json.loads(files(__name__).joinpath("simulation.json").read_text("utf-8"))
    p = config["microscope"]
    # The matched scan lenses cancel in the two pupil relays.
    o1_to_dm = p["dm_input_lens_mm"] / p["o1_tube_lens_mm"]
    dm_to_o2 = p["o2_tube_lens_mm"] / p["dm_output_lens_mm"]
    p["remote_magnification"] = p["o2_focal_length_mm"] / (
        p["o1_focal_length_mm"] * o1_to_dm * dm_to_o2
    )
    p["o3_magnification"] = p["o3_tube_lens_mm"] / p["o3_focal_length_mm"]
    magnification = p["remote_magnification"] * p["o3_magnification"]
    pixel_nm = round(1000 * p["sensor_pixel_um"] / magnification)
    p["pixel_size_um"] = pixel_nm / 1000
    return config


def simulate_acquisition(
    path: Path,
    target: Target,
    *,
    wavelength_nm: int,
    profile: Profile,
    scan_step_um: float,
    exposure_ms: float,
    mode: AcquisitionMode,
    config: Mapping | None = None,
) -> Path:
    """Generate a complete single-channel acquisition, one ROI at a time.

    Parameters
    ----------
    path
        Destination for a new opm-v2 OME-Zarr acquisition.
    target
        One of points, sphere, spheres, siemens-star or line-pairs.
    wavelength_nm
        Channel wavelength used for both excitation and emission.
    profile
        Lateral illumination, either uniform, edge-taper or edge-taper-dip.
    scan_step_um
        Distance in micrometers between successive scan planes. Projection uses 0.4 µm.
    exposure_ms
        Camera integration time in milliseconds.
    mode
        "mirror", "stage" or "projection". Projection shears and sums the
        optical rates along lab Z before one camera exposure per position.
    config
        Physical settings. Defaults to the packaged configuration.

    Returns
    -------
    pathlib.Path
        Finalized acquisition containing all target positions.
    """
    from opm_processing.simulation.lab_scene import make_lab_scene

    if config is None:
        config = load_config()
    simulate_acquisitions(
        {(mode, exposure_ms): path},
        make_lab_scene(target, config),
        config,
        wavelength_nm=wavelength_nm,
        profile=profile,
        scan_step_um=scan_step_um,
    )
    return path


def _write_exposures(
    planes: Iterable[SensorPlane],
    camera: Camera,
    writers: WritersByExposure,
    roi_zyx: tuple[int, int, int],
) -> None:
    """Capture each exposure once and send its frames to all matching writers."""
    from opm_processing.simulation.backend import to_host
    from opm_processing.simulation.camera import capture_exposures

    for ms, frame in capture_exposures(planes, camera, writers.keys(), roi_zyx=roi_zyx):
        raw = to_host(frame)
        for write in writers[ms]:
            write(raw)


def simulate_acquisitions(
    outputs: Mapping[tuple[AcquisitionMode, float], Path],
    scene: LabScene,
    config: Mapping,
    *,
    wavelength_nm: int,
    profile: Profile,
    scan_step_um: float,
) -> None:
    """Render each ROI once for the requested (mode, exposure in ms) paths.

    Mirror and stage scans share camera frames at a given exposure. Projection
    integrates the fine optical sweep before its separate camera exposure.
    """
    from opm_processing.simulation.camera import Camera
    from opm_processing.simulation.optics import render_scan, scan_axes, sum_projection
    from opm_processing.simulation.saving import simulation_writer

    for mode, _ in outputs:
        _validate_scan_step(mode, scan_step_um)
    camera = Camera.from_config(config)
    grid = scan_axes(scene, config, scan_step_um)
    angle = config["microscope"]["angle_deg"]

    volume_writers: WritersByExposure = {}
    projection_writers: WritersByExposure = {}
    with ExitStack() as stack:
        for (mode, ms), path in outputs.items():
            writer = simulation_writer(
                path,
                scene,
                config,
                camera=camera,
                scans=grid.s,
                wavelength_nm=wavelength_nm,
                profile=profile,
                scan_step_um=scan_step_um,
                exposure_ms=ms,
                mode=mode,
            )
            writers = projection_writers if mode == "projection" else volume_writers
            writers.setdefault(ms, []).append(stack.enter_context(writer))

        for roi in scene.positions:
            planes = render_scan(
                scene,
                config,
                wavelength_nm=wavelength_nm,
                profile=profile,
                grid=grid,
                roi_zyx=roi,
            )
            if volume_writers:
                _write_exposures(planes, camera, volume_writers, roi)
            if projection_writers:
                _write_exposures(
                    (sum_projection(planes, angle),), camera, projection_writers, roi
                )
            del planes
