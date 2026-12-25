"""Generate computational OPM images and opm-v2 OME-Zarr acquisitions."""

from __future__ import annotations

import gc
import json
from contextlib import ExitStack
from importlib.resources import files
from typing import TYPE_CHECKING, get_args

from opm_processing.simulation import optics
from opm_processing.simulation.backend import gpu, release_buffers, to_host, xp
from opm_processing.simulation.camera import (
    AcquisitionMode,
    Camera,
    capture_exposures,
    pixel_weights,
)
from opm_processing.simulation.lab_scene import Target, make_lab_scene
from opm_processing.simulation.saving import simulation_writer
from opm_processing.simulation.scan import Profile, projection_step_um, scan_axes

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from opm_processing.simulation.lab_scene import LabScene

__all__ = [
    "acquisition_stream",
    "clear_simulation_caches",
    "load_config",
    "projection_step_um",
    "simulate_acquisition",
    "simulate_acquisitions",
]


def acquisition_stream(
    target: Target,
    mode: AcquisitionMode,
    wavelength_nm: int,
    profile: Profile,
    scan_step_um: float,
) -> tuple[int, ...]:
    """Identify a camera noise stream independently of acquisition order."""
    return (
        get_args(Target).index(target),
        get_args(AcquisitionMode).index(mode),
        wavelength_nm,
        get_args(Profile).index(profile),
        round(1000 * scan_step_um),
    )


def clear_simulation_caches() -> None:
    """Release camera weights, FFT plans and unused memory between acquisitions."""
    pixel_weights.cache_clear()
    if gpu:
        xp.fft.config.get_plan_cache().clear()
        gc.collect()
        release_buffers()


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
    if config is None:
        config = load_config()
    simulate_acquisitions(
        {exposure_ms: path},
        make_lab_scene(target, config),
        config,
        mode=mode,
        wavelength_nm=wavelength_nm,
        profile=profile,
        scan_step_um=scan_step_um,
    )
    return path


def simulate_acquisitions(
    outputs: Mapping[float, Path],
    scene: LabScene,
    config: Mapping,
    *,
    mode: AcquisitionMode,
    wavelength_nm: int,
    profile: Profile,
    scan_step_um: float,
) -> None:
    """Save one acquisition mode to a path per exposure time in milliseconds.

    Mirror and stage scans send each finished plane directly to the camera.
    Projection integrates the full optical sweep before the camera reads out.
    """
    if mode == "projection":
        scan_step_um = projection_step_um(scan_step_um)
    grid = scan_axes(scene, config, scan_step_um)
    camera = Camera.from_config(config)
    stream = acquisition_stream(scene.kind, mode, wavelength_nm, profile, scan_step_um)
    with ExitStack() as stack:
        writers = {}
        for ms, path in outputs.items():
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
            writers[ms] = stack.enter_context(writer)

        for roi, planes in optics.render_acquisition(
            scene, config, grid, wavelength_nm=wavelength_nm, profile=profile
        ):
            if mode == "projection":
                angle = config["microscope"]["angle_deg"]
                planes = (optics.sum_projection(planes, angle),)
            for ms, frame in capture_exposures(
                planes, camera, writers, roi_zyx=roi, stream=stream
            ):
                writers[ms](to_host(frame))
