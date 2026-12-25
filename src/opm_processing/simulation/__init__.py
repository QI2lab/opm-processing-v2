"""Generate computational OPM images and opm-v2 OME-Zarr acquisitions."""

from __future__ import annotations

import gc
import json
from contextlib import ExitStack, contextmanager
from importlib.resources import files
from typing import TYPE_CHECKING

from opm_processing.simulation import optics
from opm_processing.simulation.backend import gpu, release_buffers, to_host, xp
from opm_processing.simulation.camera import Camera, capture_exposures, pixel_weights
from opm_processing.simulation.lab_scene import make_lab_scene
from opm_processing.simulation.saving import simulation_writer
from opm_processing.simulation.scan import projection_step_um, scan_axes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

    import numpy as np

    from opm_processing.simulation.camera import AcquisitionMode, SensorPlane
    from opm_processing.simulation.lab_scene import LabScene, Target
    from opm_processing.simulation.scan import OpticalPlane, Profile

    WritersByExposure = dict[float, list[Callable[[np.ndarray], None]]]
    WriteROI = Callable[[tuple[int, int, int], tuple[OpticalPlane, ...]], None]

__all__ = [
    "acquisition_writer",
    "clear_simulation_caches",
    "load_config",
    "projection_step_um",
    "simulate_acquisition",
    "simulate_acquisitions",
]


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
    grid = scan_axes(scene, config, scan_step_um)
    with acquisition_writer(
        outputs,
        scene,
        config,
        scans=grid.s,
        wavelength_nm=wavelength_nm,
        profile=profile,
        scan_step_um=scan_step_um,
    ) as write:
        for roi, planes in optics.render_acquisition(
            scene, config, grid, wavelength_nm=wavelength_nm, profile=profile
        ):
            write(roi, planes)
            del planes


@contextmanager
def acquisition_writer(
    outputs: Mapping[tuple[AcquisitionMode, float], Path],
    scene: LabScene,
    config: Mapping,
    *,
    scans: Sequence[float],
    wavelength_nm: int,
    profile: Profile,
    scan_step_um: float,
) -> Iterator[WriteROI]:
    """Digitize optical ROIs in acquisition order and close all stores together."""
    if any(mode == "projection" for mode, _ in outputs):
        scan_step_um = projection_step_um(scan_step_um)
    camera = Camera.from_config(config)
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
                scans=scans,
                wavelength_nm=wavelength_nm,
                profile=profile,
                scan_step_um=scan_step_um,
                exposure_ms=ms,
                mode=mode,
            )
            writers = projection_writers if mode == "projection" else volume_writers
            writers.setdefault(ms, []).append(stack.enter_context(writer))

        def write(roi: tuple[int, int, int], planes: tuple[OpticalPlane, ...]) -> None:
            if volume_writers:
                _write_exposures(planes, camera, volume_writers, roi)
            if projection_writers:
                _write_exposures(
                    (optics.sum_projection(planes, angle),),
                    camera,
                    projection_writers,
                    roi,
                )

        yield write
