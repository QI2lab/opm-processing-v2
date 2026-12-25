"""Stream digitized camera frames to the opm-v2 OME-Zarr writer."""

from __future__ import annotations

from contextlib import contextmanager
from itertools import product
from typing import TYPE_CHECKING

from opm_processing.simulation.camera import Camera
from opm_processing.simulation.scan import projection_step_um, scan_axes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path

    import numpy as np
    from useq import MDAEvent

    from opm_processing.simulation.camera import AcquisitionMode
    from opm_processing.simulation.lab_scene import LabScene
    from opm_processing.simulation.scan import Profile


def _event_config(
    wavelengths_nm: Sequence[int],
    camera: Camera,
    microscope: Mapping,
    excess_frames: int,
    camera_center_xy: tuple[int, int] | None,
) -> dict:
    """Build the opm-v2 settings shared by all timepoints and positions."""
    from opm_v2.utils.laser_modes import INTERLEAVED

    height, width = camera.shape_yx
    cx, cy = camera_center_xy or (width // 2, height // 2)
    names = [f"{nm}nm" for nm in wavelengths_nm]
    daq = {
        "channel_states": [True] * len(names),
        "channel_powers": [microscope["laser_powers_percent"][name] for name in names],
        "laser_mode": INTERLEAVED,
        "laser_blanking": True,
    }
    return {
        "OPM": {
            "channel_ids": names,
            "angle_deg": microscope["angle_deg"],
            "camera_Zstage_orientation": "positive",
            "camera_XYstage_orientation": "positive",
            "camera_mirror_orientation": "positive",
        },
        "acq_config": {
            "DAQ": daq,
            "camera_roi": {"center_x": cx, "center_y": cy, "crop_x": width},
            "stage_scan": {
                "excess_start_frames": excess_frames,
                "excess_end_frames": excess_frames,
            },
        },
    }


def camera_events(
    positions_xyz_um: Iterable[tuple[float, float, float]],
    wavelengths_nm: Sequence[int],
    exposures_ms: Sequence[float],
    camera: Camera,
    microscope: Mapping,
    *,
    mode: AcquisitionMode,
    scan_step_um: float | None,
    planes: int = 1,
    excess_frames: int = 0,
    camera_center_xy: tuple[int, int] | None = None,
) -> list[MDAEvent]:
    """Plan XYZ acquisitions with one interleaved exposure per timepoint."""
    from opm_v2.engine.setup_events import (
        _imaging_daq_event,
        create_opm_image_events,
        get_channel_plan,
    )

    config = _event_config(
        wavelengths_nm, camera, microscope, excess_frames, camera_center_xy
    )
    # All simulated XYZ commands share the specimen origin. Without a reference
    # opm-v2 treats each position's own Z as laboratory zero.
    positions = [
        {"x": x, "y": y, "z": z, "scan_reference_z_um": 0.0}
        for x, y, z in positions_xyz_um
    ]
    conversion = (camera.offset_adu, camera.electrons_per_adu)
    # opm-v2 counts mirror planes as range / step. Projection sweeps continuously.
    mirror_step = scan_step_um if mode == "mirror" else None
    mirror_range = None
    if mode == "mirror":
        mirror_range = planes * scan_step_um
    elif mode == "projection":
        mirror_range = camera.shape_yx[0] * microscope["pixel_size_um"]
    events = []
    for t, ms in enumerate(exposures_ms):
        config["acq_config"]["DAQ"]["channel_exposures_ms"] = [ms] * len(wavelengths_nm)
        plan = get_channel_plan(config)
        event = _imaging_daq_event(
            mode,
            config,
            plan,
            camera.shape_yx[0],
            interleaved=plan["interleaved"],
            image_mirror_range_um=mirror_range,
            image_mirror_step_um=mirror_step,
        )
        if mode == "stage":
            # Sample motion is opposite increasing image Y.
            event.action.data["DAQ"]["scan_axis_step_um"] = -scan_step_um
        for (p, position), z in product(enumerate(positions), range(planes)):
            index = {"t": t, "p": p}
            if mode != "projection":
                index["z"] = z
            for frame in create_opm_image_events(
                index=index,
                config=config,
                stage_position=position,
                daq_event=event,
                channel_plan=plan,
                camera_conversion=conversion,
                mirror_step=mirror_step,
                is_excess_image=z < excess_frames or z >= planes - excess_frames,
            ):
                frame.metadata["Camera"]["read_noise_e"] = camera.read_noise_e
                events.append(frame)
    return events


def save_simulation(
    path: Path,
    frames: Iterable[np.ndarray],
    scene: LabScene,
    config: Mapping,
    *,
    wavelength_nm: int,
    profile: Profile,
    scan_step_um: float,
    exposure_ms: float,
    mode: AcquisitionMode,
    scans: Sequence[float] | None = None,
) -> Path:
    """Save precomputed frames using the original scan positions in µm when supplied."""
    if mode == "projection":
        scan_step_um = projection_step_um(scan_step_um)
    if scans is None:
        scans = () if mode == "projection" else scan_axes(scene, config, scan_step_um).s
    writer = simulation_writer(
        path,
        scene,
        config,
        camera=Camera.from_config(config),
        scans=scans,
        wavelength_nm=wavelength_nm,
        profile=profile,
        scan_step_um=scan_step_um,
        exposure_ms=exposure_ms,
        mode=mode,
    )
    _write_frames(writer, frames)
    return path


def _stage_positions_xyz_um(
    scene: LabScene, scans: Sequence[float], mode: AcquisitionMode
) -> Iterator[tuple[float, float, float]]:
    """Map specimen coordinates to stage XYZ = (−Y, X, −Z) at the first frame."""
    start = float(scans[0]) if mode == "stage" else 0.0
    for z, y, x in scene.positions:
        yield (
            -float(scene.roi_y_um[y]) - start,
            float(scene.roi_x_um[x]),
            -float(scene.roi_z_um[z]),
        )


def _simulation_metadata(
    scene: LabScene,
    config: Mapping,
    camera: Camera,
    mode: AcquisitionMode,
    profile: Profile,
    scan_step_um: float,
) -> dict:
    """Prepare the acquisition layout and simulation settings for opm-v2."""
    acquisition = {"opm_mode": mode}
    if len(scene.positions) > 1:
        depth, scan, lateral = config["lab_scenes"]["overlap_zyx"]
        acquisition["Positions"] = {
            "z_axis_overlap": depth,
            "scan_axis_overlap": scan,
            "tile_axis_overlap": lateral,
        }
        if mode == "stage":
            acquisition["Positions"]["scan_axis_overlap_um"] = (
                scene.roi_size_zyx_um[1] * scan
            )
    microscope = dict(config["microscope"], scan_step_um=scan_step_um)
    if camera.detector_gain_x is not None:
        # opm-v2 serializes mappings and host arrays, but not CuPy arrays.
        microscope["camera"] = dict(
            microscope["camera"], detector_gain_x=camera.detector_gain_x.tolist()
        )
    return {
        "acq_config": acquisition,
        "target": scene.kind,
        "centers_xyz_um": scene.centers_xyz_um.tolist(),
        "profile": profile,
        "simulation": dict(config, microscope=microscope),
    }


def simulation_writer(
    path: Path,
    scene: LabScene,
    config: Mapping,
    *,
    camera: Camera,
    scans: Sequence[float],
    wavelength_nm: int,
    profile: Profile,
    scan_step_um: float,
    exposure_ms: float,
    mode: AcquisitionMode,
) -> AbstractContextManager[Callable[[np.ndarray], None]]:
    """Plan opm-v2 events from the camera and scan grid used for rendering."""
    sizes = {"t": 1, "p": len(scene.positions)}
    if mode != "projection":
        sizes["z"] = len(scans)
    sizes["c"] = 1
    p = config["microscope"]
    events = camera_events(
        _stage_positions_xyz_um(scene, scans, mode),
        [wavelength_nm],
        [exposure_ms],
        camera,
        p,
        mode=mode,
        scan_step_um=scan_step_um,
        planes=sizes.get("z", 1),
    )
    return _frame_writer(
        path,
        events=events,
        index_sizes=sizes,
        pixel_size_um=p["pixel_size_um"],
        acquisition_metadata=_simulation_metadata(
            scene, config, camera, mode, profile, scan_step_um
        ),
    )


def save_acquisition(
    path: Path,
    frames: Iterable[np.ndarray],
    *,
    events: Sequence[MDAEvent],
    index_sizes: dict[str, int],
    acquisition_order: Sequence[str],
    pixel_size_um: float,
    acquisition_metadata: dict,
    live_manifest: dict | None = None,
) -> Path:
    """Write one camera frame per planned event, in acquisition order.

    The caller supplies the scan plan and an iterable of digitized YX frames.
    Each frame goes directly to opm-v2 before the next frame is requested.
    """
    writer = _frame_writer(
        path,
        events=events,
        index_sizes=index_sizes,
        acquisition_order=acquisition_order,
        pixel_size_um=pixel_size_um,
        acquisition_metadata=acquisition_metadata,
        live_manifest=live_manifest,
    )
    _write_frames(writer, frames)
    return path


def _write_frames(
    writer: AbstractContextManager[Callable[[np.ndarray], None]],
    frames: Iterable[np.ndarray],
) -> None:
    """Send each frame to the open writer before requesting the next."""
    with writer as write:
        for frame in frames:
            write(frame)


@contextmanager
def _frame_writer(
    path: Path,
    *,
    events: Sequence[MDAEvent],
    pixel_size_um: float,
    **options: object,
) -> Iterator[Callable[[np.ndarray], None]]:
    """Stream frames in event order and finalize only a complete acquisition."""
    from opm_v2.handlers.opm_data_handler import OpmDataHandler
    from useq import MDASequence

    writer = OpmDataHandler(path=path, events=events, **options)
    pending = iter(events)

    sequence = MDASequence()
    try:
        writer.sequenceStarted(
            sequence, {"image_infos": [{"pixel_size_um": pixel_size_um}]}
        )
        yield lambda frame: writer.frameReady(frame, next(pending), {})
    except BaseException:
        writer.close()
        raise
    writer.sequenceFinished(sequence)
