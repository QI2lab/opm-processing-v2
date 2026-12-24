"""Stream digitized camera frames to the opm-v2 OME-Zarr writer."""

from __future__ import annotations

from contextlib import contextmanager
from itertools import product
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path

    import numpy as np
    from useq import MDAEvent

    from opm_processing.simulation.camera import AcquisitionMode, Camera
    from opm_processing.simulation.lab_scene import LabScene
    from opm_processing.simulation.optics import Profile


def camera_events(
    positions_xyz_um: Sequence[tuple[float, float, float]],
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
    config = {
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
    events = []
    for t, ms in enumerate(exposures_ms):
        daq["channel_exposures_ms"] = [ms] * len(names)
        plan = get_channel_plan(config)
        event = _imaging_daq_event(
            mode,
            config,
            plan,
            height,
            interleaved=plan["interleaved"],
            image_mirror_step_um=scan_step_um,
        )
        if mode == "stage":
            # Sample motion is opposite increasing image Y.
            event.action.data["DAQ"]["scan_axis_step_um"] = -scan_step_um
        for p, z in product(range(len(positions_xyz_um)), range(planes)):
            index = {"t": t, "p": p}
            if mode != "projection":
                index["z"] = z
            for frame in create_opm_image_events(
                index=index,
                config=config,
                stage_position=dict(zip("xyz", positions_xyz_um[p], strict=True)),
                daq_event=event,
                channel_plan=plan,
                camera_conversion=(camera.offset_adu, camera.electrons_per_adu),
                mirror_step=scan_step_um,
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
) -> Path:
    """Write a single-channel simulation in position and scan order to OME-Zarr."""
    from opm_processing.simulation import _validate_scan_step
    from opm_processing.simulation.camera import Camera
    from opm_processing.simulation.optics import scan_axes

    _validate_scan_step(mode, scan_step_um)
    with simulation_writer(
        path,
        scene,
        config,
        camera=Camera.from_config(config),
        scans=scan_axes(scene, config, scan_step_um).s if mode != "projection" else (),
        wavelength_nm=wavelength_nm,
        profile=profile,
        scan_step_um=scan_step_um,
        exposure_ms=exposure_ms,
        mode=mode,
    ) as write:
        for frame in frames:
            write(frame)
    return path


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
    start = 0.0
    if mode != "projection":
        sizes["z"] = len(scans)
        if mode == "stage":
            start = float(scans[0])
    sizes["c"] = 1
    p = config["microscope"]
    # Stage XYZ corresponds to specimen (-Y, X, -Z).
    positions = [
        (
            -float(scene.roi_y_um[y]) - start,
            float(scene.roi_x_um[x]),
            -float(scene.roi_z_um[z]),
        )
        for z, y, x in scene.positions
    ]
    events = camera_events(
        positions,
        [wavelength_nm],
        [exposure_ms],
        camera,
        p,
        mode=mode,
        scan_step_um=scan_step_um,
        planes=sizes.get("z", 1),
    )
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
    metadata = {"acq_config": acquisition, "target": scene.kind, "profile": profile}
    if mode == "projection":
        # The simulated sweep has a step, but the recorded image has no Z axis.
        metadata["scan_step_um"] = scan_step_um
    return _frame_writer(
        path,
        events=events,
        index_sizes=sizes,
        pixel_size_um=p["pixel_size_um"],
        acquisition_metadata=metadata,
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
    with _frame_writer(
        path,
        events=events,
        index_sizes=index_sizes,
        acquisition_order=acquisition_order,
        pixel_size_um=pixel_size_um,
        acquisition_metadata=acquisition_metadata,
        live_manifest=live_manifest,
    ) as write:
        for frame in frames:
            write(frame)
    return path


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
