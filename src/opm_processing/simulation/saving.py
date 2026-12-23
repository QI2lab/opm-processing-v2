"""Stream digitized camera frames to the opm-v2 OME-Zarr writer."""

from __future__ import annotations

from contextlib import contextmanager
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


def _camera_events(
    scene: LabScene,
    scans: Sequence[float],
    mode: AcquisitionMode,
    nm: int,
    step: float,
    exposure_ms: float,
    camera: Camera,
    angle: float,
) -> list[MDAEvent]:
    """Record stage coordinates at opm-v2's nanometer precision."""
    from opm_v2.utils.position_tools import rounded_geometry_metadata
    from useq import MDAEvent

    daq = {"mode": mode, "current_channel": f"{nm}nm"}
    if mode == "stage":
        daq["scan_axis_step_um"] = step
    elif mode == "mirror":
        daq["image_mirror_step_um"] = step
    events = []
    for position, (z, x) in enumerate(scene.positions):
        for index, scan in enumerate(scans):
            indices = {"t": 0, "p": position}
            if mode != "projection":
                indices["z"] = index
            indices["c"] = 0
            events.append(
                MDAEvent(
                    index=indices,
                    exposure=exposure_ms,
                    metadata={
                        "DAQ": daq,
                        "Camera": {
                            "exposure_ms": exposure_ms,
                            "camera_crop_x": camera.shape_yx[1],
                            "camera_crop_y": camera.shape_yx[0],
                            "offset": camera.offset_adu,
                            "e_to_ADU": camera.electrons_per_adu,
                            "read_noise_e": camera.read_noise_e,
                        },
                        "OPM": {"angle_deg": angle},
                        "Stage": rounded_geometry_metadata(
                            {
                                "x_pos": -float(scan) if mode == "stage" else 0.0,
                                "y_pos": float(scene.roi_x_um[x]),
                                "z_pos": -float(scene.roi_z_um[z]),
                            }
                        ),
                    },
                )
            )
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
    with simulation_writer(
        path,
        scene,
        config,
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
    wavelength_nm: int,
    profile: Profile,
    scan_step_um: float,
    exposure_ms: float,
    mode: AcquisitionMode,
) -> AbstractContextManager[Callable[[np.ndarray], None]]:
    """Open a single-channel frame stream with its own opm-v2 event plan."""
    from opm_processing.simulation import _validate_scan_step
    from opm_processing.simulation.camera import Camera
    from opm_processing.simulation.optics import scan_axes

    _validate_scan_step(mode, scan_step_um)
    sizes = {"t": 1, "p": len(scene.positions)}
    if mode == "projection":
        scans = (0.0,)
    else:
        scans = scan_axes(scene, config, scan_step_um)[0].tolist()
        sizes["z"] = len(scans)
    sizes["c"] = 1
    p = config["microscope"]
    events = _camera_events(
        scene,
        scans,
        mode,
        wavelength_nm,
        scan_step_um,
        exposure_ms,
        Camera.from_config(config),
        p["angle_deg"],
    )
    acquisition = {"opm_mode": mode}
    if len(scene.positions) > 1:
        depth, lateral = config["lab_scenes"]["overlap_zx"]
        acquisition["Positions"] = {
            "z_axis_overlap": depth,
            "tile_axis_overlap": lateral,
        }
    metadata = {"acq_config": acquisition, "target": scene.kind, "profile": profile}
    if mode == "projection":
        # The simulated sweep has a step, but the recorded image has no Z axis.
        metadata["scan_step_um"] = scan_step_um
    return _frame_writer(
        path,
        events=events,
        index_sizes=sizes,
        acquisition_order=tuple(sizes),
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

    def write(frame: np.ndarray) -> None:
        event = next(pending, None)
        if event is None:
            raise ValueError("More frames than planned events")
        meta = {} if event.exposure is None else {"exposure_ms": event.exposure}
        writer.frameReady(frame, event, meta)

    sequence = MDASequence()
    try:
        writer.sequenceStarted(
            sequence, {"image_infos": [{"pixel_size_um": pixel_size_um}]}
        )
        yield write
        if next(pending, None) is not None:
            raise ValueError("Fewer frames than planned events")
        writer.sequenceFinished(sequence)
    finally:
        writer.close()
    if not writer._is_finalized:
        raise RuntimeError(f"opm-v2 did not finalize {path}")
