"""Read opm-v2 metadata and raw camera frames from in-memory acquisitions."""

from dataclasses import replace
from itertools import product
from math import prod
from pathlib import Path

# Load the event planner and writer before pyfakefs intercepts their imports.
import opm_v2.engine.setup_events
import opm_v2.handlers.opm_data_handler  # noqa: F401
import pytest
import tensorstore as ts
from fsspec.implementations.local import LocalFileSystem
from opm_v2.handlers.iterative_data_handler import ITERATIVE_METADATA_KEY
from opm_v2.utils.fluidics_program import FluidicsStep
from tests.fixtures.optics import (
    CHANNELS_NM,
    EXPOSURES_MS,
    PROJECTION_EXPOSURES_MS,
    SCAN_STEPS_UM,
)

from opm_processing.dataio.acquisition import (
    ChannelMetadata,
    open_acquisition_datastore,
)
from opm_processing.process import load_acquisition_metadata
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.saving import camera_events, save_acquisition

pytestmark = pytest.mark.unit

POSITIONS_YZ = ((0, 0), (12, -3))
LASER_POWERS = {488: 10.0, 637: 25.0}


@pytest.fixture
def acquisition_frames(sizes, camera_calibration):
    """Give every camera pixel a distinct code in acquisition order."""
    shape = (prod(sizes.values()), 8, 16)
    codes = xp.arange(prod(shape), dtype=xp.uint16).reshape(shape)
    return to_host(codes + int(camera_calibration.offset_adu))


@pytest.fixture
def acquisition_path(fs, monkeypatch, request, experiment):
    """Keep Python metadata and native TensorStore arrays in memory."""
    open_store = ts.open
    context = ts.Context()

    def open_in_memory(spec):
        # Give each position a distinct memory path shared by writer and reader.
        path = Path(spec["kvstore"]["path"])
        store = {"driver": "memory", "path": path.as_posix()}
        future = open_store({**spec, "kvstore": store}, context=context)
        if spec.get("create"):
            fs.create_file(
                path / "zarr.json", contents=future.result().kvstore["zarr.json"]
            )
        return future

    monkeypatch.setattr(ts, "open", open_in_memory)
    # fsspec's local opener assigns to pyfakefs's read-only file size.
    monkeypatch.setattr(
        LocalFileSystem, "cat_file", lambda _, path, **_kwargs: Path(path).read_bytes()
    )
    directory = Path(request.node.callspec.id).resolve()
    if experiment is not None:
        directory /= f"round_{experiment['round']:04}"
    return directory / "images.ome.zarr"


def acquisition_plans(scans, exposures_ms):
    """Pair each stored wavelength with each exposure, alone and in two-channel scans."""
    channels = [((nm, ms),) for nm, ms in product(CHANNELS_NM, exposures_ms)]
    channels.extend(tuple((nm, ms) for nm in CHANNELS_NM) for ms in exposures_ms)
    for (mode, step), times, positions, plan in product(
        scans, (1, 2), (1, 2), channels
    ):
        sizes = {"t": times, "p": positions}
        if mode != "projection":
            sizes["z"] = 3
        elif times * positions * len(plan) == 1:
            continue  # Every acquisition must contain multiple frames.
        sizes["c"] = len(plan)
        labels = "-".join(f"{nm}nm-{ms}ms" for nm, ms in plan)
        name = f"{mode}-{step}um" if step is not None else mode
        yield pytest.param(
            mode,
            step,
            sizes,
            plan,
            None,
            None,
            id=f"{name}-t{times}-p{positions}-{labels}",
        )


def iterative_layouts():
    """Describe each saved IMAGE/RUN with its original program and segment bounds."""
    image = FluidicsStep(1, "IMAGE")
    run = FluidicsStep(2, "RUN")
    setup = FluidicsStep(2, "SETUP")
    preamble = (FluidicsStep(1, "B01", time=0.5, pump=100), FluidicsStep(1, "PAUSE"))
    for layout, program, row, start, end in (
        ("single", (image,), 0, 0, 1),
        ("consecutive", (image, run), 0, 0, 2),
        ("consecutive", (image, run), 1, 0, 2),
        ("initial-labeling", (*preamble, image), 2, 2, 3),
        ("initial-setup", (setup, run), 1, 1, 2),
        ("checkpoint", (image, setup, run), 0, 0, 2),
        ("checkpoint", (image, setup, run), 2, 2, 3),
    ):
        tag = {
            "round": program[row].round,
            "pump_units": "uL/min",
            "time_units": "minutes",
        }
        experiment = {
            **tag,
            "program": [step.to_dict() for step in program],
            "segment_start": start,
            "segment_end": end,
        }
        yield f"{layout}-row{row}", experiment, {**tag, "program_row": row}


def iterative_plans():
    """Exercise every iterative layout in each imaging mode."""
    for mode, (layout, experiment, event) in product(
        ("mirror", "stage", "projection"), iterative_layouts()
    ):
        sizes = {"t": 2, "p": 2}
        step = None
        exposures = PROJECTION_EXPOSURES_MS
        if mode != "projection":
            sizes["z"] = 3
            step = SCAN_STEPS_UM[0]
            exposures = EXPOSURES_MS
        sizes["c"] = len(CHANNELS_NM)
        for ms in exposures:
            yield pytest.param(
                mode,
                step,
                sizes,
                tuple((nm, ms) for nm in CHANNELS_NM),
                experiment,
                event,
                id=f"{mode}-{layout}"
                if ms == exposures[0]
                else f"{mode}-{layout}-{ms}ms",
            )


@pytest.fixture
def saved_acquisition(
    acquisition_frames,
    acquisition_path,
    camera_calibration,
    simulation_parameters,
    mode,
    step,
    sizes,
    channels,
    experiment,
    event,
):
    """Write the prescribed frames through the simulator's opm-v2 writer."""
    microscope = simulation_parameters["microscope"]
    camera = replace(camera_calibration, shape_yx=acquisition_frames.shape[-2:])
    events = camera_events(
        [(0, y, z) for y, z in POSITIONS_YZ[: sizes["p"]]],
        [nm for nm, _ in channels],
        [channels[0][1]] * sizes["t"],
        camera,
        microscope,
        mode=mode,
        scan_step_um=step,
        planes=sizes.get("z", 1),
        excess_frames=1 if mode == "stage" else 0,
        camera_center_xy=(24 if mode == "stage" else 16, 4),
    )
    configuration = {}
    if experiment is not None:
        configuration["iterative_experiment"] = experiment
    for frame in events:
        frame.metadata["Camera"]["camera_id"] = "ORCA-Fusion BT"
        if experiment is not None:
            frame.metadata[ITERATIVE_METADATA_KEY] = event
    enabled = {nm for nm, _ in channels}
    config = {
        "opm_mode": mode,
        "DAQ": {
            "channel_states": [nm in enabled for nm in CHANNELS_NM],
            "channel_powers": [LASER_POWERS[nm] for nm in CHANNELS_NM],
        },
    }
    if sizes["p"] > 1:
        depth, _, lateral = simulation_parameters["lab_scenes"]["overlap_zyx"]
        config["Positions"] = {"z_axis_overlap": depth, "tile_axis_overlap": lateral}
    return save_acquisition(
        acquisition_path,
        acquisition_frames,
        events=events,
        index_sizes=sizes,
        acquisition_order=tuple(sizes),
        pixel_size_um=microscope["pixel_size_um"],
        acquisition_metadata={"acq_config": config, **configuration},
    )


@pytest.mark.parametrize(
    "mode,step,sizes",
    [
        ("mirror", 0.4, {"t": 2, "p": 2, "z": 3, "c": 2}),
        ("stage", 0.4, {"t": 2, "p": 2, "z": 3, "c": 2}),
        ("projection", None, {"t": 2, "p": 2, "c": 2}),
    ],
    ids=["mirror", "stage", "projection"],
)
@pytest.mark.parametrize(
    "channels,experiment,event",
    [(tuple((nm, 0.5) for nm in CHANNELS_NM), None, None)],
    ids=["two-channels"],
)
def test_read_acquisition_pixels(saved_acquisition, acquisition_frames, sizes):
    """Open the containing directory and read each exposure by logical T, P, C and Z."""
    data = open_acquisition_datastore(saved_acquisition.parent)
    pixels = xp.asarray(data.read().result())
    assert pixels.dtype == xp.uint16
    indices = product(*map(range, sizes.values()))
    for (t, p, *z, c), frame in zip(indices, acquisition_frames, strict=True):
        xp.testing.assert_array_equal(pixels[t, p, c, *z], xp.asarray(frame))


@pytest.mark.parametrize(
    "mode,step,sizes,channels,experiment,event",
    [
        *acquisition_plans([("projection", None)], PROJECTION_EXPOSURES_MS),
        *acquisition_plans(product(("mirror", "stage"), SCAN_STEPS_UM), EXPOSURES_MS),
        *iterative_plans(),
    ],
)
def test_acquisition_metadata(
    saved_acquisition,
    camera_calibration,
    simulation_parameters,
    mode,
    step,
    sizes,
    channels,
    experiment,
    event,
):
    """Round-trip scan, detector, channel and iterative settings for each store."""
    metadata = load_acquisition_metadata(saved_acquisition)
    camera = camera_calibration
    microscope = simulation_parameters["microscope"]
    positions = POSITIONS_YZ[: sizes["p"]]
    assert metadata.path == saved_acquisition
    assert metadata.storage_format == "opm-v2-ome-zarr-v3"
    assert metadata.mode == mode
    assert metadata.iterative_experiment == experiment
    assert metadata.iterative_event == event
    assert metadata.is_2d == (mode == "projection")
    assert metadata.acquisition_order == tuple(sizes)
    assert metadata.axes == tuple("tpcyx" if mode == "projection" else "tpczyx")
    assert metadata.index_sizes == {**sizes, "y": 8, "x": 16}
    assert metadata.array_paths == (("0",) if sizes["p"] == 1 else ("0/0", "1/0"))
    assert metadata.channels == tuple(
        ChannelMetadata(c, f"{nm}nm", nm, ms, LASER_POWERS[nm])
        for c, (nm, ms) in enumerate(channels)
    )
    assert metadata.acquired_plane_count == sizes.get("z", 1)
    assert metadata.plane_period_s == sum(ms for _, ms in channels) / 1000
    assert metadata.scan_axis == ("x" if mode == "stage" else None)
    assert metadata.scan_axis_step_um == step
    margins = (
        metadata.excess_scan_positions,
        metadata.excess_scan_start_positions,
        metadata.excess_scan_end_positions,
    )
    assert margins == ((1, 1, 1) if mode == "stage" else (0, 0, 0))
    assert metadata.stage_positions_zxy == tuple((z, 0, y) for y, z in positions)
    assert metadata.scan_start_positions_xyz == tuple((0, y, z) for y, z in positions)
    end = -2 * step if mode == "stage" else 0
    assert metadata.scan_end_positions_xyz == tuple((end, y, z) for y, z in positions)
    assert (metadata.z_axis_overlap, metadata.tile_axis_overlap) == (
        simulation_parameters["lab_scenes"]["overlap_zyx"][::2]
        if sizes["p"] > 1
        else (None, None)
    )
    assert metadata.pixel_size_um == microscope["pixel_size_um"]
    assert metadata.angle_deg == microscope["angle_deg"]
    assert metadata.orientation_map == {
        "camera_XYstage_orientation": "positive",
        "camera_Zstage_orientation": "positive",
        "camera_mirror_orientation": "positive",
    }
    assert metadata.camera_name == "ORCA-Fusion BT"
    assert metadata.camera_roi_x_start == 16
    assert metadata.camera_offset == camera.offset_adu
    assert metadata.camera_conversion == camera.electrons_per_adu
    assert metadata.deconvolution["read_noise"] == {
        "rms": camera.read_noise_e,
        "units": "electrons",
    }
