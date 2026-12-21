"""Read opm-v2 acquisition plans through the metadata loader used by process."""

from itertools import product, repeat
from pathlib import Path

# Load the writer once before pyfakefs intercepts its imports in every case.
import opm_v2.handlers.opm_data_handler  # noqa: F401
import pytest
import tensorstore as ts
from fsspec.implementations.local import LocalFileSystem
from opm_v2.handlers.iterative_data_handler import ITERATIVE_METADATA_KEY
from opm_v2.utils.ao_policy import SEQUENTIAL_CORRECTIONS
from opm_v2.utils.fluidics_program import FluidicsStep
from tests.fixtures.optics import (
    CHANNELS_NM,
    EXPOSURES_MS,
    PROJECTION_EXPOSURES_MS,
    SCAN_STEPS_UM,
)
from useq import MDAEvent

from opm_processing.dataio.acquisition import ChannelMetadata
from opm_processing.process import load_acquisition_metadata
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.saving import save_acquisition

pytestmark = pytest.mark.unit

POSITIONS_YZ = ((0, 0), (12, -3))
LASER_POWERS = {488: 10.0, 637: 25.0}
AO_SCHEDULES = (
    "none",
    "once at start",
    "grid at start",
    "at xyz position",
    "at timepoints",
    "grid at timepoints",
)
STARTING_CORRECTIONS = ("system flat", "last optimized", "factory flat", "zeros")
AO_CHOICES = {
    "metric": ("DCT", "localize_gauss_2d", "gauss_2d", "brightness", "fourier_ratio"),
    "metric_acceptance": ("optimal", "zero", "accept all"),
    "modes_to_optimize": (
        "spherical first",
        "all modes",
        "focusing only",
        "spherical only",
        "stationary only",
        "high order first",
    ),
    "daq_mode": ("confocal projection", "projection", "2d"),
    "active_channel_id": ("488nm", "405nm", "561nm", "637nm", "730nm"),
}
CONFOCAL_AO = {"width_rows": 256, "offset_rows": 0.0}


@pytest.fixture(scope="session")
def uniform_frame(camera_calibration):
    """Create the shared camera frame before pyfakefs hides CUDA's headers."""
    return to_host(xp.full((8, 16), camera_calibration.offset_adu, dtype=xp.uint16))


@pytest.fixture
def acquisition_path(fs_module, monkeypatch, request, experiment):
    """Keep Python metadata and native TensorStore arrays in memory."""
    open_store = ts.open

    def open_in_memory(spec):
        # Native writes bypass pyfakefs. Expose the actual array header to the reader.
        path = Path(spec["kvstore"]["path"])
        future = open_store({**spec, "kvstore": {"driver": "memory"}})
        fs_module.create_file(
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
    channels.extend(
        tuple(zip(CHANNELS_NM, times, strict=True))
        for times in product(exposures_ms, repeat=len(CHANNELS_NM))
    )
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
            None,
            id=f"{name}-t{times}-p{positions}-{labels}",
        )


def iterative_layouts():
    """Describe each saved IMAGE/RUN with its original program and segment bounds."""
    yield "standard", None, None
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


def ao_plans():
    """Cross acquisition policies and vary the remaining AO choices individually."""
    defaults = {
        **{key: choices[0] for key, choices in AO_CHOICES.items()},
        "ao_mode": "once at start",
        "starting_correction": "system flat",
        "sequential_correction": SEQUENTIAL_CORRECTIONS[0],
        "num_iterations": 2,
        "num_mode_samples": 3,
        "num_averaged_frames": 3,
        "mode_delta": 0.3,
        "mode_alpha": 0.5,
        "metric_precision": 10,
        "num_scan_positions": 3,
        "num_tile_positions": 3,
        "time_interval": 6,
        "exposure_ms": 250.0,
        "image_mirror_range_um": 100.0,
        "active_channel_power": 10.0,
        "alignment_refocus_every_n_modes": 0,
    }
    scan_channels = tuple(zip(CHANNELS_NM, EXPOSURES_MS, strict=True))
    projection_channels = tuple((nm, PROJECTION_EXPOSURES_MS[0]) for nm in CHANNELS_NM)
    for mode, schedule, start, policy, (layout, experiment, event) in product(
        ("mirror", "stage", "projection"),
        AO_SCHEDULES,
        STARTING_CORRECTIONS,
        SEQUENTIAL_CORRECTIONS,
        iterative_layouts(),
    ):
        ao = {
            **defaults,
            "ao_mode": schedule,
            "starting_correction": start,
            "sequential_correction": policy,
        }
        sizes = {"t": 2, "p": 2}
        step = None
        channels = projection_channels
        if mode != "projection":
            sizes["z"] = 3
            step = SCAN_STEPS_UM[0]
            channels = scan_channels
        sizes["c"] = len(channels)
        yield pytest.param(
            mode,
            step,
            sizes,
            channels,
            ao,
            experiment,
            event,
            id=f"{mode}-{layout}-{schedule}-{start}-{policy}".replace(" ", "-"),
        )
    for key, choices in AO_CHOICES.items():
        for value in choices[1:]:
            yield pytest.param(
                "projection",
                None,
                {"t": 1, "p": 1, "c": 2},
                projection_channels,
                {**defaults, key: value},
                None,
                None,
                id=f"ao-{key}-{value}".replace(" ", "-"),
            )


@pytest.fixture
def saved_acquisition(
    acquisition_path,
    uniform_frame,
    camera_calibration,
    simulation_parameters,
    mode,
    step,
    sizes,
    channels,
    ao,
    experiment,
    event,
):
    """Write a uniform frame for each exposure in acquisition order."""
    camera = camera_calibration
    microscope = simulation_parameters["microscope"]
    daq = {"mode": mode}
    opm = {"angle_deg": microscope["angle_deg"], "camera_XYstage_orientation": "normal"}
    if mode == "stage":
        daq["scan_axis_step_um"] = step
        opm.update(
            excess_scan_positions=1,
            excess_scan_start_positions=1,
            excess_scan_end_positions=1,
        )
    elif mode == "mirror":
        daq["image_mirror_step_um"] = step
    configuration = {}
    event_metadata = {}
    if experiment is not None:
        configuration["iterative_experiment"] = experiment
        event_metadata[ITERATIVE_METADATA_KEY] = event
    events = []
    for indices in product(*map(range, sizes.values())):
        index = dict(zip(sizes, indices, strict=True))
        nm, ms = channels[index["c"]]
        y, z = POSITIONS_YZ[index["p"]]
        x = -index["z"] * step if mode == "stage" else 0
        events.append(
            MDAEvent(
                index=index,
                exposure=ms,
                metadata={
                    **event_metadata,
                    "DAQ": {**daq, "current_channel": f"{nm}nm"},
                    "Stage": {"x_pos": x, "y_pos": y, "z_pos": z},
                    "Camera": {
                        "camera_id": "ORCA-Fusion BT",
                        "camera_center_x": 16,
                        "exposure_ms": ms,
                        "offset": camera.offset_adu,
                        "e_to_ADU": camera.electrons_per_adu,
                        "read_noise_e": camera.read_noise_e,
                    },
                    "OPM": opm,
                },
            )
        )
    enabled = {nm for nm, _ in channels}
    config = {
        "opm_mode": mode,
        "DAQ": {
            "channel_states": [nm in enabled for nm in CHANNELS_NM],
            "channel_powers": [LASER_POWERS[nm] for nm in CHANNELS_NM],
        },
    }
    if ao is not None:
        config.update(AO=ao, confocal_ao=CONFOCAL_AO)
    if sizes["p"] > 1:
        depth, lateral = simulation_parameters["lab_scenes"]["overlap_zx"]
        config["Positions"] = {"z_axis_overlap": depth, "tile_axis_overlap": lateral}
    return save_acquisition(
        acquisition_path,
        repeat(uniform_frame, len(events)),
        events=events,
        index_sizes=sizes,
        acquisition_order=tuple(sizes),
        pixel_size_um=microscope["pixel_size_um"],
        acquisition_metadata={"acq_config": config, **configuration},
    )


@pytest.mark.parametrize(
    "mode,step,sizes,channels,ao,experiment,event",
    [
        *acquisition_plans([("projection", None)], PROJECTION_EXPOSURES_MS),
        *acquisition_plans(product(("mirror", "stage"), SCAN_STEPS_UM), EXPOSURES_MS),
        *ao_plans(),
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
    ao,
    experiment,
    event,
):
    """Round-trip scan, detector, channel, AO and iterative settings for each store."""
    metadata = load_acquisition_metadata(saved_acquisition)
    camera = camera_calibration
    microscope = simulation_parameters["microscope"]
    positions = POSITIONS_YZ[: sizes["p"]]
    assert metadata.path == saved_acquisition
    assert metadata.storage_format == "opm-v2-ome-zarr-v3"
    assert metadata.mode == mode
    assert metadata.ao_config == ao
    assert metadata.confocal_ao == (CONFOCAL_AO if ao is not None else None)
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
        simulation_parameters["lab_scenes"]["overlap_zx"]
        if sizes["p"] > 1
        else (None, None)
    )
    assert metadata.pixel_size_um == microscope["pixel_size_um"]
    assert metadata.angle_deg == microscope["angle_deg"]
    assert metadata.orientation_map == {"camera_XYstage_orientation": "normal"}
    assert metadata.camera_name == "ORCA-Fusion BT"
    assert metadata.camera_roi_x_start == 16
    assert metadata.camera_offset == camera.offset_adu
    assert metadata.camera_conversion == camera.electrons_per_adu
    assert metadata.deconvolution["read_noise"] == {
        "rms": camera.read_noise_e,
        "units": "electrons",
    }
