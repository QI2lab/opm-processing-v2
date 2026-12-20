"""Read opm-v2 acquisition plans through the metadata loader used by process."""

from itertools import product, repeat
from pathlib import Path

import pytest
import tensorstore as ts
from fsspec.implementations.local import LocalFileSystem
from tests.fixtures.optics import CHANNELS_NM, EXPOSURES_MS, SCAN_STEPS_UM
from useq import MDAEvent

from opm_processing.dataio.acquisition import ChannelMetadata
from opm_processing.process import load_acquisition_metadata
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.saving import save_acquisition

pytestmark = pytest.mark.unit

POSITIONS_YZ = ((0, 0), (12, -3))
LASER_POWERS = {488: 10.0, 637: 25.0}


@pytest.fixture(scope="session")
def uniform_frame(camera_calibration):
    """Create the shared camera frame before pyfakefs hides CUDA's headers."""
    return to_host(xp.full((8, 16), camera_calibration.offset_adu, dtype=xp.uint16))


@pytest.fixture
def acquisition_path(fs_module, monkeypatch, request):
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
    return Path(f"{request.node.callspec.id}.ome.zarr").resolve()


def acquisition_plans():
    """Pair each stored wavelength with each exposure, alone and in two-channel scans."""
    scans = [("projection", None), *product(("mirror", "stage"), SCAN_STEPS_UM)]
    channels = [((nm, ms),) for nm, ms in product(CHANNELS_NM, EXPOSURES_MS)]
    channels.extend(
        tuple(zip(CHANNELS_NM, times, strict=True))
        for times in product(EXPOSURES_MS, repeat=len(CHANNELS_NM))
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
            mode, step, sizes, plan, id=f"{name}-t{times}-p{positions}-{labels}"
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
        acquisition_metadata={"acq_config": config},
    )


@pytest.mark.parametrize("mode,step,sizes,channels", list(acquisition_plans()))
def test_acquisition_metadata(
    saved_acquisition,
    camera_calibration,
    simulation_parameters,
    mode,
    step,
    sizes,
    channels,
):
    """Round-trip scan geometry, timing, channel settings and detector calibration."""
    metadata = load_acquisition_metadata(saved_acquisition)
    camera = camera_calibration
    microscope = simulation_parameters["microscope"]
    positions = POSITIONS_YZ[: sizes["p"]]
    assert metadata.path == saved_acquisition
    assert metadata.storage_format == "opm-v2-ome-zarr-v3"
    assert metadata.mode == mode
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
