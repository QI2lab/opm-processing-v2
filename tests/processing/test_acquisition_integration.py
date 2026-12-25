"""Read raw simulator acquisitions through the same entry points as process."""

import pytest
from tests.fixtures.optics import SCENE_POSITIONS, position_image
from yaozarrs import open_group

from opm_processing.dataio.acquisition import (
    ChannelMetadata,
    open_acquisition_datastore,
)
from opm_processing.dataio.ngff import round_spatial_values
from opm_processing.process import load_acquisition_metadata
from opm_processing.simulation.backend import xp

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "target, mode",
    [
        ("line-pairs", "mirror"),
        ("line-pairs", "stage"),
        ("line-pairs", "projection"),
        ("spheres", "stage"),
    ],
)
def test_read_simulated_acquisition(
    target, mode, saved_acquisitions, simulation_parameters, camera_calibration
):
    """Match the logical position axis, camera codes and scan endpoints to the store."""
    microscope = simulation_parameters["microscope"]
    step = microscope["scan_step_um"]
    nm, ms = 488, 0.5
    channel = f"{nm}nm"
    path = saved_acquisitions(target, (step, "uniform", nm), ms, mode)
    metadata = load_acquisition_metadata(path)
    data = open_acquisition_datastore(metadata)

    assert metadata.mode == mode
    assert metadata.axes == tuple("tpcyx" if mode == "projection" else "tpczyx")
    assert data.shape == metadata.shape
    assert metadata.tile_count == len(SCENE_POSITIONS[target])
    assert metadata.scan_axis == ("x" if mode == "stage" else None)
    assert metadata.scan_axis_step_um == (None if mode == "projection" else step)
    assert metadata.pixel_size_um == microscope["pixel_size_um"]
    assert metadata.angle_deg == microscope["angle_deg"]
    assert metadata.camera_offset == camera_calibration.offset_adu
    assert metadata.camera_conversion == camera_calibration.electrons_per_adu
    assert metadata.deconvolution["read_noise"] == {
        "rms": camera_calibration.read_noise_e,
        "units": "electrons",
    }
    assert metadata.channels == (
        ChannelMetadata(
            0, channel, nm, ms, microscope["laser_powers_percent"][channel]
        ),
    )

    root = open_group(path)
    for p in range(metadata.tile_count):
        image = position_image(root, p)
        stored = image["0"].to_tensorstore().read().result()
        pixels = data[:, p].read().result()
        assert pixels.dtype == stored.dtype == xp.uint16
        xp.testing.assert_array_equal(xp.asarray(pixels), xp.asarray(stored))

        records = image.attrs["ome_writers"]["frame_metadata"]
        assert metadata.scan_position_count == len(records)
        start = records[0]["event_metadata"]["Stage"]["physical_stage_command_um"]
        end = records[-1]["event_metadata"]["Stage"]["physical_stage_command_um"]
        assert metadata.stage_positions_zxy[p] == (start["z"], start["x"], start["y"])
        assert metadata.scan_start_positions_xyz[p] == (
            start["x"],
            start["y"],
            start["z"],
        )
        assert round_spatial_values(metadata.scan_end_positions_xyz[p]) == (
            end["x"],
            end["y"],
            end["z"],
        )
