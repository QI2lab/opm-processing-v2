"""Round-trip prescribed camera codes through the real opm-v2 writer."""

from math import prod

import pytest
from useq import MDAEvent
from yaozarrs import open_group

from opm_processing.dataio.acquisition import (
    inspect_acquisition,
    open_acquisition_datastore,
)
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.saving import save_acquisition

pytestmark = pytest.mark.unit


def test_save_acquisition(
    tmp_path,
    simulation_parameters,
    scene_name,
    optical_settings,
    exposure_ms,
    scan_mode,
):
    """Check frame order, recorded settings and exact uint16 codes without rendering."""
    step, profile, nm = optical_settings
    layout = simulation_parameters["lab_scenes"]["roi_count_zx"]
    positions = int(prod(layout)) if scene_name == "spheres" else 1
    sizes = {"t": 1, "p": positions, "z": 3, "c": 1}
    events = [
        MDAEvent(
            index={"t": 0, "p": p, "z": z, "c": 0},
            exposure=exposure_ms,
            metadata={
                "DAQ": {"current_channel": f"{nm}nm", "scan_axis_step_um": step},
                "Stage": {
                    "x_pos": z * step if scan_mode == "stage" else 0,
                    "y_pos": p,
                    "z_pos": 0,
                },
            },
        )
        for p, z in xp.ndindex(positions, sizes["z"])
    ]
    # Index-coded frames exercise serialization independently of the camera model.
    shape = (positions, sizes["z"], *simulation_parameters["camera_shape_yx"])
    pixels = xp.arange(prod(shape), dtype=xp.uint16).reshape(shape)
    config = {
        "acq_config": {"opm_mode": scan_mode},
        "target": scene_name,
        "profile": profile,
    }
    path = save_acquisition(
        tmp_path / "scan.ome.zarr",
        (to_host(frame) for stack in pixels for frame in stack),
        events=events,
        index_sizes=sizes,
        acquisition_order=tuple(sizes),
        pixel_size_um=simulation_parameters["microscope"]["pixel_size_um"],
        acquisition_metadata=config,
    )
    attrs = open_group(path).attrs["opm_v2"]
    assert attrs["storage_backend"] == "tensorstore"
    assert attrs["configuration"] == config
    metadata = inspect_acquisition(path)
    assert metadata.mode == scan_mode
    assert metadata.scan_axis_step_um == step
    assert metadata.pixel_size_um == 0.115
    assert metadata.channels[0].wavelength_nm == nm
    assert metadata.channels[0].exposure_ms == exposure_ms
    assert metadata.stage_positions_zxy == tuple((0, 0, p) for p in range(positions))
    recorded = open_acquisition_datastore(metadata).read().result()
    xp.testing.assert_array_equal(recorded, pixels[None, :, None], strict=True)


@pytest.mark.parametrize("frame_count", [2, 4])
def test_save_requires_one_frame_per_event(tmp_path, frame_count):
    """Fail on an incomplete or overlong input stream."""
    events = [MDAEvent(index={"z": z}) for z in range(3)]
    frames = (to_host(xp.full((8, 16), z, dtype=xp.uint16)) for z in range(frame_count))
    with pytest.raises(ValueError, match="zip"):
        save_acquisition(
            tmp_path / "incomplete.ome.zarr",
            frames,
            events=events,
            index_sizes={"z": 3},
            acquisition_order=("z",),
            pixel_size_um=0.115,
            acquisition_metadata={},
        )
