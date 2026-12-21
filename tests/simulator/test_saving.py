"""Check opm-v2 serialization independently of optics and camera noise."""

from typing import get_args

import pytest
from useq import MDAEvent
from yaozarrs import open_group

from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.camera import ScanMode
from opm_processing.simulation.optics import scan_axes
from opm_processing.simulation.saving import save_acquisition, save_simulation

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("mode", get_args(ScanMode))
def test_save_simulation(
    tmp_path,
    lab_scene_factory,
    simulation_parameters,
    camera_calibration,
    optical_settings,
    exposure_ms,
    mode,
):
    """Preserve known ADC codes, calibration and coordinates for every plane."""
    step, profile, nm = optical_settings
    scene = lab_scene_factory("points")
    scans, _, _ = scan_axes(scene, simulation_parameters, step)
    camera = camera_calibration
    height, width = camera.shape_yx
    ramp = xp.arange(height * width, dtype=xp.uint16).reshape(height, width)
    frames = ramp + xp.arange(len(scans), dtype=xp.uint16)[:, None, None]
    path = save_simulation(
        tmp_path / "scan.ome.zarr",
        to_host(frames),
        scene,
        simulation_parameters,
        wavelength_nm=nm,
        profile=profile,
        scan_step_um=step,
        exposure_ms=exposure_ms,
        mode=mode,
    )

    root = open_group(path)
    opm = root.attrs["opm_v2"]
    assert opm["storage_backend"] == "tensorstore"
    assert opm["index_sizes"] == {"t": 1, "p": 1, "z": len(scans), "c": 1}
    assert opm["acquisition_order"] == ["t", "p", "z", "c"]
    assert opm["configuration"] == {
        "acq_config": {"opm_mode": mode},
        "target": scene.kind,
        "profile": profile,
    }
    image = root.ome_metadata()
    scale = image.multiscales[0].datasets[0].scale_transform.scale
    pixel = simulation_parameters["microscope"]["pixel_size_um"]
    assert tuple(scale) == (1, 1, step, pixel, pixel)
    assert image.omero.channels[0].label == f"{nm}nm"
    recorded = root["0"].to_tensorstore().read().result()
    assert recorded.dtype == xp.uint16
    xp.testing.assert_array_equal(xp.asarray(recorded), frames[None, None])

    records = root.attrs["ome_writers"]["frame_metadata"]
    step_key = "scan_axis_step_um" if mode == "stage" else "image_mirror_step_um"
    for i, (record, scan) in enumerate(zip(records, scans.tolist(), strict=True)):
        assert record["event_index"] == {"t": 0, "p": 0, "z": i, "c": 0}
        assert record["storage_index"] == [0, 0, i]
        assert record["exposure_time"] == exposure_ms / 1000
        event = record["event_metadata"]
        assert event["DAQ"][step_key] == step
        assert event["DAQ"]["current_channel"] == f"{nm}nm"
        assert event["DAQ"]["mode"] == mode
        assert (
            event["OPM"]["angle_deg"]
            == simulation_parameters["microscope"]["angle_deg"]
        )
        assert event["Stage"]["x_pos"] == (-scan if mode == "stage" else 0)
        assert event["Camera"] == {
            "exposure_ms": exposure_ms,
            "camera_crop_x": width,
            "camera_crop_y": height,
            "offset": camera.offset_adu,
            "e_to_ADU": camera.electrons_per_adu,
            "read_noise_e": camera.read_noise_e,
        }


def test_save_projection(
    tmp_path,
    lab_scene_factory,
    simulation_parameters,
    camera_calibration,
    optical_settings,
    exposure_ms,
):
    """Store one calibrated YX frame without a scan axis."""
    step, profile, nm = optical_settings
    camera = camera_calibration
    height, width = camera.shape_yx
    frame = xp.arange(height * width, dtype=xp.uint16).reshape(height, width)
    path = save_simulation(
        tmp_path / "projection.ome.zarr",
        [to_host(frame)],
        lab_scene_factory("points"),
        simulation_parameters,
        wavelength_nm=nm,
        profile=profile,
        scan_step_um=step,
        exposure_ms=exposure_ms,
        mode="projection",
    )

    root = open_group(path)
    opm = root.attrs["opm_v2"]
    assert opm["index_sizes"] == {"t": 1, "p": 1, "c": 1}
    assert opm["acquisition_order"] == ["t", "p", "c"]
    assert opm["configuration"]["scan_step_um"] == step
    pixel = simulation_parameters["microscope"]["pixel_size_um"]
    scale = root.ome_metadata().multiscales[0].datasets[0].scale_transform.scale
    assert tuple(scale) == (1, 1, pixel, pixel)
    (record,) = root.attrs["ome_writers"]["frame_metadata"]
    assert record["event_index"] == {"t": 0, "p": 0, "c": 0}
    assert record["storage_index"] == [0, 0]
    assert record["exposure_time"] == exposure_ms / 1000
    event = record["event_metadata"]
    assert event["DAQ"] == {"mode": "projection", "current_channel": f"{nm}nm"}
    assert event["Camera"]["offset"] == camera.offset_adu
    assert event["Camera"]["read_noise_e"] == camera.read_noise_e
    assert event["Camera"]["e_to_ADU"] == camera.electrons_per_adu
    recorded = root["0"].to_tensorstore().read().result()
    xp.testing.assert_array_equal(xp.asarray(recorded), frame[None, None])


@pytest.mark.parametrize("count", [2, 4])
def test_frame_count_must_match_events(tmp_path, camera_calibration, count):
    """Reject missing or extra frames in a three-plane acquisition."""
    events = [MDAEvent(index={"z": i}) for i in range(3)]
    frames = xp.arange(count, dtype=xp.uint16)[:, None, None]
    with pytest.raises(ValueError, match="zip"):
        save_acquisition(
            tmp_path / "incomplete.ome.zarr",
            to_host(xp.broadcast_to(frames, (count, *camera_calibration.shape_yx))),
            events=events,
            index_sizes={"z": len(events)},
            acquisition_order=("z",),
            pixel_size_um=0.115,
            acquisition_metadata={},
        )
