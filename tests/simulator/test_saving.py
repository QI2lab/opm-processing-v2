"""Check opm-v2 serialization independently of optics and camera noise."""

from itertools import repeat
from typing import get_args

import pytest
from opm_v2.utils.metadata_serialization import json_metadata
from tests.fixtures.optics import (
    PROJECTION_EXPOSURES_MS,
    position_image,
    projection_settings,
)
from yaozarrs import open_group

from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.camera import ScanMode
from opm_processing.simulation.saving import save_simulation
from opm_processing.simulation.scan import scan_axes

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def camera_ramp(camera_calibration):
    """Distinguish the recorded coordinates of every camera frame."""
    height, width = camera_calibration.shape_yx
    return xp.arange(height * width, dtype=xp.uint16).reshape(height, width)


def test_mosaic_stage_coordinates(
    tmp_path, lab_scene_factory, simulation_parameters, camera_ramp
):
    """Preserve physical XYZ and a common laboratory origin across all depths."""
    scene = lab_scene_factory("spheres")
    step = simulation_parameters["microscope"]["scan_step_um"]
    scans = (-step, 0.0, step)
    path = save_simulation(
        tmp_path / "mosaic.ome.zarr",
        repeat(to_host(camera_ramp), len(scene.positions) * len(scans)),
        scene,
        simulation_parameters,
        wavelength_nm=488,
        profile="uniform",
        scan_step_um=step,
        exposure_ms=10.0,
        mode="stage",
        scans=scans,
    )
    root = open_group(path)
    assert (
        root.attrs["opm_v2"]["configuration"]["centers_xyz_um"]
        == scene.centers_xyz_um.tolist()
    )
    for position, (z, y, x) in enumerate(scene.positions):
        image = position_image(root, position)
        records = image.attrs["ome_writers"]["frame_metadata"]
        for scan, record in zip(scans, records, strict=True):
            stage = record["event_metadata"]["Stage"]
            assert stage["physical_stage_command_um"] == {
                "x": round(-float(scene.roi_y_um[y]) - scan, 3),
                "y": round(float(scene.roi_x_um[x]), 3),
                "z": round(-float(scene.roi_z_um[z]), 3),
            }
            assert stage["laboratory_scan_um"]["z"] == round(
                float(scene.roi_z_um[z]), 3
            )


@pytest.mark.parametrize("mode", get_args(ScanMode))
def test_save_simulation(
    tmp_path,
    lab_scene_factory,
    simulation_parameters,
    camera_calibration,
    camera_ramp,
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
    frames = camera_ramp + xp.arange(len(scans), dtype=xp.uint16)[:, None, None]
    path = save_simulation(
        tmp_path / "scan.ome.zarr",
        to_host(frames),
        scene,
        simulation_parameters,
        scans=scans,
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
    expected = json_metadata(simulation_parameters)
    expected["microscope"]["scan_step_um"] = step
    assert opm["configuration"] == {
        "acq_config": {"opm_mode": mode},
        "target": scene.kind,
        "centers_xyz_um": scene.centers_xyz_um.tolist(),
        "profile": profile,
        "simulation": expected,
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
    for i, (record, scan) in enumerate(
        zip(records, scans.round(3).tolist(), strict=True)
    ):
        assert record["event_index"] == {"t": 0, "p": 0, "z": i, "c": 0}
        assert record["storage_index"] == [0, 0, i]
        assert record["exposure_time"] == exposure_ms / 1000
        event = record["event_metadata"]
        assert event["DAQ"][step_key] == (-step if mode == "stage" else step)
        if mode == "mirror":
            assert event["DAQ"]["image_mirror_range_um"] == len(scans) * step
        assert event["DAQ"]["current_channel"] == f"{nm}nm"
        assert event["DAQ"]["laser_powers"] == [
            simulation_parameters["microscope"]["laser_powers_percent"][f"{nm}nm"]
        ]
        assert event["DAQ"]["mode"] == mode
        assert (
            event["OPM"]["angle_deg"]
            == simulation_parameters["microscope"]["angle_deg"]
        )
        assert event["Stage"]["physical_stage_command_um"] == {
            "x": -scan if mode == "stage" else 0,
            "y": 0,
            "z": 0,
        }
        assert event["Stage"]["x_pos"] == (-scan if mode == "stage" else 0)
        assert event["Camera"] == {
            "exposure_ms": exposure_ms,
            "camera_crop_x": width,
            "camera_crop_y": height,
            "camera_center_x": 0 if mode == "stage" else width // 2,
            "camera_center_y": 0 if mode == "stage" else height // 2,
            "offset": camera.offset_adu,
            "e_to_ADU": camera.electrons_per_adu,
            "read_noise_e": camera.read_noise_e,
        }


@pytest.mark.parametrize("exposure_ms", PROJECTION_EXPOSURES_MS, indirect=True)
@projection_settings
def test_save_projection(
    tmp_path,
    lab_scene_factory,
    simulation_parameters,
    camera_calibration,
    camera_ramp,
    optical_settings,
    exposure_ms,
):
    """Store one calibrated YX frame without a scan axis."""
    step, profile, nm = optical_settings
    camera = camera_calibration
    path = save_simulation(
        tmp_path / "projection.ome.zarr",
        [to_host(camera_ramp)],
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
    assert opm["configuration"]["simulation"]["microscope"]["scan_step_um"] == step
    pixel = simulation_parameters["microscope"]["pixel_size_um"]
    scale = root.ome_metadata().multiscales[0].datasets[0].scale_transform.scale
    assert tuple(scale) == (1, 1, pixel, pixel)
    (record,) = root.attrs["ome_writers"]["frame_metadata"]
    assert record["event_index"] == {"t": 0, "p": 0, "c": 0}
    assert record["storage_index"] == [0, 0]
    assert record["exposure_time"] == exposure_ms / 1000
    event = record["event_metadata"]
    assert event["DAQ"]["mode"] == "projection"
    assert event["DAQ"]["image_mirror_range_um"] == camera.shape_yx[0] * pixel
    assert event["DAQ"]["image_mirror_step_um"] is None
    assert event["DAQ"]["current_channel"] == f"{nm}nm"
    assert event["Stage"]["physical_stage_command_um"] == {"x": 0, "y": 0, "z": 0}
    assert event["Camera"]["offset"] == camera.offset_adu
    assert event["Camera"]["read_noise_e"] == camera.read_noise_e
    assert event["Camera"]["e_to_ADU"] == camera.electrons_per_adu
    recorded = root["0"].to_tensorstore().read().result()
    xp.testing.assert_array_equal(xp.asarray(recorded), camera_ramp[None, None])
