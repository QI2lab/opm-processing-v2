"""Check opm-v2 serialization independently of optics and camera noise."""

from itertools import repeat

import pytest
from tests.fixtures.optics import (
    PROJECTION_EXPOSURES_MS,
    check_simulation_metadata,
    position_image,
    projection_settings,
    scan_modes,
)
from yaozarrs import open_group

from opm_processing.simulation.backend import to_host, xp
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


def _check_image(root, scene, frames, config, settings, exposure_ms, mode):
    """Check the complete point-scene configuration and each stored ADC code."""
    check_simulation_metadata(root, scene.kind, settings, exposure_ms, mode, config)
    opm = root.attrs["opm_v2"]
    assert opm["storage_backend"] == "tensorstore"
    recorded = opm["configuration"]
    assert set(recorded) == {
        "acq_config",
        "target",
        "centers_xyz_um",
        "profile",
        "simulation",
    }
    assert recorded["acq_config"] == {"opm_mode": mode}
    assert recorded["centers_xyz_um"] == scene.centers_xyz_um.tolist()

    pixels = root["0"].to_tensorstore().read().result()
    assert pixels.dtype == xp.uint16
    xp.testing.assert_array_equal(xp.asarray(pixels), frames[None, None])


def _check_event(record, camera, microscope, mode, nm, exposure_ms, stage_x):
    """Match the camera, laser and physical stage command to the supplied frame."""
    assert record["exposure_time"] == exposure_ms / 1000
    event = record["event_metadata"]
    channel = f"{nm}nm"
    daq = event["DAQ"]
    assert daq["mode"] == mode
    assert daq["current_channel"] == channel
    assert daq["laser_powers"] == [microscope["laser_powers_percent"][channel]]
    assert event["OPM"]["angle_deg"] == microscope["angle_deg"]
    assert event["Stage"]["physical_stage_command_um"] == {"x": stage_x, "y": 0, "z": 0}
    assert event["Stage"]["x_pos"] == stage_x

    height, width = camera.shape_yx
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


@scan_modes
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
    """Follow the signed stage trajectory or the mirror sweep in recorded Z order."""
    step, profile, nm = optical_settings
    scene = lab_scene_factory("points")
    scans = scan_axes(scene, simulation_parameters, step).s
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
    _check_image(
        root, scene, frames, simulation_parameters, optical_settings, exposure_ms, mode
    )
    opm = root.attrs["opm_v2"]
    assert opm["index_sizes"] == {"t": 1, "p": 1, "z": len(scans), "c": 1}
    assert opm["acquisition_order"] == ["t", "p", "z", "c"]
    microscope = simulation_parameters["microscope"]
    pixel = microscope["pixel_size_um"]
    image = root.ome_metadata()
    scale = image.multiscales[0].datasets[0].scale_transform.scale
    assert tuple(scale) == (1, 1, step, pixel, pixel)
    assert image.omero.channels[0].label == f"{nm}nm"

    records = root.attrs["ome_writers"]["frame_metadata"]
    for i, (record, scan) in enumerate(
        zip(records, scans.round(3).tolist(), strict=True)
    ):
        assert record["event_index"] == {"t": 0, "p": 0, "z": i, "c": 0}
        assert record["storage_index"] == [0, 0, i]
        daq = record["event_metadata"]["DAQ"]
        if mode == "stage":
            assert daq["scan_axis_step_um"] == -step
        else:
            assert daq["image_mirror_step_um"] == step
            assert daq["image_mirror_range_um"] == len(scans) * step
        stage_x = -scan if mode == "stage" else 0
        _check_event(
            record, camera_calibration, microscope, mode, nm, exposure_ms, stage_x
        )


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
    """A continuous sweep records one XY image and no hardware Z step."""
    step, profile, nm = optical_settings
    scene = lab_scene_factory("points")
    path = save_simulation(
        tmp_path / "projection.ome.zarr",
        [to_host(camera_ramp)],
        scene,
        simulation_parameters,
        wavelength_nm=nm,
        profile=profile,
        scan_step_um=step,
        exposure_ms=exposure_ms,
        mode="projection",
    )

    root = open_group(path)
    _check_image(
        root,
        scene,
        camera_ramp,
        simulation_parameters,
        optical_settings,
        exposure_ms,
        "projection",
    )
    opm = root.attrs["opm_v2"]
    assert opm["index_sizes"] == {"t": 1, "p": 1, "c": 1}
    assert opm["acquisition_order"] == ["t", "p", "c"]
    microscope = simulation_parameters["microscope"]
    pixel = microscope["pixel_size_um"]
    scale = root.ome_metadata().multiscales[0].datasets[0].scale_transform.scale
    assert tuple(scale) == (1, 1, pixel, pixel)

    (record,) = root.attrs["ome_writers"]["frame_metadata"]
    assert record["event_index"] == {"t": 0, "p": 0, "c": 0}
    assert record["storage_index"] == [0, 0]
    daq = record["event_metadata"]["DAQ"]
    assert daq["image_mirror_range_um"] == camera_calibration.shape_yx[0] * pixel
    assert daq["image_mirror_step_um"] is None
    _check_event(
        record, camera_calibration, microscope, "projection", nm, exposure_ms, stage_x=0
    )
