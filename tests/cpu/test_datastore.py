"""Check the processing reader against complete simulated opm-v2 acquisitions."""

from hashlib import sha256

import pytest
from yaozarrs import open_group

from opm_processing.dataio.acquisition import (
    inspect_acquisition,
    open_acquisition_datastore,
)
from opm_processing.simulation.backend import xp
from opm_processing.simulation.optics import scan_axes


@pytest.mark.integration
def test_acquisition_datastore(
    saved_acquisition,
    simulation_parameters,
    scene_name,
    lab_scene_factory,
    optical_settings,
    exposure_ms,
    scan_mode,
):
    """Verify the acquisition plan, every frame record and the raw camera bytes."""
    path, expected_digest = saved_acquisition
    scene = lab_scene_factory(scene_name)
    step, profile, nm = optical_settings
    scans, _, _ = scan_axes(scene, simulation_parameters, step)
    stage = scan_mode == "stage"
    positions = [
        (-float(z), float(scans[0]) if stage else 0, float(x))
        for z in scene.roi_z_um
        for x in scene.roi_x_um
    ]
    root = open_group(path)
    metadata = inspect_acquisition(path, root=root)
    metadata.validate_processing_calibration()
    assert metadata.axes == tuple("tpczyx")
    assert metadata.shape == (1, len(positions), 1, len(scans), 256, 1900)
    assert metadata.acquisition_order == tuple("tpzc")
    assert metadata.mode == scan_mode
    assert metadata.scan_axis == ("x" if stage else None)
    assert metadata.scan_axis_reversed == stage
    assert metadata.scan_axis_step_um == step
    assert metadata.pixel_size_um == 0.115
    assert metadata.angle_deg == 30
    assert metadata.camera_offset == 100
    assert metadata.camera_conversion == 0.24
    assert metadata.deconvolution["read_noise"] == {"rms": 1.6, "units": "electrons"}
    assert metadata.channel_names == (f"{nm}nm",)
    assert metadata.channels[0].wavelength_nm == nm
    assert metadata.channels[0].exposure_ms == exposure_ms
    assert metadata.acquired_plane_count == len(scans)
    assert metadata.plane_period_s == exposure_ms / 1000
    xp.testing.assert_allclose(metadata.stage_positions_zxy, positions)
    if len(positions) > 1:
        assert (metadata.z_axis_overlap, metadata.tile_axis_overlap) == tuple(
            simulation_parameters["lab_scenes"]["overlap_zx"]
        )

    plan = root.attrs["opm_v2"]
    assert plan["index_sizes"] == {"t": 1, "p": len(positions), "z": len(scans), "c": 1}
    assert plan["storage_backend"] == "tensorstore"
    assert plan["configuration"]["acq_config"]["opm_mode"] == scan_mode
    assert plan["configuration"]["target"] == scene_name
    assert plan["configuration"]["profile"] == profile
    assert (
        plan["summary_metadata"]["image_infos"][0]["pixel_size_um"]
        == metadata.pixel_size_um
    )

    source = open_acquisition_datastore(metadata)
    assert source.shape == metadata.shape
    checksum = sha256()
    scan_x = scans.tolist() if stage else [0.0] * len(scans)
    for position, (z, _, y) in enumerate(positions):
        image = root if len(positions) == 1 else root[str(position)]
        _check_image_metadata(image, metadata, position, scan_x, y, z)
        volume = source[0, position, 0].read().result()
        assert volume.dtype == xp.uint16
        checksum.update(volume)
    assert checksum.digest() == expected_digest


def _check_image_metadata(image, metadata, position, scan_x, y, z):
    """Match the OME axes and all frame indices and coordinates to one planned ROI."""
    ome = image.ome_metadata()
    scale = ome.multiscales[0]
    assert tuple(axis.name for axis in scale.axes) == tuple("tczyx")
    assert all(axis.unit == "micrometer" for axis in scale.axes[-3:])
    assert ome.omero.channels[0].label == metadata.channels[0].name
    pixel = metadata.pixel_size_um
    dataset = scale.datasets[0]
    assert tuple(dataset.scale_transform.scale[-3:]) == (
        metadata.scan_axis_step_um,
        pixel,
        pixel,
    )
    assert tuple(dataset.translation_transform.translation[-3:]) == (z, y, scan_x[0])
    xp.testing.assert_allclose(
        metadata.scan_start_positions_xyz[position], (scan_x[0], y, z)
    )
    xp.testing.assert_allclose(
        metadata.scan_end_positions_xyz[position], (scan_x[-1], y, z)
    )

    step_key = (
        "scan_axis_step_um" if metadata.mode == "stage" else "image_mirror_step_um"
    )
    records = image.attrs["ome_writers"]["frame_metadata"]
    for index, (x, record) in enumerate(zip(scan_x, records, strict=True)):
        assert record["event_index"] == {"t": 0, "p": position, "z": index, "c": 0}
        assert record["storage_index"] == [0, 0, index]
        assert record["exposure_time"] == metadata.channels[0].exposure_ms / 1000
        frame = record["event_metadata"]
        assert frame["DAQ"][step_key] == metadata.scan_axis_step_um
        assert frame["DAQ"]["mode"] == metadata.mode
        assert frame["DAQ"]["current_channel"] == metadata.channels[0].name
        assert frame["OPM"]["angle_deg"] == metadata.angle_deg
        assert frame["Stage"] == {"x_pos": x, "y_pos": y, "z_pos": z}
        camera = frame["Camera"]
        assert camera["exposure_ms"] == metadata.channels[0].exposure_ms
        assert (camera["camera_crop_y"], camera["camera_crop_x"]) == metadata.shape[-2:]
        assert camera["offset"] == metadata.camera_offset
        assert camera["e_to_ADU"] == metadata.camera_conversion
        assert camera["read_noise_e"] == metadata.deconvolution["read_noise"]["rms"]
