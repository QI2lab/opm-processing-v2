"""Verify complete saved acquisitions before any image processing."""

from hashlib import sha256

import pytest

from opm_processing.dataio.acquisition import (
    inspect_acquisition,
    open_acquisition_datastore,
)
from tests.simulation.backend import xp
from tests.simulation.optics import scan_axes


@pytest.mark.integration
def test_saved_simulation(
    saved_acquisition,
    simulation_parameters,
    scene_name,
    lab_scene_factory,
    optical_settings,
    exposure_ms,
    scan_mode,
):
    """Read every recorded plane in order and compare with the camera byte stream."""
    path, expected_digest = saved_acquisition
    scene = lab_scene_factory(scene_name)
    step, _, nm = optical_settings
    scans, _, _ = scan_axes(scene, simulation_parameters, step)
    stage = scan_mode == "stage"
    positions = [
        (-float(z), float(scans[0]) if stage else 0, float(x))
        for z in scene.roi_z_um
        for x in scene.roi_x_um
    ]
    metadata = inspect_acquisition(path)
    assert metadata.shape == (1, len(positions), 1, len(scans), 256, 1900)
    assert metadata.mode == scan_mode
    assert metadata.scan_axis_reversed == stage
    assert metadata.scan_axis_step_um == step
    assert metadata.pixel_size_um == 0.115
    assert metadata.angle_deg == 30
    assert metadata.camera_offset == 100
    assert metadata.camera_conversion == 0.24
    assert metadata.channels[0].wavelength_nm == nm
    assert metadata.channels[0].exposure_ms == exposure_ms
    xp.testing.assert_allclose(metadata.stage_positions_zxy, positions)

    source = open_acquisition_datastore(metadata)
    checksum = sha256()
    for position in range(len(positions)):
        for index in range(len(scans)):
            frame = source[0, position, 0, index].read().result()
            assert frame.dtype == xp.uint16
            checksum.update(frame)
    assert checksum.digest() == expected_digest
