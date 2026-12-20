"""Integrate the fine optical field, calibrated camera and opm-v2 writer."""

from functools import cache
from typing import get_args

import pytest
from yaozarrs import open_group

from opm_processing.simulation import simulate_acquisition
from opm_processing.simulation.backend import xp
from opm_processing.simulation.camera import (
    ScanMode,
    bin_photon_rate,
    bin_sensor_pixels,
    capture,
    capture_scan,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="session")
def saved_acquisitions(tmp_path_factory, simulation_parameters):
    """Share one complete OME-Zarr per setup across all its ROI checks."""
    directory = tmp_path_factory.mktemp("simulation")

    @cache
    def acquire(target, settings, exposure_ms, mode):
        step, profile, nm = settings
        name = f"{target}_{profile}_{nm}nm_{step}um_{exposure_ms}ms_{mode}.ome.zarr"
        return simulate_acquisition(
            directory / name,
            target,
            wavelength_nm=nm,
            profile=profile,
            scan_step_um=step,
            exposure_ms=exposure_ms,
            mode=mode,
            config=simulation_parameters,
        )

    return acquire


def test_sensor_sampling(optical_volume, camera_calibration):
    """Conserve photon rate on every plane, including fractional sensor bins."""
    for plane in optical_volume:
        sensor = bin_photon_rate(plane, camera_calibration)
        fine = plane.photons_per_ms
        xp.testing.assert_allclose(
            sensor.sum(), fine.sum(dtype=xp.float64), rtol=xp.finfo(fine.dtype).eps
        )

    # Splitting each constant-rate cell into two half-height cells preserves it.
    center = optical_volume[len(optical_volume) // 2]
    split = xp.repeat(center.photons_per_ms, 2, axis=0) / 2
    xp.testing.assert_allclose(
        bin_sensor_pixels(split, camera_calibration),
        bin_photon_rate(center, camera_calibration),
        rtol=xp.finfo(center.photons_per_ms.dtype).eps,
    )


def test_capture_order_and_seed(
    optical_volume, camera_volume, camera_calibration, scene_roi, exposure_ms
):
    """A seeded scan must reproduce consecutive exposures in optical plane order."""
    _, roi = scene_roi
    repeat = capture_scan(
        optical_volume,
        camera_calibration,
        exposure_ms=exposure_ms,
        mode="mirror",
        roi_zx=roi,
        seed=0,
    )
    assert not xp.array_equal(repeat, camera_volume)
    rng = xp.random.default_rng((0, *roi))
    for plane, frame in zip(optical_volume, repeat, strict=True):
        expected = capture(plane, camera_calibration, exposure_ms=exposure_ms, rng=rng)
        xp.testing.assert_array_equal(frame, expected)


@pytest.mark.parametrize("mode", get_args(ScanMode))
def test_saved_acquisition(
    saved_acquisitions,
    lab_scene,
    scene_roi,
    optical_settings,
    optical_volume,
    camera_volume,
    simulation_parameters,
    exposure_ms,
    mode,
):
    """Reopen each ROI and match its recorded planes to the in-memory camera scan."""
    target, (z, x) = scene_roi
    step, profile, nm = optical_settings
    path = saved_acquisitions(target, optical_settings, exposure_ms, mode)
    root = open_group(path)
    opm = root.attrs["opm_v2"]
    config = opm["configuration"]
    assert config["target"] == target
    assert config["profile"] == profile
    assert config["acq_config"]["opm_mode"] == mode

    position = z * len(lab_scene.roi_x_um) + x
    image = root
    if target == "spheres":
        layout = simulation_parameters["lab_scenes"]
        depth, lateral = layout["overlap_zx"]
        overlaps = config["acq_config"]["Positions"]
        assert overlaps["z_axis_overlap"] == depth
        assert overlaps["tile_axis_overlap"] == lateral
        series = root["OME"].ome_metadata().series
        assert len(series) == len(lab_scene.positions) == opm["index_sizes"]["p"]
        image = root[series[position]]

    metadata = image.ome_metadata()
    assert metadata.omero.channels[0].label == f"{nm}nm"
    assert metadata.multiscales[0].datasets[0].scale_transform.scale[2] == step
    records = image.attrs["ome_writers"]["frame_metadata"]
    for i, (plane, record) in enumerate(zip(optical_volume, records, strict=True)):
        assert record["event_index"] == {"t": 0, "p": position, "z": i, "c": 0}
        assert record["exposure_time"] == exposure_ms / 1000
        stage = record["event_metadata"]["Stage"]
        assert stage["x_pos"] == (-float(plane.scan_um) if mode == "stage" else 0)
        assert stage["y_pos"] == float(lab_scene.roi_x_um[x])
        assert stage["z_pos"] == -float(lab_scene.roi_z_um[z])

    stored = image["0"].to_tensorstore().read().result()
    assert stored.shape == (1, 1, len(optical_volume), 256, 1900)
    assert stored.dtype == xp.uint16
    xp.testing.assert_array_equal(xp.asarray(stored[0, 0]), camera_volume)
