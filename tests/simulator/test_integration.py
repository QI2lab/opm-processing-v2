"""Integrate the fine optical field, calibrated camera and opm-v2 writer."""

from dataclasses import replace
from itertools import product
from typing import get_args

import pytest
from tests.fixtures.optics import (
    CHANNELS_NM,
    EXPOSURES_MS,
    PROFILES,
    PROJECTION_EXPOSURES_MS,
    SCAN_STEPS_UM,
)
from useq import MDAEvent
from yaozarrs import open_group

from opm_processing.simulation import simulate_acquisition
from opm_processing.simulation.backend import signal, xp
from opm_processing.simulation.camera import (
    ScanMode,
    bin_photon_rate,
    bin_sensor_pixels,
    capture,
    capture_scan,
)
from opm_processing.simulation.optics import sum_projection
from opm_processing.simulation.saving import save_acquisition

pytestmark = pytest.mark.integration
PROJECTION_STEP_UM = 0.4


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
        roi_zx=roi,
        seed=0,
    )
    assert not xp.array_equal(repeat, camera_volume)
    rng = xp.random.default_rng((0, *roi))
    for plane, frame in zip(optical_volume, repeat, strict=True):
        expected = capture(plane, camera_calibration, exposure_ms=exposure_ms, rng=rng)
        xp.testing.assert_array_equal(frame, expected)


@pytest.mark.parametrize(
    "scene_roi", [("points", (0, 0))], indirect=True, ids=["points"]
)
@pytest.mark.parametrize(
    "optical_settings",
    [pytest.param((step, "uniform", 488), id=f"{step}um") for step in SCAN_STEPS_UM],
    indirect=True,
)
@pytest.mark.parametrize("exposure_ms", PROJECTION_EXPOSURES_MS, indirect=True)
def test_projection_correlation(
    optical_volume,
    simulation_parameters,
    camera_calibration,
    cartesian_point_projections,
    exposure_ms,
):
    """Compare the full camera image to the independent Cartesian Z sum."""
    angle = simulation_parameters["microscope"]["angle_deg"]
    summed = sum_projection(optical_volume, angle)
    observed = capture_scan((summed,), camera_calibration, exposure_ms=exposure_ms)[0]
    reference = cartesian_point_projections[exposure_ms]
    pearson = xp.corrcoef(observed.ravel(), reference.ravel())
    assert xp.round(pearson[0, 1], 2) >= 0.80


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
    scans = xp.asarray([plane.scan_um for plane in optical_volume]).round(3).tolist()
    y_pos = float(lab_scene.roi_x_um[x].round(3))
    z_pos = -float(lab_scene.roi_z_um[z].round(3))
    for i, (scan, record) in enumerate(zip(scans, records, strict=True)):
        assert record["event_index"] == {"t": 0, "p": position, "z": i, "c": 0}
        assert record["exposure_time"] == exposure_ms / 1000
        stage = record["event_metadata"]["Stage"]
        assert stage["x_pos"] == (-scan if mode == "stage" else 0)
        assert stage["y_pos"] == y_pos
        assert stage["z_pos"] == z_pos

    stored = image["0"].to_tensorstore().read().result()
    sensor_shape = simulation_parameters["camera_shape_yx"]
    assert stored.shape == (1, 1, len(optical_volume), *sensor_shape)
    assert stored.dtype == xp.uint16
    xp.testing.assert_array_equal(xp.asarray(stored[0, 0]), camera_volume)


@pytest.mark.parametrize("mode", get_args(ScanMode))
@pytest.mark.parametrize(
    "scene_roi", [("points", (0, 0))], indirect=True, ids=["points"]
)
@pytest.mark.parametrize(
    "optical_settings",
    [pytest.param((0.4, "uniform", nm), id=f"{nm}nm") for nm in CHANNELS_NM],
    indirect=True,
)
def test_saved_column_gain(
    tmp_path,
    simulation_parameters,
    camera_calibration,
    camera_gain_profile,
    optical_settings,
    optical_volume,
    exposure_ms,
    mode,
):
    """Preserve the detector response in every plane of a complete point scan."""
    step, profile, nm = optical_settings
    microscope = simulation_parameters["microscope"]
    settings = dict(microscope["camera"], detector_gain_x=camera_gain_profile)
    config = dict(simulation_parameters, microscope=dict(microscope, camera=settings))
    path = simulate_acquisition(
        tmp_path / "column-gain.ome.zarr",
        "points",
        wavelength_nm=nm,
        profile=profile,
        scan_step_um=step,
        exposure_ms=exposure_ms,
        mode=mode,
        config=config,
    )
    camera = replace(camera_calibration, detector_gain_x=camera_gain_profile)
    expected = capture_scan(optical_volume, camera, exposure_ms=exposure_ms)
    stored = open_group(path)["0"].to_tensorstore()[0, 0].read().result()
    xp.testing.assert_array_equal(xp.asarray(stored), expected)


@pytest.mark.parametrize("mode", get_args(ScanMode))
def test_saved_channel_time_series(
    tmp_path, saved_acquisitions, simulation_parameters, mode
):
    """Store interleaved channels as TCZYX with a distinct exposure at each time."""
    scans, records = {}, {}
    for (t, ms), (c, nm) in product(enumerate(EXPOSURES_MS), enumerate(CHANNELS_NM)):
        source = saved_acquisitions("points", (0.4, "uniform", nm), ms, mode)
        image = open_group(source)
        scans[t, c] = image["0"].to_tensorstore()[0, 0].read().result()
        records[t, c] = image.attrs["ome_writers"]["frame_metadata"]

    sizes = {
        "t": len(EXPOSURES_MS),
        "p": 1,
        "z": len(scans[0, 0]),
        "c": len(CHANNELS_NM),
    }
    indices = list(product(*map(range, sizes.values())))
    events = [
        MDAEvent(
            index={"t": t, "p": p, "z": z, "c": c},
            exposure=EXPOSURES_MS[t],
            metadata=records[t, c][z]["event_metadata"],
        )
        for t, p, z, c in indices
    ]
    frames = (scans[t, c][z] for t, _, z, c in indices)
    path = save_acquisition(
        tmp_path / "series.ome.zarr",
        frames,
        events=events,
        index_sizes=sizes,
        acquisition_order=tuple(sizes),
        pixel_size_um=simulation_parameters["microscope"]["pixel_size_um"],
        acquisition_metadata={"acq_config": {"opm_mode": mode}},
    )

    image = open_group(path)
    labels = [channel.label for channel in image.ome_metadata().omero.channels]
    assert labels == [f"{nm}nm" for nm in CHANNELS_NM]
    stored = image["0"].to_tensorstore()
    assert stored.shape == (sizes["t"], sizes["c"], *scans[0, 0].shape)
    for (t, c), scan in scans.items():
        xp.testing.assert_array_equal(
            xp.asarray(stored[t, c].read().result()), xp.asarray(scan)
        )
    for record, event in zip(
        image.attrs["ome_writers"]["frame_metadata"], events, strict=True
    ):
        assert record["event_index"] == dict(event.index)
        assert record["exposure_time"] == event.exposure / 1000


@pytest.mark.parametrize(
    "optical_settings",
    [
        pytest.param(
            (PROJECTION_STEP_UM, profile, nm), id=f"{PROJECTION_STEP_UM}-{profile}-{nm}"
        )
        for profile in PROFILES
        for nm in CHANNELS_NM
    ],
    indirect=True,
)
@pytest.mark.parametrize("exposure_ms", PROJECTION_EXPOSURES_MS, indirect=True)
def test_saved_projection(
    saved_acquisitions,
    lab_scene,
    scene_roi,
    optical_settings,
    optical_volume,
    camera_calibration,
    simulation_parameters,
    exposure_ms,
):
    """Match every stored projection to one exposure of the full optical sum."""
    target, (z, x) = scene_roi
    path = saved_acquisitions(target, optical_settings, exposure_ms, "projection")
    root = open_group(path)
    opm = root.attrs["opm_v2"]
    assert opm["configuration"]["scan_step_um"] == PROJECTION_STEP_UM
    assert opm["configuration"]["profile"] == optical_settings[1]
    assert opm["configuration"]["acq_config"]["opm_mode"] == "projection"
    assert opm["index_sizes"] == {"t": 1, "p": len(lab_scene.positions), "c": 1}
    position = z * len(lab_scene.roi_x_um) + x
    image = root
    if target == "spheres":
        image = root[root["OME"].ome_metadata().series[position]]
    (record,) = image.attrs["ome_writers"]["frame_metadata"]
    assert record["event_index"] == {"t": 0, "p": position, "c": 0}
    stage = record["event_metadata"]["Stage"]
    assert stage["x_pos"] == 0
    assert stage["y_pos"] == float(lab_scene.roi_x_um[x].round(3))
    assert stage["z_pos"] == -float(lab_scene.roi_z_um[z].round(3))

    expected = capture(
        sum_projection(
            optical_volume, simulation_parameters["microscope"]["angle_deg"]
        ),
        camera_calibration,
        exposure_ms=exposure_ms,
        rng=xp.random.default_rng((round(exposure_ms * 1000), z, x)),
    )
    stored = image["0"].to_tensorstore().read().result()
    assert stored.dtype == xp.uint16
    xp.testing.assert_array_equal(xp.asarray(stored), expected[None, None])


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("exposure_ms", PROJECTION_EXPOSURES_MS, indirect=True)
def test_projected_point_positions(
    saved_acquisitions, cartesian_point_projections, exposure_ms, profile
):
    """Require zero YX displacement between the saved OPM image and Cartesian sum."""
    path = saved_acquisitions(
        "points", (PROJECTION_STEP_UM, profile, 488), exposure_ms, "projection"
    )
    stored = open_group(path)["0"].to_tensorstore()[0, 0].read().result()
    observed = xp.asarray(stored, dtype=xp.float64)
    reference = cartesian_point_projections[exposure_ms]
    correlation = signal.correlate(observed, reference, mode="full", method="fft")
    peak = xp.unravel_index(correlation.argmax(), correlation.shape)
    assert tuple(map(int, peak)) == tuple(size - 1 for size in reference.shape)
