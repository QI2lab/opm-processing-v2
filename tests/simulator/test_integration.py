"""Integrate the fine optical field, calibrated camera and opm-v2 writer."""

from dataclasses import replace
from itertools import product

import pytest
from tests.fixtures.optics import (
    CHANNELS_NM,
    EXPOSURES_MS,
    PARAMETERS,
    PROFILES,
    PROJECTION_EXPOSURES_MS,
    input_cases,
    optical_case,
    point_roi,
    position_image,
    projection_settings,
    scan_input,
    scan_modes,
)
from yaozarrs import open_group

from opm_processing.simulation import optics, projection_step_um
from opm_processing.simulation.backend import signal, to_host, xp
from opm_processing.simulation.camera import (
    bin_sensor_pixels,
    capture,
    capture_scan,
)
from opm_processing.simulation.optics import render_scan, sum_projection
from opm_processing.simulation.saving import camera_events, save_acquisition

pytestmark = pytest.mark.integration

projection_exposures = pytest.mark.parametrize(
    "exposure_ms", input_cases(ms=PROJECTION_EXPOSURES_MS), indirect=True
)


def test_sensor_sampling(optical_volume, camera_calibration):
    """Conserve photon rate on every plane, including fractional sensor bins."""
    center = len(optical_volume) // 2
    for index, plane in enumerate(optical_volume):
        fine = plane.photons_per_ms
        sensor = bin_sensor_pixels(fine, camera_calibration)
        xp.testing.assert_allclose(sensor.sum(), fine.sum(dtype=xp.float64), rtol=1e-8)
        if index == center:
            center_sensor = sensor

    # Splitting each constant-rate cell into two half-height cells preserves it.
    split = xp.repeat(optical_volume[center].photons_per_ms, 2, axis=0) / 2
    xp.testing.assert_allclose(
        bin_sensor_pixels(split, camera_calibration), center_sensor, rtol=1e-8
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
        roi_zyx=roi,
        seed=0,
    )
    assert not xp.array_equal(repeat, camera_volume)
    rng = xp.random.default_rng((0, *roi))
    for plane, frame in zip(optical_volume, repeat, strict=True):
        expected = capture(plane, camera_calibration, exposure_ms=exposure_ms, rng=rng)
        xp.testing.assert_array_equal(frame, expected)


@pytest.fixture
def projection_frame(
    optical_volume, simulation_parameters, camera_calibration, exposure_ms, scene_roi
):
    """Expose the sheared optical sum once at the selected ROI."""
    angle = simulation_parameters["microscope"]["angle_deg"]
    summed = sum_projection(optical_volume, angle)
    return capture_scan(
        (summed,), camera_calibration, exposure_ms=exposure_ms, roi_zyx=scene_roi[1]
    )[0]


@pytest.fixture(scope="module")
def camera_references(optical_settings):
    """Share host-side camera frames across modes within one optical setting."""
    return {}


@pytest.fixture
def recorded_scan(
    request,
    monkeypatch,
    saved_acquisitions,
    selected_outputs,
    camera_references,
    scene_roi,
    optical_settings,
    exposure_ms,
    camera_calibration,
    simulation_parameters,
):
    """Pair each store with a separate camera exposure of the same optical input."""
    target, roi = scene_roi
    angle = simulation_parameters["microscope"]["angle_deg"]

    def acquire(mode, *, detector_gain_x=None):
        gain = detector_gain_x is not None
        calibration = replace(camera_calibration, detector_gain_x=detector_gain_x)
        variants = selected_outputs((target, optical_settings, gain), mode, exposure_ms)

        def capture_reference(planes, position):
            """Share one direct exposure between mirror and stage recordings."""
            scans = tuple(p.scan_um for p in planes)
            for kind, ms in variants:
                project = kind == "projection"
                key = target, position, ms, project, gain
                if key in camera_references:
                    continue
                images = (sum_projection(planes, angle),) if project else planes
                frames = capture_scan(
                    images, calibration, exposure_ms=ms, roi_zyx=position
                )
                camera_references[key] = scans, to_host(frames)

        def render(*args, roi_zyx, **kwargs):
            planes = render_scan(*args, roi_zyx=roi_zyx, **kwargs)
            capture_reference(planes, roi_zyx)
            return planes

        with monkeypatch.context() as patch:
            patch.setattr(optics, "render_scan", render)
            path = saved_acquisitions(
                target,
                optical_settings,
                exposure_ms,
                mode,
                detector_gain_x=detector_gain_x,
            )
        key = target, roi, exposure_ms, mode == "projection", gain
        if key not in camera_references:
            # Reused stores require a fresh optical reference for this ROI.
            capture_reference(request.getfixturevalue("optical_volume"), roi)
        scans, expected = camera_references[key]
        return path, scans, xp.asarray(expected)

    return acquire


@point_roi
@pytest.mark.parametrize(
    "optical_settings",
    [
        pytest.param(
            (projection_step_um(), "uniform", 488), id=f"{projection_step_um()}um"
        )
    ],
    indirect=True,
)
@projection_exposures
def test_projection_correlation(
    projection_frame, cartesian_point_projections, exposure_ms
):
    """Compare the full camera image to the independent Cartesian Z sum."""
    reference = cartesian_point_projections[exposure_ms]
    pearson = xp.corrcoef(projection_frame.ravel(), reference.ravel())
    assert xp.round(pearson[0, 1], 2) >= 0.80


@pytest.mark.simulation_input(plan=scan_input)
@scan_modes
def test_saved_acquisition(
    recorded_scan,
    lab_scene,
    scene_roi,
    optical_settings,
    simulation_parameters,
    exposure_ms,
    mode,
):
    """Reopen each ROI and match its recorded planes to the in-memory camera scan."""
    target, (z, y, x) = scene_roi
    step, profile, nm = optical_settings
    path, scans, expected = recorded_scan(mode)
    root = open_group(path)
    opm = root.attrs["opm_v2"]
    config = opm["configuration"]
    assert config["target"] == target
    assert config["profile"] == profile
    assert config["acq_config"]["opm_mode"] == mode

    position = lab_scene.positions.index(scene_roi[1])
    assert len(lab_scene.positions) == opm["index_sizes"]["p"]
    if len(lab_scene.positions) > 1:
        layout = simulation_parameters["lab_scenes"]
        depth, scan_overlap, lateral = layout["overlap_zyx"]
        overlaps = config["acq_config"]["Positions"]
        assert overlaps["z_axis_overlap"] == depth
        assert overlaps["scan_axis_overlap"] == scan_overlap
        if mode == "stage":
            assert (
                overlaps["scan_axis_overlap_um"]
                == lab_scene.roi_size_zyx_um[1] * scan_overlap
            )
        assert overlaps["tile_axis_overlap"] == lateral

    image = position_image(root, position)
    metadata = image.ome_metadata()
    assert metadata.omero.channels[0].label == f"{nm}nm"
    assert metadata.multiscales[0].datasets[0].scale_transform.scale[2] == step
    records = image.attrs["ome_writers"]["frame_metadata"]
    scans = xp.asarray(scans).round(3).tolist()
    scan_center = float(lab_scene.roi_y_um[y])
    y_pos = float(lab_scene.roi_x_um[x].round(3))
    z_pos = -float(lab_scene.roi_z_um[z].round(3))
    for i, (scan, record) in enumerate(zip(scans, records, strict=True)):
        assert record["event_index"] == {"t": 0, "p": position, "z": i, "c": 0}
        assert record["exposure_time"] == exposure_ms / 1000
        stage = record["event_metadata"]["Stage"]
        assert stage["x_pos"] == round(
            -scan_center - (scan if mode == "stage" else 0), 3
        )
        assert stage["y_pos"] == y_pos
        assert stage["z_pos"] == z_pos
        assert stage["laboratory_scan_um"]["z"] == -z_pos

    stored = image["0"].to_tensorstore().read().result()
    sensor_shape = simulation_parameters["camera_shape_yx"]
    assert stored.shape == (1, 1, len(scans), *sensor_shape)
    assert stored.dtype == xp.uint16
    xp.testing.assert_array_equal(xp.asarray(stored[0, 0]), expected)


@pytest.mark.simulation_input(plan=scan_input, gain=True)
@scan_modes
@point_roi
@pytest.mark.parametrize(
    "optical_settings",
    [optical_case(0.4, "uniform", nm, label=f"{nm}nm") for nm in CHANNELS_NM],
    indirect=True,
)
def test_saved_column_gain(
    recorded_scan,
    camera_gain_profile,
    mode,
):
    """Preserve the detector response in every plane of a complete point scan."""
    path, _, expected = recorded_scan(mode, detector_gain_x=camera_gain_profile)
    stored = open_group(path)["0"].to_tensorstore()[0, 0].read().result()
    xp.testing.assert_array_equal(xp.asarray(stored), expected)


def time_series_inputs(mode):
    """Read both channels at each exposure of the point time series."""
    step = PARAMETERS["microscope"]["scan_step_um"]
    for nm, ms in product(CHANNELS_NM, EXPOSURES_MS):
        yield from scan_input("points", step, "uniform", nm, ms, mode)


@pytest.mark.simulation_input(plan=time_series_inputs)
@scan_modes
def test_saved_channel_time_series(
    tmp_path, saved_acquisitions, simulation_parameters, camera_calibration, mode
):
    """Store interleaved channels as TCZYX with a distinct exposure at each time."""
    microscope = simulation_parameters["microscope"]
    step = microscope["scan_step_um"]
    scans = {}
    for (t, ms), (c, nm) in product(enumerate(EXPOSURES_MS), enumerate(CHANNELS_NM)):
        source = saved_acquisitions("points", (step, "uniform", nm), ms, mode)
        image = open_group(source)
        scans[t, c] = image["0"].to_tensorstore()[0, 0].read().result()
        if t == c == 0:
            first = image.attrs["ome_writers"]["frame_metadata"][0]
            stage = first["event_metadata"]["Stage"]

    sizes = {
        "t": len(EXPOSURES_MS),
        "p": 1,
        "z": len(scans[0, 0]),
        "c": len(CHANNELS_NM),
    }
    events = camera_events(
        [(stage["x_pos"], stage["y_pos"], stage["z_pos"])],
        CHANNELS_NM,
        EXPOSURES_MS,
        camera_calibration,
        microscope,
        mode=mode,
        scan_step_um=step,
        planes=sizes["z"],
    )
    frames = (scans[t, c][z] for t, _, z, c in product(*map(range, sizes.values())))
    path = save_acquisition(
        tmp_path / "series.ome.zarr",
        frames,
        events=events,
        index_sizes=sizes,
        acquisition_order=tuple(sizes),
        pixel_size_um=microscope["pixel_size_um"],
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
        assert event.exposure == EXPOSURES_MS[event.index["t"]]


@pytest.mark.simulation_input(plan=scan_input, mode="projection")
@projection_settings
@projection_exposures
def test_saved_projection(
    recorded_scan,
    lab_scene,
    scene_roi,
    optical_settings,
    exposure_ms,
):
    """Match every stored projection to one exposure of the full optical sum."""
    target, (z, y, x) = scene_roi
    path, _, expected = recorded_scan("projection")
    root = open_group(path)
    opm = root.attrs["opm_v2"]
    assert opm["configuration"]["target"] == target
    assert opm["configuration"]["scan_step_um"] == optical_settings[0]
    assert opm["configuration"]["profile"] == optical_settings[1]
    assert opm["configuration"]["acq_config"]["opm_mode"] == "projection"
    assert opm["index_sizes"] == {"t": 1, "p": len(lab_scene.positions), "c": 1}
    position = lab_scene.positions.index(scene_roi[1])
    image = position_image(root, position)
    (record,) = image.attrs["ome_writers"]["frame_metadata"]
    assert record["event_index"] == {"t": 0, "p": position, "c": 0}
    stage = record["event_metadata"]["Stage"]
    assert stage["x_pos"] == -float(lab_scene.roi_y_um[y].round(3))
    assert stage["y_pos"] == float(lab_scene.roi_x_um[x].round(3))
    assert stage["z_pos"] == -float(lab_scene.roi_z_um[z].round(3))
    assert stage["laboratory_scan_um"]["z"] == float(lab_scene.roi_z_um[z].round(3))

    stored = image["0"].to_tensorstore().read().result()
    assert stored.dtype == xp.uint16
    xp.testing.assert_array_equal(xp.asarray(stored), expected[None])


@pytest.mark.simulation_input(
    plan=scan_input,
    mode="projection",
    target="points",
    step=projection_step_um(),
    nm=488,
)
@pytest.mark.parametrize("profile", input_cases(profile=PROFILES))
@projection_exposures
def test_projected_point_positions(
    saved_acquisitions, cartesian_point_projections, exposure_ms, profile
):
    """Require zero YX displacement between the saved OPM image and Cartesian sum."""
    path = saved_acquisitions(
        "points", (projection_step_um(), profile, 488), exposure_ms, "projection"
    )
    stored = open_group(path)["0"].to_tensorstore()[0, 0].read().result()
    observed = xp.asarray(stored, dtype=xp.float64)
    reference = cartesian_point_projections[exposure_ms]
    correlation = signal.correlate(observed, reference, mode="full", method="fft")
    peak = xp.unravel_index(correlation.argmax(), correlation.shape)
    assert tuple(map(int, peak)) == tuple(size - 1 for size in reference.shape)
