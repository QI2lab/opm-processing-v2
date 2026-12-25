"""Integrate the fine optical field, calibrated camera and opm-v2 writer."""

from dataclasses import replace
from itertools import product, tee
from typing import get_args

import pytest
from tests.fixtures.optics import (
    CHANNELS_NM,
    EXPOSURES_MS,
    GEOMETRIES,
    PARAMETERS,
    PROFILES,
    PROJECTION_EXPOSURES_MS,
    SCAN_STEPS_UM,
    check_simulation_metadata,
    input_cases,
    position_image,
    scan_input,
    scan_modes,
)
from yaozarrs import open_group

from opm_processing.simulation import (
    acquisition_stream,
    optics,
    projection_step_um,
    simulate_acquisitions,
)
from opm_processing.simulation.backend import signal, to_host, xp
from opm_processing.simulation.camera import (
    ScanMode,
    bin_sensor_pixels,
    capture,
    capture_scan,
)
from opm_processing.simulation.saving import camera_events, save_acquisition
from opm_processing.simulation.scan import scan_axes

pytestmark = pytest.mark.integration

projection_exposures = pytest.mark.parametrize(
    "exposure_ms", input_cases(ms=PROJECTION_EXPOSURES_MS), indirect=True
)


def _check_sensor_sampling(optical_volume, camera_calibration):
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


def _check_capture_order_and_seed(
    optical_volume, camera_volume, camera_calibration, roi, exposure_ms
):
    """Reproduce each seeded frame in optical plane order."""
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


def _check_layout(root, scene, config, mode):
    """Verify the recorded position count and mosaic overlaps once per store."""
    opm = root.attrs["opm_v2"]
    assert opm["index_sizes"]["p"] == len(scene.positions)
    if mode == "projection":
        assert opm["index_sizes"] == {"t": 1, "p": len(scene.positions), "c": 1}
    elif len(scene.positions) > 1:
        depth, scan, lateral = config["lab_scenes"]["overlap_zyx"]
        overlaps = opm["configuration"]["acq_config"]["Positions"]
        assert overlaps["z_axis_overlap"] == depth
        assert overlaps["scan_axis_overlap"] == scan
        assert overlaps["tile_axis_overlap"] == lateral
        if mode == "stage":
            assert overlaps["scan_axis_overlap_um"] == scene.roi_size_zyx_um[1] * scan


def _check_frames(image, scene, position, settings, output, scans):
    """Check every frame against its physical stage coordinates and acquisition order."""
    step, _, nm = settings
    mode, ms = output
    z, y, x = scene.positions[position]
    records = image.attrs["ome_writers"]["frame_metadata"]
    if mode == "projection":
        scans = [0.0]
    else:
        metadata = image.ome_metadata()
        assert metadata.omero.channels[0].label == f"{nm}nm"
        assert metadata.multiscales[0].datasets[0].scale_transform.scale[2] == step
    scan_center = float(scene.roi_y_um[y])
    y_pos = float(scene.roi_x_um[x].round(3))
    z_pos = -float(scene.roi_z_um[z].round(3))
    for i, (scan, record) in enumerate(zip(scans, records, strict=True)):
        index = {"t": 0, "p": position, "c": 0}
        if mode != "projection":
            index["z"] = i
            assert record["exposure_time"] == ms / 1000
        assert record["event_index"] == index
        stage = record["event_metadata"]["Stage"]
        if mode == "projection":
            assert stage["x_pos"] == -float(scene.roi_y_um[y].round(3))
        else:
            assert stage["x_pos"] == round(
                -scan_center - (scan if mode == "stage" else 0), 3
            )
        assert stage["y_pos"] == y_pos
        assert stage["z_pos"] == z_pos
        assert stage["laboratory_scan_um"]["z"] == -z_pos


def _check_images(image, mode, frames, scans, sensor_shape):
    """Compare every recorded camera code at this position."""
    stored = image["0"].to_tensorstore().read().result()
    assert stored.dtype == xp.uint16
    if mode == "projection":
        expected = frames[None]
    else:
        assert stored.shape == (1, 1, len(scans), *sensor_shape)
        expected = frames[None, None]
    xp.testing.assert_array_equal(xp.asarray(stored), expected)


@pytest.fixture
def acquisition_camera(
    gain, simulation_parameters, camera_calibration, camera_gain_profile
):
    """Supply matching simulation settings and an independent camera calibration."""
    if not gain:
        return simulation_parameters, camera_calibration
    microscope = simulation_parameters["microscope"]
    calibration = dict(
        microscope["camera"], detector_gain_x=to_host(camera_gain_profile)
    )
    config = dict(
        simulation_parameters, microscope=dict(microscope, camera=calibration)
    )
    return config, replace(camera_calibration, detector_gain_x=camera_gain_profile)


@pytest.mark.parametrize(
    "target, step, profile, nm, mode, gain",
    [
        *product(
            GEOMETRIES,
            SCAN_STEPS_UM,
            PROFILES,
            CHANNELS_NM,
            get_args(ScanMode),
            (False,),
        ),
        *product(
            GEOMETRIES,
            (projection_step_um(),),
            PROFILES,
            CHANNELS_NM,
            ("projection",),
            (False,),
        ),
        *product(
            ("points",), (0.4,), ("uniform",), CHANNELS_NM, get_args(ScanMode), (True,)
        ),
    ],
)
def test_saved_acquisition(
    target,
    step,
    profile,
    nm,
    mode,
    gain,
    lab_scene_factory,
    acquisition_camera,
    acquisition_paths,
    monkeypatch,
):
    """Compare one mode's saved frames to an independent in-memory camera capture."""
    settings = step, profile, nm
    scene = lab_scene_factory(target)
    config, camera = acquisition_camera
    stream = acquisition_stream(target, mode, nm, profile, step)
    exposures = PROJECTION_EXPOSURES_MS if mode == "projection" else EXPOSURES_MS
    paths, missing = acquisition_paths(target, settings, mode, exposures, gain=gain)
    expected = {}

    def capture_reference(roi, scan):
        """Check one optical field and keep only its camera frames on the host."""
        planes = tuple(scan)
        _check_sensor_sampling(planes, camera)
        scans = xp.asarray([plane.scan_um for plane in planes]).round(3).tolist()
        if mode == "projection":
            planes = (optics.sum_projection(planes, config["microscope"]["angle_deg"]),)
        for ms in exposures:
            frames = capture_scan(
                planes, camera, exposure_ms=ms, roi_zyx=roi, stream=stream
            )
            _check_capture_order_and_seed(planes, frames, camera, roi, ms)
            expected[roi, ms] = scans, to_host(frames)

    render = optics.render_acquisition

    def observe_render(*args, **kwargs):
        """Forward the actual optical planes to the writer and the camera check."""
        for roi, scan in render(*args, **kwargs):
            writer, reference = tee(scan)
            yield roi, writer
            capture_reference(roi, reference)

    if missing:
        monkeypatch.setattr(optics, "render_acquisition", observe_render)
        simulate_acquisitions(
            missing,
            scene,
            config,
            mode=mode,
            wavelength_nm=nm,
            profile=profile,
            scan_step_um=step,
        )
    else:
        grid = scan_axes(scene, config, step)
        for roi, scan in render(scene, config, grid, wavelength_nm=nm, profile=profile):
            capture_reference(roi, scan)

    for ms, path in paths.items():
        root = open_group(path)
        check_simulation_metadata(root, target, settings, ms, mode, config)
        _check_layout(root, scene, config, mode)
        for position, roi in enumerate(scene.positions):
            scans, frames = expected.pop((roi, ms))
            image = position_image(root, position)
            _check_frames(image, scene, position, settings, (mode, ms), scans)
            _check_images(image, mode, xp.asarray(frames), scans, camera.shape_yx)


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


point_projection = pytest.mark.simulation_input(
    plan=scan_input,
    mode="projection",
    target="points",
    step=projection_step_um(),
    nm=488,
)


@pytest.fixture
def projected_points(saved_acquisitions, exposure_ms, profile):
    """Read the stored 488 nm point projection for the requested lateral profile."""
    path = saved_acquisitions(
        "points", (projection_step_um(), profile, 488), exposure_ms, "projection"
    )
    stored = open_group(path)["0"].to_tensorstore()[0, 0].read().result()
    return xp.asarray(stored, dtype=xp.float64)


@point_projection
@pytest.mark.parametrize("profile", input_cases(profile=("uniform",)))
@projection_exposures
def test_projection_correlation(
    projected_points, cartesian_point_projections, exposure_ms
):
    """Compare the full camera image to the independent Cartesian Z sum."""
    reference = cartesian_point_projections[exposure_ms]
    pearson = xp.corrcoef(projected_points.ravel(), reference.ravel())
    assert xp.round(pearson[0, 1], 2) >= 0.80


@point_projection
@pytest.mark.parametrize("profile", input_cases(profile=PROFILES))
@projection_exposures
def test_projected_point_positions(
    projected_points, cartesian_point_projections, exposure_ms
):
    """Require zero YX displacement between the saved OPM image and Cartesian sum."""
    reference = cartesian_point_projections[exposure_ms]
    correlation = signal.correlate(
        projected_points, reference, mode="full", method="fft"
    )
    peak = xp.unravel_index(correlation.argmax(), correlation.shape)
    assert tuple(map(int, peak)) == tuple(size - 1 for size in reference.shape)
