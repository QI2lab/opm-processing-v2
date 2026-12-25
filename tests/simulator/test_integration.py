"""Integrate the fine optical field, calibrated camera and opm-v2 writer."""

from dataclasses import replace
from itertools import chain, product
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
    acquisition_name,
    check_simulation_metadata,
    input_cases,
    position_image,
    scan_input,
    scan_modes,
)
from yaozarrs import open_group

from opm_processing.simulation import (
    acquisition_stream,
    projection_step_um,
)
from opm_processing.simulation.backend import signal, to_host, xp
from opm_processing.simulation.camera import (
    ScanMode,
    bin_sensor_pixels,
    capture_exposures,
    capture_scan,
)
from opm_processing.simulation.optics import render_acquisition, sum_projection
from opm_processing.simulation.saving import (
    camera_events,
    save_acquisition,
    save_simulation,
)
from opm_processing.simulation.scan import scan_axes

pytestmark = pytest.mark.integration

projection_exposures = pytest.mark.parametrize(
    "exposure_ms", input_cases(ms=PROJECTION_EXPOSURES_MS), indirect=True
)


def _check_sensor_sampling(planes, camera):
    """Conserve every plane's photon rate and preserve the central image on subdivision."""
    middle = len(planes) // 2
    for i, plane in enumerate(planes):
        fine = plane.photons_per_ms
        binned = bin_sensor_pixels(fine, camera)
        xp.testing.assert_allclose(binned.sum(), fine.sum(dtype=xp.float64), rtol=1e-8)
        if i == middle:
            split = xp.repeat(fine, 2, axis=0) / 2
            xp.testing.assert_allclose(
                bin_sensor_pixels(split, camera), binned, rtol=1e-8
            )


def _capture_roi(planes, camera, exposures, roi, stream):
    """Check the camera stream against single-exposure scans before saving it."""
    frames = {ms: [] for ms in exposures}
    for ms, frame in capture_exposures(
        planes, camera, exposures, roi_zyx=roi, stream=stream
    ):
        frames[ms].append(frame)

    for ms, sequence in frames.items():
        recorded = xp.stack(sequence)
        assert recorded.shape == (len(planes), *camera.shape_yx)
        repeat = capture_scan(
            planes, camera, exposure_ms=ms, roi_zyx=roi, stream=stream
        )
        xp.testing.assert_array_equal(recorded, repeat)
        changed = capture_scan(planes, camera, exposure_ms=ms, roi_zyx=roi, seed=0)
        assert not xp.array_equal(recorded, changed)
        yield ms, to_host(recorded)


def _check_layout(root, scene, config, mode, scans):
    """Verify the scene, acquisition axes and physical overlap of every mosaic."""
    opm = root.attrs["opm_v2"]
    sizes = {"t": 1, "p": len(scene.positions)}
    if mode != "projection":
        sizes["z"] = len(scans)
    sizes["c"] = 1
    assert opm["index_sizes"] == sizes
    assert opm["acquisition_order"] == list(sizes)
    assert opm["configuration"]["centers_xyz_um"] == scene.centers_xyz_um.tolist()
    if len(scene.positions) > 1:
        depth, scan, lateral = config["lab_scenes"]["overlap_zyx"]
        overlaps = opm["configuration"]["acq_config"]["Positions"]
        assert overlaps["z_axis_overlap"] == depth
        assert overlaps["scan_axis_overlap"] == scan
        assert overlaps["tile_axis_overlap"] == lateral
        if mode == "stage":
            assert overlaps["scan_axis_overlap_um"] == scene.roi_size_zyx_um[1] * scan


def _check_frames(image, scene, position, scans, mode, ms, nm):
    """Match frame order and recorded stage XYZ to the specimen trajectory."""
    z, y, x = scene.positions[position]
    center = float(scene.roi_y_um[y])
    stage_y = round(float(scene.roi_x_um[x]), 3)
    stage_z = round(-float(scene.roi_z_um[z]), 3)
    records = image.attrs["ome_writers"]["frame_metadata"]
    for i, (scan, record) in enumerate(zip(scans, records, strict=True)):
        index = {"t": 0, "p": position, "c": 0}
        if mode != "projection":
            index["z"] = i
        assert record["event_index"] == index
        assert record["exposure_time"] == ms / 1000
        event = record["event_metadata"]
        assert event["DAQ"]["current_channel"] == f"{nm}nm"
        assert event["Camera"]["exposure_ms"] == ms
        stage = event["Stage"]
        stage_x = round(-center - (scan if mode == "stage" else 0), 3)
        assert stage["physical_stage_command_um"] == {
            "x": stage_x,
            "y": stage_y,
            "z": stage_z,
        }
        assert (stage["x_pos"], stage["y_pos"], stage["z_pos"]) == (
            stage_x,
            stage_y,
            stage_z,
        )
        assert stage["laboratory_scan_um"]["z"] == -stage_z


def _check_image(image, frames, mode, step, pixel, nm):
    """Check OME axes and physical spacing, then compare every stored ADC code."""
    metadata = image.ome_metadata()
    assert metadata.omero.channels[0].label == f"{nm}nm"
    multiscale = metadata.multiscales[0]
    if mode == "projection":
        axes, scale = "tcyx", (1, 1, pixel, pixel)
        expected = frames[None]
    else:
        axes, scale = "tczyx", (1, 1, step, pixel, pixel)
        expected = frames[None, None]
    assert tuple(axis.name for axis in multiscale.axes) == tuple(axes)
    assert tuple(multiscale.datasets[0].scale_transform.scale) == scale
    stored = image["0"].to_tensorstore().read().result()
    assert stored.dtype == xp.uint16
    xp.testing.assert_array_equal(xp.asarray(stored), xp.asarray(expected))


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
    tmp_path,
):
    """Render each ROI once and reopen the exact frames sent to the OPM writer."""
    settings = step, profile, nm
    scene = lab_scene_factory(target)
    config, camera = acquisition_camera
    stream = acquisition_stream(target, mode, nm, profile, step)
    exposures = PROJECTION_EXPOSURES_MS if mode == "projection" else EXPOSURES_MS
    grid = scan_axes(scene, config, step)
    rendered = render_acquisition(
        scene, config, grid, wavelength_nm=nm, profile=profile
    )
    volumes = {ms: [] for ms in exposures}
    for expected_roi, (roi, scan) in zip(scene.positions, rendered, strict=True):
        assert roi == expected_roi
        planes = tuple(scan)
        xp.testing.assert_array_equal(
            xp.asarray([plane.scan_um for plane in planes]), grid.s
        )
        _check_sensor_sampling(planes, camera)
        if mode == "projection":
            planes = (sum_projection(planes, config["microscope"]["angle_deg"]),)
            _check_sensor_sampling(planes, camera)
        for ms, frames in _capture_roi(planes, camera, exposures, roi, stream):
            volumes[ms].append(frames)
        del planes

    scans = [0.0] if mode == "projection" else grid.s.tolist()
    for ms, images in volumes.items():
        path = save_simulation(
            tmp_path / acquisition_name(target, settings, ms, mode, gain=gain),
            chain.from_iterable(images),
            scene,
            config,
            wavelength_nm=nm,
            profile=profile,
            scan_step_um=step,
            exposure_ms=ms,
            mode=mode,
            scans=grid.s,
        )
        root = open_group(path)
        check_simulation_metadata(root, target, settings, ms, mode, config)
        _check_layout(root, scene, config, mode, scans)
        for position, frames in enumerate(images):
            image = position_image(root, position)
            _check_frames(image, scene, position, scans, mode, ms, nm)
            _check_image(
                image, frames, mode, step, config["microscope"]["pixel_size_um"], nm
            )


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
    """Preserve the pixels and trajectory of each scan when interleaving channels."""
    microscope = simulation_parameters["microscope"]
    step = microscope["scan_step_um"]
    scans = {}
    source_records = {}
    for (t, ms), (c, nm) in product(enumerate(EXPOSURES_MS), enumerate(CHANNELS_NM)):
        source = saved_acquisitions("points", (step, "uniform", nm), ms, mode)
        image = open_group(source)
        scans[t, c] = image["0"].to_tensorstore()[0, 0].read().result()
        source_records[t, c] = image.attrs["ome_writers"]["frame_metadata"]

    stage = source_records[0, 0][0]["event_metadata"]["Stage"]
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
    indices = list(product(*map(range, sizes.values())))
    path = save_acquisition(
        tmp_path / "series.ome.zarr",
        (scans[t, c][z] for t, _, z, c in indices),
        events=events,
        index_sizes=sizes,
        acquisition_order=tuple(sizes),
        pixel_size_um=microscope["pixel_size_um"],
        acquisition_metadata={"acq_config": {"opm_mode": mode}},
    )

    image = open_group(path)
    metadata = image.ome_metadata()
    assert [axis.name for axis in metadata.multiscales[0].axes] == list("tczyx")
    labels = [channel.label for channel in metadata.omero.channels]
    assert labels == [f"{nm}nm" for nm in CHANNELS_NM]
    stored = image["0"].to_tensorstore()
    assert stored.shape == (sizes["t"], sizes["c"], *scans[0, 0].shape)
    for (t, c), scan in scans.items():
        xp.testing.assert_array_equal(
            xp.asarray(stored[t, c].read().result()), xp.asarray(scan)
        )
    records = image.attrs["ome_writers"]["frame_metadata"]
    for (t, p, z, c), record, event in zip(indices, records, events, strict=True):
        source = source_records[t, c][z]
        original = source["event_metadata"]
        saved = record["event_metadata"]
        assert record["event_index"] == {"t": t, "p": p, "z": z, "c": c}
        assert record["event_index"] == dict(event.index)
        assert record["storage_index"] == [t, c, z]
        assert (
            record["exposure_time"] == source["exposure_time"] == event.exposure / 1000
        )
        assert event.exposure == EXPOSURES_MS[t]
        assert saved["Camera"]["exposure_ms"] == original["Camera"]["exposure_ms"]
        assert saved["DAQ"]["current_channel"] == original["DAQ"]["current_channel"]
        assert (
            saved["Stage"]["physical_stage_command_um"]
            == original["Stage"]["physical_stage_command_um"]
        )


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
