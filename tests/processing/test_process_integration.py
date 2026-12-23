"""Compare processed OME-Zarr scans to a fixed Cartesian light-sheet image."""

from dataclasses import replace
from functools import cache
from itertools import product, repeat
from shutil import copytree
from typing import get_args

import pytest
from tests.fixtures.optics import (
    CHANNELS_NM,
    EXPOSURES_MS,
    GEOMETRIES,
    PROFILES,
    PROJECTION_EXPOSURES_MS,
    SCAN_STEPS_UM,
)
from useq import MDAEvent

from opm_processing.dataio.acquisition import acquisition_stem
from opm_processing.dataio.deconvolution import (
    load_deconvolution_psfs,
    psf_parameters_from_metadata,
    read_noise_from_metadata,
)
from opm_processing.dataio.ngff import round_spatial_values
from opm_processing.dataio.position_collection import (
    open_image_array,
    open_position_collection,
    update_group_attributes,
)
from opm_processing.dataio.processing_state import (
    ProcessingState,
    processing_state_path,
)
from opm_processing.fuse import register_and_fuse
from opm_processing.imageprocessing.camera import camera_correct, illumination_correct
from opm_processing.imageprocessing.opmpsf import (
    camera_grid_center,
    centered_sensor_axes,
    create_psf_silicone_100x,
    get_skewed_coords,
    integrate_camera_pixels,
)
from opm_processing.imageprocessing.opmtools import deskew_coverage
from opm_processing.process import (
    flatfield_shape,
    load_acquisition_metadata,
    process,
    write_flatfield,
)
from opm_processing.simulation.backend import signal, to_host, xp
from opm_processing.simulation.camera import (
    AcquisitionMode,
    ScanMode,
    capture_scan,
    digitize,
)
from opm_processing.simulation.metrics import (
    cartesian_point_peaks,
    line_pair_dips,
    siemens_star_dips,
)
from opm_processing.simulation.optics import cartesian_scan, illumination_profile
from opm_processing.simulation.saving import save_acquisition

pytestmark = pytest.mark.integration

# First crossing on the saved 93-circle star, indexed from zero at the lowest
# frequency. Mirror and stage share the same limits for each scan step (µm).
STAR_FIRST_CROSSING = {
    (488, 0.5, "uniform"): {0.4: 66, 0.8: 66, 1.2: 63},
    (488, 0.5, "edge-taper"): {0.4: 66, 0.8: 72, 1.2: 63},
    (488, 0.5, "edge-taper-dip"): {0.4: 67, 0.8: 77, 1.2: 66},
    (488, 10.0, "uniform"): {0.4: 76, 0.8: 79, 1.2: 77},
    (488, 10.0, "edge-taper"): {0.4: 78, 0.8: 77, 1.2: 77},
    (488, 10.0, "edge-taper-dip"): {0.4: 78, 0.8: 77, 1.2: 78},
    (637, 0.5, "uniform"): {0.4: 62, 0.8: 57, 1.2: 60},
    (637, 0.5, "edge-taper"): {0.4: 62, 0.8: 60, 1.2: 61},
    (637, 0.5, "edge-taper-dip"): {0.4: 63, 0.8: 54, 1.2: 52},
    (637, 10.0, "uniform"): {0.4: 69, 0.8: 69, 1.2: 71},
    (637, 10.0, "edge-taper"): {0.4: 69, 0.8: 70, 1.2: 71},
    (637, 10.0, "edge-taper-dip"): {0.4: 70, 0.8: 71, 1.2: 71},
}

# First crossing on the same circles for the 0.4 µm optical sum projections.
PROJECTION_STAR_FIRST_CROSSING = {
    (488, 0.5, "uniform"): 50,
    (488, 0.5, "edge-taper"): 50,
    (488, 0.5, "edge-taper-dip"): 58,
    (637, 0.5, "uniform"): 43,
    (637, 0.5, "edge-taper"): 43,
    (637, 0.5, "edge-taper-dip"): 50,
}


def acquisition_settings(exposures_ms, targets=GEOMETRIES):
    """Parameterize each scene, profile and wavelength at the selected exposures."""
    return pytest.mark.parametrize(
        "target, profile, wavelength_nm, exposure_ms",
        list(product(targets, PROFILES, CHANNELS_NM, exposures_ms)),
        scope="package",
    )


@pytest.fixture(scope="package")
def illumination(profile, camera_calibration, simulation_parameters):
    """Sample the known X profile at the camera pixel centers for both paths."""
    width = camera_calibration.shape_yx[1]
    pitch = simulation_parameters["microscope"]["pixel_size_um"]
    x = (xp.arange(width) - (width - 1) / 2) * pitch
    field = illumination_profile(x, width * pitch, profile, simulation_parameters)
    return to_host(xp.broadcast_to(field, camera_calibration.shape_yx))


@pytest.fixture
def gain_acquisition(
    tmp_path,
    mode,
    illumination,
    camera_calibration,
    camera_gain_profile,
    simulation_parameters,
):
    """Write two independent calibration series at the same brightness settings."""
    camera = replace(camera_calibration, detector_gain_x=camera_gain_profile)
    microscope = simulation_parameters["microscope"]
    step = microscope["scan_step_um"]
    # Repeat exposures at the same detector position. Only time zero supplies the fit.
    sizes = {"t": 2, "p": 200 if mode == "projection" else 20}
    exposure_ms = PROJECTION_EXPOSURES_MS[0] if mode == "projection" else 10.0
    daq = {"mode": mode, "current_channel": "488nm"}
    if mode != "projection":
        sizes["z"] = 10
        daq["scan_axis_step_um" if mode == "stage" else "image_mirror_step_um"] = step
    sizes["c"] = 1
    events = []
    for indices in product(*map(range, sizes.values())):
        index = dict(zip(sizes, indices, strict=True))
        x = -index["z"] * step if mode == "stage" else 0
        events.append(
            MDAEvent(
                index=index,
                exposure=exposure_ms,
                metadata={
                    "DAQ": daq,
                    "Stage": {"x_pos": x, "y_pos": 0, "z_pos": 0},
                    "Camera": {
                        "offset": camera.offset_adu,
                        "e_to_ADU": camera.electrons_per_adu,
                        "read_noise_e": camera.read_noise_e,
                    },
                    "OPM": {"angle_deg": microscope["angle_deg"]},
                },
            )
        )
    levels = xp.linspace(24, 240, sizes["p"])
    field = xp.asarray(illumination)
    rng = xp.random.default_rng(0)
    frames = (
        to_host(digitize(levels[event.index["p"]] * field, camera, seed=rng))
        for event in events
    )
    path = save_acquisition(
        tmp_path / "calibration.ome.zarr",
        frames,
        events=events,
        index_sizes=sizes,
        acquisition_order=tuple(sizes),
        pixel_size_um=microscope["pixel_size_um"],
        acquisition_metadata={"acq_config": {"opm_mode": mode}},
    )
    acquisition = load_acquisition_metadata(path)
    shape = flatfield_shape(acquisition)
    write_flatfield(
        tmp_path / "calibration_flatfield.ome.tif",
        repeat(illumination, shape[0]),
        acquisition.pixel_size_um,
        shape=shape,
    )
    return acquisition, levels.mean()


@pytest.mark.parametrize("profile", PROFILES, scope="package")
@pytest.mark.parametrize("mode", get_args(AcquisitionMode))
def test_process_residual_gain(gain_acquisition, mode, tmp_path):
    """Recover uniform fluorescence in every column on the held-out timepoint."""
    acquisition, expected = gain_acquisition
    process(
        acquisition.path,
        estimate_detector_gain=True,
        time_range=(1, 2),
        max_projection=False,
        save_float32=True,
    )
    kind = "projection" if mode == "projection" else "deskewed"
    output = open_position_collection(tmp_path / f"calibration_{kind}.ome.zarr")
    assert len(output.arrays) == acquisition.tile_count
    if mode != "projection":
        pitch, step = acquisition.pixel_size_um, acquisition.scan_axis_step_um
        coverage = deskew_coverage(
            acquisition.shape[-3:],
            output.shape[-3:],
            acquisition.angle_deg,
            step,
            pitch,
            downsample_factor=2,
        )
        # Fully sampled voxels have the 30 degree photon-volume scale.
        expected *= 2 * pitch / step
        covered = xp.asarray(coverage) == 1
    columns = []
    for array in output.arrays:
        image = xp.asarray(array[1, 0].read().result())
        samples = image[0] if mode == "projection" else image[covered]
        columns.append(samples.mean(axis=0, dtype=xp.float64))
    xp.testing.assert_allclose(xp.stack(columns).mean(axis=0), expected, rtol=0.01)


@pytest.fixture(scope="package")
def processing_scan(
    target,
    profile,
    wavelength_nm,
    exposure_ms,
    illumination,
    saved_acquisitions,
    simulation_parameters,
    tmp_path_factory,
):
    """Give process private scans with the known specimen index and flatfield."""
    directory = tmp_path_factory.mktemp("processing")
    ns = dict(simulation_parameters["microscope"]["psf_parameters"])["ns"]

    @cache
    def acquire(step, mode):
        source = saved_acquisitions(
            target, (step, profile, wavelength_nm), exposure_ms, mode
        )
        path = copytree(source, directory / source.name)
        acquisition = load_acquisition_metadata(path)
        parameters = psf_parameters_from_metadata(acquisition)
        parameters["lens"]["ns"] = ns
        update_group_attributes(
            path, {"opm_processing": {"deconvolution": {"psf_parameters": parameters}}}
        )
        shape = flatfield_shape(acquisition)
        write_flatfield(
            directory / f"{acquisition_stem(path)}_flatfield.ome.tif",
            repeat(illumination, shape[0] * shape[1]),
            acquisition.pixel_size_um,
            shape=shape,
        )
        return path

    return acquire


@pytest.fixture(scope="package")
def processed_scan(processing_scan, tmp_path_factory):
    """Run each setting once and share its baseline for the resolution checks."""

    @cache
    def run(step, mode, deconvolve):
        raw = processing_scan(step, mode)
        directory = tmp_path_factory.mktemp("processed")
        process(raw, output=directory, deconvolve=deconvolve, flatfield_correction=True)
        stem = acquisition_stem(raw)
        kind = "projection" if mode == "projection" else "deskewed"
        if deconvolve:
            kind = f"decon_{kind}"
        image = directory / f"{stem}_{kind}.ome.zarr"
        projection = (
            image
            if mode == "projection"
            else directory / f"{stem}_max_z_{kind}.ome.zarr"
        )
        return load_acquisition_metadata(raw), image, projection

    return run


@pytest.fixture(scope="package")
def cartesian_camera(
    target,
    profile,
    wavelength_nm,
    exposure_ms,
    illumination,
    processing_scan,
    lab_scene_factory,
    camera_calibration,
    simulation_parameters,
):
    """Digitize every position once at the physical bin centers of the 0.4 µm scan."""
    acquisition = load_acquisition_metadata(processing_scan(0.4, "mirror"))
    pitch = acquisition.pixel_size_um
    cz, cy, _ = camera_grid_center(
        acquisition.shape[-3:],
        pitch,
        acquisition.scan_axis_step_um,
        acquisition.angle_deg,
    )
    half_rows = (camera_calibration.shape_yx[0] - 1) / 2
    center_y = (round(cy / pitch - half_rows) + half_rows) * pitch - cy
    z_um = xp.arange(pitch / 2, 2 * cz, 2 * pitch) - cz
    scene = lab_scene_factory(target)
    camera = camera_calibration

    def capture_position(roi):
        planes = cartesian_scan(
            scene,
            simulation_parameters,
            wavelength_nm=wavelength_nm,
            z_um=z_um,
            center_y_um=center_y,
            profile=profile,
            roi_zx=roi,
        )
        raw = capture_scan(
            tuple(planes), camera, exposure_ms=exposure_ms, roi_zx=roi, seed=1
        )
        calibrated = camera_correct(
            to_host(raw), camera.offset_adu, camera.electrons_per_adu
        )
        return illumination_correct(calibrated, illumination)

    return acquisition, center_y, tuple(map(capture_position, scene.positions))


def cartesian_psf(acquisition, wavelength_nm):
    """Integrate the production field on the Cartesian ZYX grid."""
    parameters = psf_parameters_from_metadata(acquisition)
    parameters["lens"] = dict(parameters["lens"], sf=1, mode=1)
    samples = parameters["grid_oversampling"]
    pitch = acquisition.pixel_size_um
    _, y, z = get_skewed_coords(
        acquisition.shape[-3:],
        pitch,
        acquisition.scan_axis_step_um,
        float(xp.deg2rad(acquisition.angle_deg)),
    )
    # One detector row sets the projected spacing before optical oversampling.
    dxy, dz = y[0, 1, 0] / samples, z[0, 1, 0] / samples
    # Cartesian field dimensions used by generate_skewed_psf at 0.4 µm.
    nxy, nz = {488: (485, 292), 637: (621, 380)}[wavelength_nm]
    field = create_psf_silicone_100x(
        dxy,
        dz,
        nxy,
        nz,
        wavelength_nm / 1000,
        parameters["skewed_depth_um"],
        parameters=parameters,
    )
    axes = centered_sensor_axes(field.shape, (dz, dxy, dxy))
    spacing = (2 * pitch, pitch, pitch)
    shape = tuple(2 * int(a[-1] / d) + 1 for a, d in zip(axes, spacing, strict=True))
    return integrate_camera_pixels(
        field,
        axes,
        centered_sensor_axes(shape, spacing),
        pixel_size_um=pitch,
        theta_deg=0,
        samples=samples,
        geometry="cartesian",
    )


@pytest.fixture(scope="module")
def cartesian_reference(cartesian_camera, wavelength_nm, deconvolve):
    """Share the same reference across scan steps and acquisition modes."""
    acquisition, center_y, images = cartesian_camera
    if deconvolve:
        from opm_processing.imageprocessing.rlgc import rlgc

        psf = cartesian_psf(acquisition, wavelength_nm)
        noise = read_noise_from_metadata(acquisition)
        images = tuple(rlgc(image, psf, read_noise=noise) for image in images)
    return center_y, images


def reconstruction_settings(*, gpu_deskew=False):
    """Use native deskew at 0.4 µm and GPU reconstruction at every scan step."""
    marks = pytest.mark.gpu if gpu_deskew else ()
    return pytest.mark.parametrize(
        "deconvolve, step",
        [pytest.param(False, 0.4, marks=marks, id="deskew-0.4")]
        + [
            pytest.param(True, step, marks=pytest.mark.gpu, id=f"rlgc-{step}")
            for step in SCAN_STEPS_UM
        ],
        scope="module",
    )


def reconstruction_grid(acquisition, state, path):
    """Use the recorded grid for coverage since refined scans retain the endpoints."""
    reconstruction = state.run(path).get("reconstruction", {})
    shape = tuple(reconstruction.get("shape_syx", acquisition.shape[-3:]))
    spacing = reconstruction.get("scan_axis_step_um", acquisition.scan_axis_step_um)
    return shape, spacing


@pytest.mark.parametrize("mode", get_args(ScanMode))
@reconstruction_settings()
@acquisition_settings(EXPOSURES_MS)
def test_process(
    target,
    profile,
    wavelength_nm,
    exposure_ms,
    deconvolve,
    mode,
    step,
    processed_scan,
    cartesian_reference,
    lab_scene_factory,
    simulation_parameters,
):
    """Check processed volumes and their target-specific measurements."""
    acquisition, path, projection = processed_scan(step, mode, deconvolve)
    state = ProcessingState.read(
        processing_state_path(path.parent, acquisition_stem(acquisition.path))
    )
    scene = lab_scene_factory(target)
    positions = len(scene.positions)
    assert state.completed_tiles(path) == {(0, p) for p in range(positions)}
    output = open_position_collection(path)
    pixel = simulation_parameters["microscope"]["pixel_size_um"]
    assert output.voxel_size_um == (2 * pixel, pixel, pixel)

    assert acquisition.mode == mode
    assert acquisition.scan_axis_step_um == step
    center_y, references = cartesian_reference
    assert acquisition.tile_count == len(output.arrays) == len(references) == positions
    shape, spacing = reconstruction_grid(acquisition, state, path)
    assert spacing == pytest.approx(0.4 if deconvolve else step)
    pitch, angle = acquisition.pixel_size_um, acquisition.angle_deg
    cz, cy, cx = camera_grid_center(shape, pitch, spacing, angle)
    _, height, width = references[0].shape
    y0 = round((cy + center_y) / pitch - (height - 1) / 2)
    if target in ("points", "sphere", "spheres"):
        coverage = deskew_coverage(
            shape,
            references[0].shape,
            angle,
            spacing,
            pitch,
            downsample_factor=2,
            origin_zy=(0, y0),
        )
        covered = xp.asarray(coverage, dtype=bool)
    for position, (volume, image) in enumerate(
        zip(output.arrays, references, strict=True)
    ):
        assert volume.dtype.numpy_dtype == xp.uint16
        recorded = volume[0, 0, :, y0 : y0 + height, :width].read().result()
        assert recorded.shape == image.shape
        if target == "siemens-star" and not deconvolve:
            # The RLGC cases measure this projection as their baseline.
            continue
        if target in ("siemens-star", "line-pairs"):
            features = simulation_parameters["specimens"][target]["features"]
            metrics = resolution_curve(projection, scene, acquisition, features)
            baseline = None
            if deconvolve:
                source, _, standard = processed_scan(0.4, mode, False)
                baseline = resolution_curve(standard, scene, source, features)
            if target == "line-pairs":
                assert_line_pair_dips(metrics, baseline, wavelength_nm, exposure_ms)
            else:
                key = wavelength_nm, exposure_ms, profile
                assert_star_dips(metrics, baseline, STAR_FIRST_CROSSING[key][step])
            continue

        observed = xp.asarray(recorded, dtype=xp.float32)
        reference = xp.asarray(image)
        if target in ("sphere", "spheres"):
            assert_sphere_agreement(observed, reference, covered, position, exposure_ms)
            continue

        centers = scene.centers_xyz_um
        extent = simulation_parameters["microscope"]["psf_half_extent_zyx_um"]
        peaks = []
        for image, first_y in (
            (observed, y0 * pitch - cy),
            (reference, center_y - (height - 1) * pitch / 2),
        ):
            indices = cartesian_point_peaks(
                xp.where(covered[..., None], image, 0),
                centers,
                (pitch / 2 - cz, first_y, -cx),
                output.voxel_size_um,
                extent,
            )
            assert len(xp.unique(indices, axis=0)) == len(centers)
            peaks.append(indices)
        xp.testing.assert_allclose(peaks[0], peaks[1], rtol=0, atol=1)


@pytest.mark.parametrize("mode", get_args(ScanMode))
@reconstruction_settings(gpu_deskew=True)
@acquisition_settings(EXPOSURES_MS, targets=("spheres",))
def test_fuse_spheres(
    processed_scan,
    cartesian_reference,
    lab_scene_factory,
    target,
    exposure_ms,
    deconvolve,
    mode,
    step,
):
    """Compare the saved mosaic at all 16 physical positions and verify its Z maximum."""
    acquisition, path, _ = processed_scan(step, mode, deconvolve)
    register_and_fuse(path, normalize_depth_intensity=False)

    stem = acquisition_stem(acquisition.path)
    fused = open_image_array(path.parent / f"{stem}_fused.ome.zarr")
    projection = open_image_array(path.parent / f"{stem}_max_z_fused.ome.zarr")
    volume = xp.asarray(fused[0, 0].read().result())
    xp.testing.assert_array_equal(
        xp.asarray(projection[0, 0, 0].read().result()), volume.max(axis=0)
    )

    center_y, references = cartesian_reference
    pitch, angle = acquisition.pixel_size_um, acquisition.angle_deg
    state = ProcessingState.read(processing_state_path(path.parent, stem))
    shape, spacing = reconstruction_grid(acquisition, state, path)
    _, cy, _ = camera_grid_center(shape, pitch, spacing, angle)
    depth, height, width = references[0].shape
    y0 = round((cy + center_y) / pitch - (height - 1) / 2)
    coverage = deskew_coverage(
        shape,
        references[0].shape,
        angle,
        spacing,
        pitch,
        downsample_factor=2,
        origin_zy=(0, y0),
    )
    covered = xp.asarray(coverage, dtype=bool)

    # Locate each tile from the simulated stage grid, independent of registration.
    scene = lab_scene_factory(target)
    assert len(scene.positions) == len(references) == acquisition.tile_count == 16
    for position, (z, x) in enumerate(scene.positions):
        z0 = round(float(scene.roi_z_um[z] - scene.roi_z_um[0]) / (2 * pitch))
        x0 = round(float(scene.roi_x_um[x] - scene.roi_x_um[0]) / pitch)
        region = volume[z0 : z0 + depth, y0 : y0 + height, x0 : x0 + width]
        assert_sphere_agreement(
            region.astype(xp.float32),
            xp.asarray(references[position]),
            covered,
            position,
            exposure_ms,
        )


@pytest.mark.parametrize(
    "deconvolve",
    [
        pytest.param(False, id="corrected"),
        pytest.param(True, marks=pytest.mark.gpu, id="rlgc"),
    ],
)
@acquisition_settings(PROJECTION_EXPOSURES_MS)
def test_process_projection(
    target,
    profile,
    wavelength_nm,
    exposure_ms,
    deconvolve,
    processed_scan,
    lab_scene_factory,
    simulation_parameters,
    camera_calibration,
    cartesian_projections,
    illumination,
):
    """Check the saved planar output of process() at every simulated position."""
    acquisition, path, _ = processed_scan(0.4, "projection", deconvolve)
    state = ProcessingState.read(
        processing_state_path(path.parent, acquisition_stem(acquisition.path))
    )
    scene = lab_scene_factory(target)
    positions = scene.positions
    assert acquisition.is_2d and acquisition.mode == "projection"
    assert state.completed_tiles(path) == {(0, p) for p in range(len(positions))}
    output = open_position_collection(path)
    camera = camera_calibration
    assert output.shape == (1, len(positions), 1, 1, *camera.shape_yx)
    pixel = simulation_parameters["microscope"]["pixel_size_um"]
    assert output.voxel_size_um == (1.0, pixel, pixel)
    assert output.channel_names == acquisition.channel_names
    assert output.stage_positions_zxy == tuple(
        round_spatial_values(p) for p in acquisition.stage_positions_zxy
    )
    assert all(image.dtype.numpy_dtype == xp.uint16 for image in output.arrays)

    if target == "siemens-star" and not deconvolve:
        # The RLGC case measures this image as its baseline.
        return
    if target in ("line-pairs", "siemens-star"):
        features = simulation_parameters["specimens"][target]["features"]
        measured = resolution_curve(path, scene, acquisition, features)
        baseline = None
        if deconvolve:
            _, standard, _ = processed_scan(0.4, "projection", False)
            baseline = resolution_curve(standard, scene, acquisition, features)
        if target == "line-pairs":
            assert_line_pair_dips(measured, baseline, wavelength_nm, exposure_ms)
        else:
            key = wavelength_nm, exposure_ms, profile
            assert_star_dips(measured, baseline, PROJECTION_STAR_FIRST_CROSSING[key])
        return

    if deconvolve:
        from opm_processing.imageprocessing.rlgc import rlgc

        (psf,), _ = load_deconvolution_psfs(acquisition, projection=True)
        noise = read_noise_from_metadata(acquisition)
    for position, (image, roi) in enumerate(zip(output.arrays, positions, strict=True)):
        raw = cartesian_projections(target, profile, wavelength_nm, roi)[exposure_ms]
        calibrated = camera_correct(
            to_host(raw), camera.offset_adu, camera.electrons_per_adu
        )
        reference = illumination_correct(calibrated, illumination)
        if deconvolve:
            reference = rlgc(reference, psf, read_noise=noise)
        reference = xp.asarray(reference)
        observed = xp.asarray(image[0, 0, 0].read().result(), dtype=xp.float32)
        if target == "points":
            r = xp.round(xp.corrcoef(observed.ravel(), reference.ravel())[0, 1], 2)
            assert r > 0.80, f"Position {position}: {r}"
        assert_zero_displacement(observed, reference, position)


def resolution_curve(path, scene, acquisition, features):
    """Read a saved projection at the target's physical center."""
    pitch = acquisition.pixel_size_um
    if acquisition.is_2d:
        center_yx_px = tuple((size - 1) / 2 for size in acquisition.shape[-2:])
    else:
        _, cy, cx = camera_grid_center(
            acquisition.shape[-3:],
            pitch,
            acquisition.scan_axis_step_um,
            acquisition.angle_deg,
        )
        center_yx_px = (cy / pitch, cx / pitch)
    (volume,) = open_position_collection(path).arrays
    image = xp.asarray(volume[0, 0, 0].read().result())
    if scene.kind == "siemens-star":
        frequency, _, dips = siemens_star_dips(image, center_yx_px, pitch, features)
        return {
            "frequency_lp_per_um": frequency.tolist(),
            "dip": dips.tolist(),
        }
    dips = line_pair_dips(
        image, center_yx_px, pitch, scene.centers_xyz_um[:, 0], features["length_um"]
    )
    return {"spacing_um": features["gaps_um"], "dip": dips}


def assert_star_dips(measured, baseline, stop):
    """Compare this run's two dips at every frequency before the first saved crossing."""
    for i in range(stop):
        frequency = measured["frequency_lp_per_um"][i]
        dip = measured["dip"][i]
        standard = baseline["dip"][i]
        assert dip > standard, (
            f"{frequency:.4f} lp/µm: RLGC dip {dip}, baseline dip {standard}"
        )


def assert_line_pair_dips(measured, baseline, wavelength_nm, exposure_ms):
    """Require a positive dip and deeper RLGC dips at each resolved baseline spacing."""
    required = (
        0.23
        if baseline is not None and wavelength_nm == 488 and exposure_ms == 10
        else 0.35
    )
    dip = measured["dip"][measured["spacing_um"].index(required)]
    assert dip is not None and dip > 0, f"No dip at {required} µm"
    if baseline is not None:
        for spacing, dip, standard in zip(
            measured["spacing_um"], measured["dip"], baseline["dip"], strict=True
        ):
            if standard is not None:
                assert dip is not None and dip > standard, (
                    f"{spacing} µm pair: RLGC dip {dip}, baseline dip {standard}"
                )


def assert_sphere_agreement(observed, reference, covered, position, exposure_ms):
    """Require zero lag at both exposures and two-decimal Pearson r >= 0.80 at 10 ms."""
    if exposure_ms == 10.0:
        pearson = xp.corrcoef(observed[covered].ravel(), reference[covered].ravel())
        assert xp.round(pearson[0, 1], 2) >= 0.80, f"Position {position}"

    observed[~covered] = 0
    assert_zero_displacement(
        observed, xp.where(covered[..., None], reference, 0), position
    )


def assert_zero_displacement(observed, reference, position):
    """Require the full-image correlation peak at zero lag on every axis."""
    correlation = signal.correlate(observed, reference, mode="full", method="fft")
    peak = xp.unravel_index(correlation.argmax(), correlation.shape)
    assert tuple(map(int, peak)) == tuple(n - 1 for n in reference.shape), (
        f"Position {position}"
    )
