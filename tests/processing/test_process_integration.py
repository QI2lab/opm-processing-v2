"""Check saved OME-Zarr reconstructions against simulated objects and resolution targets."""

from functools import cache
from itertools import repeat
from shutil import copytree

import pytest
from tests.fixtures.optics import (
    CHANNELS_NM,
    EXPOSURES_MS,
    GEOMETRIES,
    PROFILES,
    PROJECTION_EXPOSURES_MS,
    SCAN_STEPS_UM,
    input_cases,
    scan_input,
    scan_modes,
)

from opm_processing.dataio.acquisition import acquisition_stem
from opm_processing.dataio.deconvolution import read_noise_from_metadata
from opm_processing.dataio.ngff import round_spatial_values
from opm_processing.dataio.position_collection import (
    open_image_array,
    open_position_collection,
)
from opm_processing.dataio.processing_state import (
    ProcessingState,
    processing_state_path,
)
from opm_processing.fuse import register_and_fuse
from opm_processing.imageprocessing.camera import camera_correct, illumination_correct
from opm_processing.imageprocessing.opmpsf import prepare_rlgc_kernel
from opm_processing.imageprocessing.opmtools import deskew_coverage
from opm_processing.process import (
    flatfield_shape,
    load_acquisition_metadata,
    process,
    write_flatfield,
)
from opm_processing.simulation.backend import signal, to_host, xp
from opm_processing.simulation.metrics import (
    cartesian_point_peaks,
    line_pair_dips,
    siemens_star_dips,
)
from opm_processing.simulation.optics import cartesian_point_response
from opm_processing.simulation.scan import camera_grid_center, cartesian_reference_grid

pytestmark = pytest.mark.integration

# First crossing on the 116 nm grid, indexed from zero at the lowest frequency.
# Each scan step (µm) uses the matching mode's 0.4 µm deskew baseline.
STAR_FIRST_CROSSING = {
    (488, 0.5, "uniform", "mirror"): {0.4: 60, 0.8: 64, 1.2: 55},
    (488, 0.5, "uniform", "stage"): {0.4: 61, 0.8: 61, 1.2: 51},
    (488, 0.5, "edge-taper", "mirror"): {0.4: 61, 0.8: 56, 1.2: 55},
    (488, 0.5, "edge-taper", "stage"): {0.4: 62, 0.8: 62, 1.2: 54},
    (488, 0.5, "edge-taper-dip", "mirror"): {0.4: 64, 0.8: 57, 1.2: 55},
    (488, 0.5, "edge-taper-dip", "stage"): {0.4: 62, 0.8: 54, 1.2: 52},
    (488, 10.0, "uniform", "mirror"): {0.4: 74, 0.8: 76, 1.2: 71},
    (488, 10.0, "uniform", "stage"): {0.4: 74, 0.8: 74, 1.2: 70},
    (488, 10.0, "edge-taper", "mirror"): {0.4: 72, 0.8: 76, 1.2: 69},
    (488, 10.0, "edge-taper", "stage"): {0.4: 73, 0.8: 74, 1.2: 71},
    (488, 10.0, "edge-taper-dip", "mirror"): {0.4: 71, 0.8: 72, 1.2: 71},
    (488, 10.0, "edge-taper-dip", "stage"): {0.4: 74, 0.8: 73, 1.2: 71},
    (637, 0.5, "uniform", "mirror"): {0.4: 53, 0.8: 52, 1.2: 53},
    (637, 0.5, "uniform", "stage"): {0.4: 54, 0.8: 48, 1.2: 49},
    (637, 0.5, "edge-taper", "mirror"): {0.4: 53, 0.8: 49, 1.2: 50},
    (637, 0.5, "edge-taper", "stage"): {0.4: 56, 0.8: 47, 1.2: 49},
    (637, 0.5, "edge-taper-dip", "mirror"): {0.4: 60, 0.8: 56, 1.2: 41},
    (637, 0.5, "edge-taper-dip", "stage"): {0.4: 60, 0.8: 55, 1.2: 46},
    (637, 10.0, "uniform", "mirror"): {0.4: 63, 0.8: 66, 1.2: 61},
    (637, 10.0, "uniform", "stage"): {0.4: 65, 0.8: 64, 1.2: 64},
    (637, 10.0, "edge-taper", "mirror"): {0.4: 62, 0.8: 62, 1.2: 63},
    (637, 10.0, "edge-taper", "stage"): {0.4: 66, 0.8: 63, 1.2: 63},
    (637, 10.0, "edge-taper-dip", "mirror"): {0.4: 63, 0.8: 67, 1.2: 63},
    (637, 10.0, "edge-taper-dip", "stage"): {0.4: 66, 0.8: 66, 1.2: 63},
}

# First crossing for the 0.4 µm optical sum projections.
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
        input_cases(target=targets, profile=PROFILES, nm=CHANNELS_NM, ms=exposures_ms),
        scope="package",
    )


@pytest.fixture(scope="package")
def illumination(profile, illumination_fields):
    """Provide the selected simulator field to the host processing API."""
    return to_host(illumination_fields[profile])


@pytest.fixture(scope="package")
def processing_scan(
    target,
    profile,
    wavelength_nm,
    exposure_ms,
    illumination,
    saved_acquisitions,
    tmp_path_factory,
):
    """Give process private scans with the known flatfield."""
    directory = tmp_path_factory.mktemp("processing")

    @cache
    def acquire(step, mode):
        source = saved_acquisitions(
            target, (step, profile, wavelength_nm), exposure_ms, mode
        )
        path = copytree(source, directory / source.name)
        acquisition = load_acquisition_metadata(path)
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
    cartesian_capture,
):
    """Digitize every position once at the physical bin centers of the 0.4 µm scan."""
    acquisition = load_acquisition_metadata(processing_scan(0.4, "mirror"))
    z_um, center_y, _ = cartesian_reference_grid(
        acquisition.shape[-3:],
        acquisition.pixel_size_um,
        acquisition.scan_axis_step_um,
        acquisition.angle_deg,
    )
    scene = lab_scene_factory(target)
    camera = camera_calibration

    def capture_position(roi):
        raw = cartesian_capture(
            scene,
            exposure_ms,
            wavelength_nm=wavelength_nm,
            z_um=z_um,
            center_y_um=center_y,
            profile=profile,
            roi_zyx=roi,
        )
        calibrated = camera_correct(
            to_host(raw), camera.offset_adu, camera.electrons_per_adu
        )
        return illumination_correct(calibrated, illumination)

    return acquisition, center_y, tuple(map(capture_position, scene.positions))


@pytest.fixture(scope="module")
def cartesian_reference(
    cartesian_camera, wavelength_nm, deconvolve, simulation_parameters
):
    """Share the same reference across scan steps and acquisition modes."""
    acquisition, center_y, images = cartesian_camera
    if deconvolve:
        from opm_processing.imageprocessing.rlgc import rlgc

        psf = prepare_rlgc_kernel(
            cartesian_point_response(
                simulation_parameters,
                wavelength_nm,
                z_step_um=2 * acquisition.pixel_size_um,
            )
        )
        noise = read_noise_from_metadata(acquisition)
        images = tuple(rlgc(image, psf, read_noise=noise) for image in images)
    return center_y, images


def reconstruction_inputs(target, step, profile, nm, ms, mode):
    """Use the same-mode baseline for resolution and the mirror grid for Cartesian images."""
    yield from scan_input(target, step, profile, nm, ms, mode)
    baseline = mode if target in ("line-pairs", "siemens-star") else "mirror"
    if (step, mode) != (0.4, baseline):
        yield from scan_input(target, 0.4, profile, nm, ms, baseline)


def reconstruction_settings(*, gpu_deskew=False):
    """Use native deskew at 0.4 µm and GPU reconstruction at every scan step."""
    marks = [pytest.mark.simulation_input(step=0.4)]
    if gpu_deskew:
        marks.append(pytest.mark.gpu)
    cases = [pytest.param(False, 0.4, marks=marks, id="deskew-0.4")]
    for step in SCAN_STEPS_UM:
        marks = [pytest.mark.gpu, pytest.mark.simulation_input(step=step)]
        cases.append(pytest.param(True, step, marks=marks, id=f"rlgc-{step}"))
    return pytest.mark.parametrize("deconvolve, step", cases, scope="module")


def reconstruction_grid(acquisition, state, path):
    """Use the recorded grid for coverage since refined scans retain the endpoints."""
    reconstruction = state.run(path).get("reconstruction", {})
    shape = tuple(reconstruction.get("shape_syx", acquisition.shape[-3:]))
    spacing = reconstruction.get("scan_axis_step_um", acquisition.scan_axis_step_um)
    return shape, spacing


@pytest.fixture
def deskewed_scan(
    processed_scan,
    target,
    step,
    mode,
    deconvolve,
    lab_scene_factory,
    simulation_parameters,
):
    """Reopen the processed scan and verify its completion and physical grid."""
    acquisition, path, projection = processed_scan(step, mode, deconvolve)
    state = ProcessingState.read(
        processing_state_path(path.parent, acquisition_stem(acquisition.path))
    )
    positions = len(lab_scene_factory(target).positions)
    assert state.completed_tiles(path) == {(0, p) for p in range(positions)}
    output = open_position_collection(path)
    pixel = simulation_parameters["microscope"]["pixel_size_um"]
    assert output.voxel_size_um == (2 * pixel, pixel, pixel)

    assert acquisition.mode == mode
    assert acquisition.scan_axis_step_um == step
    assert acquisition.tile_count == len(output.arrays) == positions
    assert all(volume.dtype.numpy_dtype == xp.uint16 for volume in output.arrays)
    shape, spacing = reconstruction_grid(acquisition, state, path)
    assert spacing == pytest.approx(0.4 if deconvolve else step)
    return acquisition, output, projection, shape, spacing


@pytest.mark.simulation_input(plan=reconstruction_inputs)
@scan_modes
@reconstruction_settings()
@acquisition_settings(EXPOSURES_MS, targets=("line-pairs", "siemens-star"))
def test_deconvolution(
    target,
    profile,
    wavelength_nm,
    exposure_ms,
    deconvolve,
    mode,
    step,
    deskewed_scan,
    processed_scan,
    lab_scene_factory,
    simulation_parameters,
):
    """Compare saved maximum-Z dips with the matching 0.4 µm deskew-only image."""
    acquisition, output, projection, shape, spacing = deskewed_scan
    source, _, standard = processed_scan(0.4, mode, False)
    pitch, angle = acquisition.pixel_size_um, acquisition.angle_deg
    z_um, center_y, _ = cartesian_reference_grid(
        source.shape[-3:], pitch, source.scan_axis_step_um, angle
    )
    _, cy, _ = camera_grid_center(shape, pitch, spacing, angle)
    height, width = source.shape[-2:]
    y0 = round((cy + center_y) / pitch - (height - 1) / 2)
    (volume,) = output.arrays
    recorded = volume[0, 0, :, y0 : y0 + height, :width].read().result()
    assert recorded.shape == (len(z_um), height, width)

    scene = lab_scene_factory(target)
    features = simulation_parameters["specimens"][target]["features"]
    measured = resolution_curve(projection, scene, acquisition, features)
    baseline = None
    if deconvolve:
        baseline = resolution_curve(standard, scene, source, features)
    if target == "line-pairs":
        assert_line_pair_dips(measured, baseline)
    elif deconvolve:
        key = wavelength_nm, exposure_ms, profile, mode
        assert_star_dips(measured, baseline, STAR_FIRST_CROSSING[key][step])


@pytest.mark.simulation_input(plan=reconstruction_inputs)
@scan_modes
@reconstruction_settings()
@acquisition_settings(EXPOSURES_MS, targets=("points", "sphere", "spheres"))
def test_process(
    target,
    exposure_ms,
    deskewed_scan,
    cartesian_reference,
    lab_scene_factory,
    simulation_parameters,
):
    """Compare deskewed point and sphere volumes to the Cartesian reference."""
    acquisition, output, _, shape, spacing = deskewed_scan
    scene = lab_scene_factory(target)
    center_y, references = cartesian_reference
    assert len(references) == len(output.arrays)
    pitch, angle = acquisition.pixel_size_um, acquisition.angle_deg
    cz, cy, cx = camera_grid_center(shape, pitch, spacing, angle)
    _, height, width = references[0].shape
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
    for position, (volume, image) in enumerate(
        zip(output.arrays, references, strict=True)
    ):
        recorded = volume[0, 0, :, y0 : y0 + height, :width].read().result()
        assert recorded.shape == image.shape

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


@pytest.mark.simulation_input(plan=reconstruction_inputs)
@scan_modes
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
    for position, (z, y, x) in enumerate(scene.positions):
        z0 = round(float(scene.roi_z_um[z] - scene.roi_z_um[0]) / (2 * pitch))
        y_start = y0 + round(float(scene.roi_y_um[y] - scene.roi_y_um[0]) / pitch)
        x0 = round(float(scene.roi_x_um[x] - scene.roi_x_um[0]) / pitch)
        region = volume[z0 : z0 + depth, y_start : y_start + height, x0 : x0 + width]
        assert_sphere_agreement(
            region.astype(xp.float32),
            xp.asarray(references[position]),
            covered,
            position,
            exposure_ms,
        )


@pytest.mark.simulation_input(plan=scan_input, mode="projection", step=0.4)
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
            assert_line_pair_dips(measured, baseline)
        else:
            key = wavelength_nm, exposure_ms, profile
            assert_star_dips(measured, baseline, PROJECTION_STAR_FIRST_CROSSING[key])
        return

    if deconvolve:
        from opm_processing.imageprocessing.rlgc import rlgc

        psf = prepare_rlgc_kernel(
            cartesian_point_response(
                simulation_parameters,
                wavelength_nm,
                z_step_um=2 * pixel,
                projection=True,
            )
        )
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


def assert_line_pair_dips(measured, baseline):
    """Require a 350 nm dip and deeper RLGC dips at each resolved baseline spacing."""
    dip = measured["dip"][measured["spacing_um"].index(0.35)]
    assert dip is not None and dip > 0, "No dip at 350 nm"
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
