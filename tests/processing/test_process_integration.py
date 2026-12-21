"""Compare processed OME-Zarr scans to a fixed Cartesian light-sheet image."""

from functools import cache
from shutil import copytree
from typing import get_args

import pytest
from tests.fixtures.optics import SCAN_STEPS_UM

from opm_processing.dataio.acquisition import acquisition_stem
from opm_processing.dataio.deconvolution import (
    psf_parameters_from_metadata,
    read_noise_from_metadata,
)
from opm_processing.dataio.position_collection import (
    open_position_collection,
    update_group_attributes,
)
from opm_processing.dataio.processing_state import (
    ProcessingState,
    processing_state_path,
)
from opm_processing.imageprocessing.camera import camera_correct
from opm_processing.imageprocessing.opmpsf import (
    camera_grid_center,
    centered_sensor_axes,
    create_psf_silicone_100x,
    get_skewed_coords,
    integrate_camera_pixels,
)
from opm_processing.imageprocessing.opmtools import deskew_coverage
from opm_processing.process import load_acquisition_metadata, process
from opm_processing.simulation.backend import signal, to_host, xp
from opm_processing.simulation.camera import ScanMode, capture_scan
from opm_processing.simulation.metrics import cartesian_point_peaks
from opm_processing.simulation.optics import cartesian_scan

pytestmark = pytest.mark.integration
WAVELENGTH_NM = 488
EXPOSURE_MS = 10.0


@pytest.fixture(scope="package")
def processing_scan(
    target, saved_acquisitions, simulation_parameters, tmp_path_factory
):
    """Set the simulated specimen index on private copies of the shared scans."""
    directory = tmp_path_factory.mktemp("processing")
    ns = dict(simulation_parameters["microscope"]["psf_parameters"])["ns"]

    @cache
    def acquire(step, mode):
        source = saved_acquisitions(
            target, (step, "uniform", WAVELENGTH_NM), EXPOSURE_MS, mode
        )
        path = copytree(source, directory / source.name)
        parameters = psf_parameters_from_metadata(load_acquisition_metadata(path))
        parameters["lens"]["ns"] = ns
        update_group_attributes(
            path, {"opm_processing": {"deconvolution": {"psf_parameters": parameters}}}
        )
        return path

    return acquire


@pytest.fixture(scope="package")
def cartesian_camera(
    target,
    processing_scan,
    lab_scene_factory,
    camera_calibration,
    simulation_parameters,
):
    """Digitize once per target at the physical bin centers of the 0.4 µm scan."""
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
    planes = cartesian_scan(
        lab_scene_factory(target),
        simulation_parameters,
        wavelength_nm=WAVELENGTH_NM,
        z_um=xp.arange(pitch / 2, 2 * cz, 2 * pitch) - cz,
        center_y_um=center_y,
    )
    raw = capture_scan(
        tuple(planes), camera_calibration, exposure_ms=EXPOSURE_MS, seed=1
    )
    corrected = camera_correct(
        to_host(raw),
        camera_calibration.offset_adu,
        camera_calibration.electrons_per_adu,
    )
    return acquisition, center_y, corrected


def cartesian_psf(acquisition):
    """Integrate the 488 nm production field on the Cartesian ZYX grid."""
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
    # Field dimensions from generate_skewed_psf at 488 nm and 0.4 µm.
    field = create_psf_silicone_100x(
        dxy,
        dz,
        485,
        292,
        WAVELENGTH_NM / 1000,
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
def cartesian_reference(cartesian_camera, deconvolve):
    """Share the same reference across scan steps and acquisition modes."""
    acquisition, center_y, image = cartesian_camera
    if deconvolve:
        from opm_processing.imageprocessing.rlgc import rlgc

        image = rlgc(
            image,
            cartesian_psf(acquisition),
            read_noise=read_noise_from_metadata(acquisition),
        )
    return center_y, xp.asarray(image)


@pytest.mark.parametrize("mode", get_args(ScanMode))
@pytest.mark.parametrize(
    "deconvolve, step",
    [pytest.param(False, 0.4, id="deskew-0.4")]
    + [
        pytest.param(True, step, marks=pytest.mark.gpu, id=f"rlgc-{step}")
        for step in SCAN_STEPS_UM
    ],
    scope="module",
)
@pytest.mark.parametrize("target", ["points", "sphere"], scope="package")
def test_process(
    target,
    deconvolve,
    mode,
    step,
    processing_scan,
    cartesian_reference,
    lab_scene_factory,
    simulation_parameters,
    tmp_path,
    request,
):
    """Check each point's location or measure sphere agreement without alignment."""
    raw = processing_scan(step, mode)
    process(raw, output=tmp_path, deconvolve=deconvolve)

    stem = acquisition_stem(raw)
    kind = "decon_deskewed" if deconvolve else "deskewed"
    path = tmp_path / f"{stem}_{kind}.ome.zarr"
    state = ProcessingState.read(processing_state_path(tmp_path, stem))
    assert state.completed_tiles(path) == {(0, 0)}
    output = open_position_collection(path)
    assert output.voxel_size_um == (0.23, 0.115, 0.115)
    (volume,) = output.arrays
    assert volume.dtype.numpy_dtype == xp.uint16

    acquisition = load_acquisition_metadata(raw)
    assert acquisition.mode == mode
    assert acquisition.scan_axis_step_um == step
    # Refined scans retain the acquired endpoints. Use the actual grid for coverage.
    reconstruction = state.run(path).get("reconstruction", {})
    shape = tuple(reconstruction.get("shape_syx", acquisition.shape[-3:]))
    spacing = reconstruction.get("scan_axis_step_um", step)
    assert spacing == pytest.approx(0.4 if deconvolve else step)
    pitch, angle = acquisition.pixel_size_um, acquisition.angle_deg
    cz, cy, cx = camera_grid_center(shape, pitch, spacing, angle)
    center_y, reference = cartesian_reference
    _, height, width = reference.shape
    y0 = round((cy + center_y) / pitch - (height - 1) / 2)
    recorded = volume[0, 0, :, y0 : y0 + height, :width].read().result()
    observed = xp.asarray(recorded, dtype=xp.float32)
    assert observed.shape == reference.shape
    coverage = deskew_coverage(
        shape,
        reference.shape,
        angle,
        spacing,
        pitch,
        downsample_factor=2,
        origin_zy=(0, y0),
    )
    covered = xp.asarray(coverage, dtype=bool)
    if target == "points":
        centers = lab_scene_factory(target).centers_xyz_um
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
        return

    pearson = xp.corrcoef(observed[covered].ravel(), reference[covered].ravel())
    observed[~covered] = 0
    correlation = signal.correlate(
        observed, xp.where(covered[..., None], reference, 0), mode="full", method="fft"
    )
    peak = xp.unravel_index(correlation.argmax(), correlation.shape)
    lag = tuple(int(i) - (n - 1) for i, n in zip(peak, reference.shape, strict=True))
    request.node.user_properties.extend(
        [("pearson", float(pearson[0, 1])), ("lag_zyx", lag)]
    )
