"""Deconvolve unmodified, single-position opm-v2 writer output."""

import importlib
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
from scipy.interpolate import interp1d
from scipy.special import kl_div
from skimage.metrics import normalized_root_mse
from yaozarrs import open_group

from opm_processing.dataio.acquisition import (
    ChannelMetadata,
    inspect_acquisition,
    open_acquisition_datastore,
)
from opm_processing.dataio.position_collection import (
    open_position_collection,
    update_group_attributes,
)
from opm_processing.dataio.processing_state import (
    ProcessingState,
    processing_state_path,
)


@pytest.mark.integration
@pytest.mark.parametrize(
    "planar_camera_acquisition", ["projection", "mirror", "stage"], indirect=True
)
def test_planar_deconvolution_recovers_saved_emitters_in_every_series(
    cupy_gpu,
    planar_camera_acquisition,
    invoke_cli,
):
    """Preserve original planar object, photon and location bounds through real I/O."""
    case = planar_camera_acquisition
    invoke_cli(
        "process",
        case.dataset.path,
        deconvolve=True,
        flatfield_correction=False,
        save_float32=True,
        create_fused_max_projection=False,
        max_projection=False,
    )
    suffix = "projection" if case.mode == "projection" else "2d"
    output = open_position_collection(
        case.dataset.path.parent / f"planar_points_decon_{suffix}.ome.zarr"
    )
    for position, array in enumerate(output.arrays):
        saved = array.read().result()
        for time, channel in np.ndindex(2, 2):
            recovered = saved[time, channel]
            truth = case.truth[time, position, channel]
            observed = case.photons[time, position, channel]
            assert np.mean((recovered - truth) ** 2) < np.mean((observed - truth) ** 2)
            np.testing.assert_allclose(recovered.sum(), observed.sum(), rtol=0.1)
            for row, column in case.points_yx:
                region = recovered[0, row - 2 : row + 3, column - 2 : column + 3]
                assert np.unravel_index(np.argmax(region), region.shape) == (2, 2)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["mirror", "stage"])
@pytest.mark.parametrize("factor", [1, 2, 3], ids=["native", "sparse2", "sparse3"])
def test_saved_objects_preserve_flux_positions_and_all_series(
    cupy_gpu,
    complete_sparse_optical_volume,
    opm_v2_acquisition_factory,
    invoke_cli,
    monkeypatch,
    mode,
    factor,
):
    """Check actual object accuracy before persisting every acquired time/channel."""
    from opm_processing.imageprocessing import rlgc
    from opm_processing.imageprocessing.opmpsf import (
        camera_grid_center,
        get_skewed_coords,
    )
    from tests.simulation.camera import digitize

    case = complete_sparse_optical_volume
    truth, beads, expectation, camera = (
        case.truth,
        case.beads,
        case.expectation,
        case.camera,
    )
    scales = np.asarray(((1.0, 2.0), (0.5, 1.5)))
    raw = np.stack(
        [
            np.stack(
                [
                    digitize(
                        expectation[::factor] * scales[time, channel],
                        camera,
                        seed=637 + 2 * time + channel,
                    )
                    for channel in range(2)
                ]
            )
            for time in range(2)
        ]
    )[:, None]
    assert raw.max() < np.iinfo(np.uint16).max
    if mode == "stage":
        raw = raw[:, :, :, ::-1].copy()
    dataset = opm_v2_acquisition_factory(
        raw,
        name="known_sparse",
        mode=mode,
        channels=(
            ChannelMetadata(0, "561 + 637", None, 10.0, 10.0),
            ChannelMetadata(1, "637", None, 10.0, 10.0),
        ),
        scan_axis_step_um=0.4 * factor,
        camera_offset=camera.offset_adu,
        camera_conversion=camera.electrons_per_adu,
        camera_read_noise_e=camera.read_noise_e,
        stage_positions_zxy=((0.0, 0.0, 0.0),),
    )
    reconstruct = rlgc.rlgc
    accepted = []

    def observe_object(image, psf, *args, **kwargs):
        """Assemble actual finalized cores while executing the original consumer."""
        obj = np.empty_like(truth)
        consume = kwargs["on_reconstructed_chunk"]
        written = 0

        def observe_core(core, start, end):
            nonlocal written
            assert start == written
            obj[start:end] = core
            written = end
            return consume(core, start, end)

        result = reconstruct(
            image, psf, *args, **dict(kwargs, on_reconstructed_chunk=observe_core)
        )
        assert result is None and written == truth.shape[0]
        accepted.append((image.copy(), obj))
        return result

    monkeypatch.setattr(rlgc, "rlgc", observe_object)
    invoke_cli(
        "process",
        dataset.path,
        deconvolve=True,
        save_float32=True,
        max_projection=False,
        create_fused_max_projection=False,
        z_downsample_level=1,
        crop_after_deskew=False,
    )
    assert len(accepted) == scales.size
    output = dataset.path.parent / "known_sparse_decon_deskewed.ome.zarr"
    collection = open_position_collection(output)
    saved = collection.arrays[0]
    assert saved.shape[:2] == scales.shape
    assert collection.voxel_size_um == (0.115, 0.115, 0.115)
    np.testing.assert_array_equal(
        collection.stage_positions_zxy, dataset.metadata.stage_positions_zxy
    )
    coordinates = get_skewed_coords(truth.shape, 0.115, 0.4, np.deg2rad(30))
    coordinates = tuple(value - value.mean() for value in coordinates)
    center_zyx = camera_grid_center(truth.shape, 0.115, 0.4, 30)
    if mode == "stage":
        center_zyx[1] -= (raw.shape[-3] - 1) * dataset.metadata.scan_axis_step_um
    saved_axes = tuple(
        origin + np.arange(size) * spacing
        for origin, size, spacing in zip(
            collection.spatial_origins_zyx_um[0],
            saved.shape[-3:],
            collection.voxel_size_um,
            strict=True,
        )
    )
    saved_coordinates = np.meshgrid(*saved_axes, indexing="ij", sparse=True)
    # Check source flux separately so the uniform background cannot mask a loss.
    source_region = np.ones(truth.shape, bool)
    saved_region = np.ones(saved.shape[-3:], bool)
    for axis, radius in enumerate(case.source_extent_zyx):
        source_region &= np.abs(coordinates[2 - axis]) <= radius
        saved_region &= np.abs(saved_coordinates[axis] - center_zyx[axis]) <= radius
    # A deskewed voxel spans 2 * pixel / step oblique voxels at 30 degrees.
    saved_background = case.background.mean(dtype=np.float64) * 2 * 0.115 / 0.4
    for (time, channel), (measured, obj) in zip(
        np.ndindex(scales.shape), accepted, strict=True
    ):
        expected = truth * scales[time, channel]
        baseline = interp1d(np.arange(measured.shape[0]), measured, axis=0)(
            np.arange(truth.shape[0]) / factor
        )
        actual = saved[time, channel].read().result()
        assert np.isfinite(actual).all() and actual.min() >= 0
        assert normalized_root_mse(expected, obj) < 0.9 * normalized_root_mse(
            expected, baseline
        )
        # Samples are photon counts per voxel, not a fluorescence density.
        np.testing.assert_allclose(obj.sum(), expected.sum(), rtol=0.1)
        np.testing.assert_allclose(actual.sum(), expected.sum(), rtol=0.1)
        scale = scales[time, channel]
        flux = case.source.sum(dtype=np.float64) * scale
        np.testing.assert_allclose(
            (obj[source_region] - scale * case.background[source_region]).sum(),
            flux,
            rtol=0.1,
        )
        np.testing.assert_allclose(
            (actual[saved_region] - scale * saved_background).sum(), flux, rtol=0.1
        )
        for bead in beads:
            region = (
                sum(
                    (value - position) ** 2
                    for value, position in zip(coordinates, bead, strict=True)
                )
                < 0.6**2
            )
            reference = expected * region
            reference_xyz = np.array(
                [np.sum(reference * value) / reference.sum() for value in coordinates]
            )
            target_zyx = reference_xyz[::-1] + center_zyx
            aperture = (
                sum(
                    (value - position) ** 2
                    for value, position in zip(
                        saved_coordinates, target_zyx, strict=True
                    )
                )
                < 0.6**2
            )
            mass = actual * aperture
            assert mass.sum() > 0
            centroid = np.array(
                [np.sum(mass * value) / mass.sum() for value in saved_coordinates]
            )
            assert np.linalg.norm(centroid - target_zyx) < 0.15
    state = ProcessingState.read(
        processing_state_path(dataset.path.parent, "known_sparse")
    )
    assert state.completed_tiles(output) == set(np.ndindex(2, 1))
    assert state.run(output)["reconstruction"] == {
        "shape_syx": list(truth.shape),
        "scan_axis_step_um": 0.4,
    }


@pytest.mark.integration
def test_as_acquired_combined_channel_deconvolution(
    cupy_gpu,
    simulated_camera,
    opm_v2_acquisition_factory,
    invoke_cli,
    monkeypatch,
    production_forward_predictions,
    simulation_parameters,
):
    """Improve true camera likelihood without injecting PSF calibration into raw data."""
    from opm_processing.imageprocessing import rlgc
    from opm_processing.imageprocessing.opmtools import deskew_shape_estimator

    processing = importlib.import_module("opm_processing.process")

    observed = simulated_camera(
        (
            simulation_parameters["whole_scan_planes"],
            *simulation_parameters["camera_shape_yx"],
        ),
        kind="line-pairs",
        step=1.2,
        budget=(3000, 4000),
    )
    microscope = observed.microscope
    dataset = opm_v2_acquisition_factory(
        observed.raw[None, None, None],
        name="as_acquired",
        channels=(ChannelMetadata(0, "561 + 637", None, 10.0, 10.0),),
        scan_axis_step_um=1.2,
        camera_offset=microscope.camera.offset_adu,
        camera_conversion=microscope.camera.electrons_per_adu,
        camera_read_noise_e=microscope.camera.read_noise_e,
        stage_positions_zxy=((0.0, 0.0, 0.0),),
    )
    original_attributes = dict(open_group(dataset.path).attrs)
    original = {
        path.relative_to(dataset.path): sha256(path.read_bytes()).digest()
        for path in dataset.path.rglob("*")
        if path.is_file()
    }
    assert "opm_processing" not in original_attributes
    assert "multiscales" in original_attributes["ome"]
    metadata = inspect_acquisition(dataset.path)
    assert "psf_parameters" not in (metadata.deconvolution or {})
    np.testing.assert_array_equal(
        open_acquisition_datastore(metadata).read().result(), dataset.raw_data
    )
    deskewed = []
    deskew = processing.deskew_channel_writer

    def observe(shape, target, theta, distance, *args, **kwargs):
        """Observe the actual refined grid passed to the production deskewer."""
        assert shape == (
            (observed.raw.shape[0] - 1) * 3 + 1,
            *observed.raw.shape[1:],
        )
        assert distance == pytest.approx(0.4)
        deskewed.append(target.shape)
        return deskew(shape, target, theta, distance, *args, **kwargs)

    monkeypatch.setattr(processing, "deskew_channel_writer", observe)
    invoke_cli(
        "process",
        dataset.path,
        deconvolve=True,
        max_projection=False,
        save_float32=True,
        z_downsample_level=1,
        decon_crop_scan=12,
    )
    assert dict(open_group(dataset.path).attrs) == original_attributes
    (shape,) = deskewed
    measured = production_forward_predictions[-1]
    # Sparse progress is measured against the actual production initializer,
    # with both predictions evaluated on the acquired camera planes.
    assert (
        kl_div(observed.expectation, measured["prediction"]).sum()
        < kl_div(observed.expectation, measured["baseline_prediction"]).sum()
    )
    output = dataset.path.parent / "as_acquired_decon_deskewed.ome.zarr"
    collection = open_position_collection(output)
    saved = collection.arrays[0].read().result()
    expected_shape, *_ = deskew_shape_estimator(
        ((observed.raw.shape[0] - 1) * 3 + 1, *observed.raw.shape[1:]),
        microscope.angle_deg,
        0.4,
        microscope.pixel_size_um,
        crop_after_deskew=False,
        downsample_factor=1,
    )
    assert saved.dtype == np.float32 and saved.shape[-3:] == shape == tuple(
        expected_shape
    )
    assert np.isfinite(saved).all() and np.all(saved >= 0)
    np.testing.assert_allclose(
        collection.voxel_size_um, microscope.pixel_size_um, rtol=0, atol=0.0005
    )
    np.testing.assert_allclose(
        collection.spatial_origins_zyx_um[0], (0, 0, 0), rtol=0, atol=0.0005
    )
    state = ProcessingState.read(
        processing_state_path(dataset.path.parent, "as_acquired")
    )
    settings = state.run(output)["configuration"]["deconvolution"]
    assert settings["solver_revision"] == rlgc.RLGC_SOLVER_REVISION
    assert settings["emission_wavelengths_nm"] == [637.0]
    assert settings["psf_parameters"]["lens"]["NA"] == 1.35
    assert settings["scan_upsample_factor"] == 3
    assert settings["read_noise"] == microscope.camera.read_noise_e
    assert settings["psf_sha256"] is None
    options = {
        "deconvolve": True,
        "max_projection": False,
        "save_float32": True,
        "z_downsample_level": 1,
        "decon_crop_scan": 12,
        "resume": True,
    }
    before = len(production_forward_predictions)
    invoke_cli("process", dataset.path, **options)
    assert len(deskewed) == 1
    assert len(production_forward_predictions) == before
    np.testing.assert_array_equal(collection.arrays[0].read().result(), saved)
    assert {
        path.relative_to(dataset.path): sha256(path.read_bytes()).digest()
        for path in dataset.path.rglob("*")
        if path.is_file()
    } == original
    parameters = deepcopy(settings["psf_parameters"])
    parameters["support_fwhms"] *= 1.2
    update_group_attributes(
        dataset.path,
        {"opm_processing": {"deconvolution": {"psf_parameters": parameters}}},
    )
    with pytest.raises(ValueError, match=r"incompatible|configuration"):
        invoke_cli("process", dataset.path, **options)
    assert len(deskewed) == 1
    assert len(production_forward_predictions) == before
    np.testing.assert_array_equal(collection.arrays[0].read().result(), saved)
