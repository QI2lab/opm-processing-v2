"""Tile selection and registration for the simulated 4 × 4 sphere mosaic."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import tensorstore as ts
from pyfakefs.fake_filesystem_unittest import Patcher

from opm_processing.dataio.position_collection import PositionCollection
from opm_processing.dataio.processing_state import (
    ProcessingState,
    processing_state_path,
)
from opm_processing.imageprocessing import tilefusion
from opm_processing.imageprocessing.camera import camera_correct
from opm_processing.imageprocessing.opmtools import orthogonal_deskew
from opm_processing.imageprocessing.tilefusion import (
    _select_nearest_registration_pairs,
    _select_registration_pairs,
)
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.camera import capture_scan
from opm_processing.simulation.lab_scene import _sphere_layout
from opm_processing.simulation.optics import render_scan

# Acquisition order advances by one along X and by four along Z.
X_PAIRS = [(i, i + 1) for i in range(16) if i % 4 != 3]
Z_PAIRS = [(i, i + 4) for i in range(12)]


@pytest.mark.unit
def test_sphere_mosaic_overlaps(simulation_parameters):
    """All 42 overlaps include both diagonals at each junction. Only 24 share faces."""
    pitch = simulation_parameters["microscope"]["pixel_size_um"]
    spacing = (2 * pitch, pitch, pitch)
    shape = (64, 588, 1900)  # Deskewed ZYX at the 0.4 µm scan step.
    z, x, _ = _sphere_layout(
        simulation_parameters["lab_scenes"],
        (shape[0] * spacing[0], shape[2] * spacing[2]),
        simulation_parameters["specimens"]["sphere"]["features"]["diameter_um"],
    )
    grid = xp.meshgrid(z, xp.zeros(1), x, indexing="ij")
    positions = to_host(xp.stack(grid, axis=-1).reshape(-1, 3))

    overlaps = _select_registration_pairs(positions, shape, spacing)
    nearest = _select_nearest_registration_pairs(positions, shape, spacing, overlaps)

    diagonals = []
    for i in (0, 1, 2, 4, 5, 6, 8, 9, 10):  # Upper left of each 2 × 2 block.
        diagonals.extend(((i, i + 5), (i + 1, i + 4)))

    assert sorted(overlaps) == sorted(X_PAIRS + Z_PAIRS + diagonals)
    assert sorted(nearest) == sorted(X_PAIRS + Z_PAIRS)


@pytest.mark.unit
def test_global_tile_shifts():
    """Recover both placement errors while keeping all 14 correct tiles fixed."""
    errors = xp.zeros((16, 3), dtype=xp.float64)
    errors[1, 2] = 5  # X pixels
    errors[4, 0] = 1  # Z plane
    # The correction of j relative to i cancels their difference in placement error.
    links = [
        {
            "i": i,
            "j": j,
            "t": to_host(errors[i] - errors[j]),
            "w": 1.0,
            "sampling": sampling,
        }
        for pairs, sampling in ((X_PAIRS, (3, 5, 5)), (Z_PAIRS, (1, 5, 5)))
        for i, j in pairs
    ]
    shifts = tilefusion.TileFusion._solve_global(links, n_tiles=16, fixed_indices=[0])

    # Scale float64 roundoff by the 24 link equations, one anchor and largest shift.
    atol = (len(links) + 1) * xp.finfo(xp.float64).eps * float(errors.max())
    xp.testing.assert_allclose(xp.asarray(shifts), -errors, rtol=0, atol=atol)


@pytest.fixture(scope="module")
def deskewed_sphere_tiles(lab_scene_factory, simulation_parameters, camera_calibration):
    """Image tile 0 and its X and Z neighbors into memory-backed TensorStores."""
    scene = lab_scene_factory("spheres")
    camera = camera_calibration
    microscope = simulation_parameters["microscope"]
    angle, pitch = microscope["angle_deg"], microscope["pixel_size_um"]
    context = ts.Context()
    tiles = {}
    for index in (0, 1, 4):
        roi = scene.positions[index]
        planes = render_scan(
            scene,
            simulation_parameters,
            wavelength_nm=488,
            profile="uniform",
            scan_step_um=0.4,
            roi_zx=roi,
        )
        raw = capture_scan(planes, camera, exposure_ms=10.0, roi_zx=roi)
        corrected = camera_correct(
            to_host(raw), camera.offset_adu, camera.electrons_per_adu
        )
        volume = orthogonal_deskew(corrected, angle, 0.4, pitch)
        tiles[index] = ts.open(
            {"driver": "zarr3", "kvstore": {"driver": "memory", "path": f"{index}/"}},
            shape=(1, 1, *volume.shape),
            dtype=ts.float32,
            create=True,
            context=context,
        ).result()
        tiles[index][0, 0].write(volume).result()
    return tiles, raw.shape, context


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize(
    "neighbor, error_zyx",
    [pytest.param(1, (0, 0, 5), id="x"), pytest.param(4, (1, 0, 0), id="z")],
)
def test_sphere_pair_registration(
    deskewed_sphere_tiles, lab_scene_factory, simulation_parameters, neighbor, error_zyx
):
    """Recover a known placement error from independently acquired overlapping tiles."""
    tiles, raw_shape, context = deskewed_sphere_tiles
    scene = lab_scene_factory("spheres")
    microscope = simulation_parameters["microscope"]
    pitch = microscope["pixel_size_um"]
    spacing = (2 * pitch, pitch, pitch)
    z, x = scene.positions[neighbor]
    # Stage Z points opposite image Z. Only the reported neighbor position changes.
    stages = (
        (-float(scene.roi_z_um[0]), 0.0, float(scene.roi_x_um[0])),
        (
            -float(scene.roi_z_um[z]) - error_zyx[0] * spacing[0],
            0.0,
            float(scene.roi_x_um[x]) + error_zyx[2] * spacing[2],
        ),
    )
    depth, width = scene.roi_size_zx_um
    overlap_z, overlap_x = simulation_parameters["lab_scenes"]["overlap_zx"]
    acquisition = SimpleNamespace(
        mode="mirror",
        is_2d=False,
        stage_positions_zxy=stages,
        stage_axis_flips_xyz=(False, False, False),
        registration_overlap_zyx_um=(depth * overlap_z, None, width * overlap_x),
        index_sizes=dict(zip("zyx", raw_shape, strict=True)),
        pixel_size_um=pitch,
        angle_deg=microscope["angle_deg"],
        scan_axis_step_um=0.4,
        excess_scan_positions=0,
        excess_scan_start_positions=0,
        excess_scan_end_positions=0,
    )
    # Mock only the disk inputs. Reopening a memory store requires its original context.
    with Patcher(), pytest.MonkeyPatch.context() as patch:
        path = Path("spheres_deskewed.ome.zarr").resolve()
        collection = PositionCollection(
            path,
            (tiles[0], tiles[neighbor]),
            {},
            voxel_size_um=spacing,
            stage_positions_zxy=stages,
            spatial_origins_zyx_um=((0.0, 0.0, 0.0),) * 2,
        )
        state = ProcessingState.create(
            processing_state_path(path.parent, "spheres"),
            path.parent / "spheres.ome.zarr",
        )
        state.initialize_run(path, configuration={}, overwrite=True)
        for index in range(2):
            state.complete_tile(path, 0, index)
        patch.setattr(tilefusion, "open_position_collection", lambda _: collection)
        patch.setattr(tilefusion, "inspect_acquisition", lambda _: acquisition)
        patch.setattr(ts, "Context", lambda _: context)
        fusion = tilefusion.TileFusion(path)

    fusion.refine_tile_positions_with_cross_correlation()
    assert (0, 1) in fusion.pairwise_metrics
    dz, dy, dx, score = fusion.pairwise_metrics[0, 1]
    assert (dz, dy, dx) == tuple(-v for v in error_zyx)
    assert score >= fusion.threshold
