"""Tile selection, registration and blending for the 4 × 2 × 2 sphere mosaic."""

from itertools import combinations, product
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
from opm_processing.imageprocessing.opmtools import deskew_coverage, orthogonal_deskew
from opm_processing.imageprocessing.tilefusion import (
    _select_nearest_registration_pairs,
    _select_registration_pairs,
)
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.camera import capture_scan
from opm_processing.simulation.lab_scene import _sphere_layout
from opm_processing.simulation.optics import render_scan

# Acquisition order advances X, then scan Y, then depth Z.
X_PAIRS = [(i, i + 1) for i in range(16) if i % 4 != 3]
Y_PAIRS = [(i, i + 4) for i in range(16) if i % 8 < 4]
Z_PAIRS = [(i, i + 8) for i in range(8)]


@pytest.mark.unit
def test_sphere_mosaic_overlaps(simulation_parameters):
    """All 72 overlaps span at most one column. Only 28 share faces."""
    pitch = simulation_parameters["microscope"]["pixel_size_um"]
    spacing = (2 * pitch, pitch, pitch)
    shape = (64, *simulation_parameters["camera_shape_yx"])
    z, y, x, _ = _sphere_layout(
        simulation_parameters["lab_scenes"],
        tuple(n * step for n, step in zip(shape, spacing, strict=True)),
        simulation_parameters["specimens"]["sphere"]["features"],
    )
    grid = xp.meshgrid(z, y, x, indexing="ij")
    positions = to_host(xp.stack(grid, axis=-1).reshape(-1, 3))

    overlaps = _select_registration_pairs(positions, shape, spacing)
    nearest = _select_nearest_registration_pairs(positions, shape, spacing, overlaps)

    assert sorted(overlaps) == [
        (i, j) for i, j in combinations(range(16), 2) if abs(i % 4 - j % 4) <= 1
    ]
    assert sorted(nearest) == sorted(X_PAIRS + Y_PAIRS + Z_PAIRS)


@pytest.mark.unit
def test_global_tile_shifts():
    """Recover both placement errors while keeping all 14 correct tiles fixed."""
    errors = xp.zeros((16, 3), dtype=xp.float64)
    errors[1, 2] = 5  # X pixels
    errors[8, 0] = 1  # Z plane
    # The correction of j relative to i cancels their difference in placement error.
    links = [
        {
            "i": i,
            "j": j,
            "t": to_host(errors[i] - errors[j]),
            "w": 1.0,
            "sampling": sampling,
        }
        for pairs, sampling in ((X_PAIRS + Y_PAIRS, (3, 5, 5)), (Z_PAIRS, (1, 5, 5)))
        for i, j in pairs
    ]
    shifts = tilefusion.TileFusion._solve_global(links, n_tiles=16, fixed_indices=[0])

    # Scale float64 roundoff by the link equations, one anchor and largest shift.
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
    for index in (0, 1, 8):
        roi = scene.positions[index]
        planes = render_scan(
            scene,
            simulation_parameters,
            wavelength_nm=488,
            profile="uniform",
            scan_step_um=0.4,
            roi_zyx=roi,
        )
        raw = capture_scan(planes, camera, exposure_ms=10.0, roi_zyx=roi)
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
    [pytest.param(1, (0, 0, 5), id="x"), pytest.param(8, (1, 0, 0), id="z")],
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
    z, y, x = scene.positions[neighbor]
    # Stage Z points opposite image Z. Only the reported neighbor position changes.
    stages = (
        (
            -float(scene.roi_z_um[0]),
            -float(scene.roi_y_um[0]),
            float(scene.roi_x_um[0]),
        ),
        (
            -float(scene.roi_z_um[z]) - error_zyx[0] * spacing[0],
            -float(scene.roi_y_um[y]),
            float(scene.roi_x_um[x]) + error_zyx[2] * spacing[2],
        ),
    )
    overlap = simulation_parameters["lab_scenes"]["overlap_zyx"]
    acquisition = SimpleNamespace(
        mode="mirror",
        is_2d=False,
        stage_positions_zxy=stages,
        stage_axis_flips_xyz=(False, False, False),
        registration_overlap_zyx_um=tuple(
            size * fraction
            for size, fraction in zip(scene.roi_size_zyx_um, overlap, strict=True)
        ),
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


@pytest.mark.unit
@pytest.mark.parametrize(
    "overlap, levels",
    [
        pytest.param("x", (1024, 1024), id="uniform-x"),
        pytest.param("z", (1024, 1024), id="uniform-z"),
        pytest.param("zx", (1024,) * 4, id="uniform-four-way"),
        pytest.param("x", (512, 1024), id="ramp-x"),
        pytest.param("z", (512, 1024), id="ramp-z"),
    ],
)
def test_feather_blending(overlap, levels):
    """Preserve equal brightness and blend unequal levels toward each tile interior."""
    profile = tilefusion.TileFusion._make_1d_profile
    z, y, x = profile(64, 20), profile(588, 600), profile(1900, 400)
    # Pair opposite tile edges along shared axes. Sample the center on other axes.
    z_parts = (z[-13:], z[:13]) if "z" in overlap else (z[32:33],)
    x_parts = (x[-285:], x[:285]) if "x" in overlap else (x[950:951],)
    shape = (1, len(z_parts[0]), 1, len(x_parts[0]))
    present = to_host(xp.ones(1, dtype=bool))
    coverage = to_host(xp.ones(shape[1:3], dtype=xp.float32))
    fused = to_host(xp.zeros(shape, dtype=xp.float32))
    weight = to_host(xp.zeros(shape, dtype=xp.float32))
    for level, (wz, wx) in zip(levels, product(z_parts, x_parts), strict=True):
        source = to_host(xp.full(shape, level, dtype=xp.float32))
        tilefusion._accumulate_tile_block(
            fused, weight, source, present, coverage, wz, y[294:295], wx, 0, 0, 0
        )
    tilefusion._normalize_block(fused, weight, fused)

    result = xp.asarray(fused).ravel()
    if levels[0] == levels[-1]:
        xp.testing.assert_array_equal(result, 1024)
    else:
        assert result[0] < 768 < result[-1]
        assert result[len(result) // 2] == 768


@pytest.mark.integration
@pytest.mark.gpu
def test_equal_content_preserves_feathering(lab_scene_factory):
    """The same meridians at two brightness levels should retain the Z feather weights."""
    from opm_processing.imageprocessing.content_fusion import content_aware_fusion

    sphere = lab_scene_factory("sphere").density
    mid = sphere.shape[0] // 2
    slab = sphere[None, mid - 6 : mid + 7]
    samples = to_host(xp.stack((512 * slab, 1024 * slab)))
    z = tilefusion.TileFusion._make_1d_profile(64, 20)
    profiles = (z[-13:], z[:13])
    ramps = xp.asarray(profiles)[:, None, :, None, None]
    weights = xp.broadcast_to(ramps, samples.shape)
    fused, weight = content_aware_fusion(samples, to_host(weights))

    expected = to_host(xp.zeros_like(slab))
    expected_weight = to_host(xp.zeros_like(slab))
    present = to_host(xp.ones(1, dtype=bool))
    coverage = to_host(xp.ones(slab.shape[1:3], dtype=xp.float32))
    y, x = (to_host(xp.ones(n, dtype=xp.float32)) for n in slab.shape[-2:])
    for source, wz in zip(samples, profiles, strict=True):
        tilefusion._accumulate_tile_block(
            expected, expected_weight, source, present, coverage, wz, y, x, 0, 0, 0
        )
    xp.testing.assert_array_equal(xp.asarray(weight), xp.asarray(expected_weight))
    xp.testing.assert_array_equal(xp.asarray(fused), xp.asarray(expected))


@pytest.fixture(scope="module")
def tile_coverage(simulation_parameters):
    """Return ZY coverage for the 0.4 µm sphere scan with paired Z planes."""
    microscope = simulation_parameters["microscope"]
    coverage = deskew_coverage(
        (105, *simulation_parameters["camera_shape_yx"]),
        (64, 588),
        microscope["angle_deg"],
        0.4,
        microscope["pixel_size_um"],
        downsample_factor=2,
    )
    return xp.asarray(coverage)


@pytest.mark.unit
def test_normalize_deskew_coverage(tile_coverage):
    """Restore 512 to 1,024 in half-covered bins and leave padding dark."""
    stored = 1024 * tile_coverage[..., None]
    normalized = tilefusion.TileFusion._normalize_coverage(
        to_host(stored), to_host(tile_coverage)
    )
    xp.testing.assert_array_equal(
        xp.asarray(normalized)[..., 0], xp.where(tile_coverage > 0, 1024, 0)
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "levels", [(1024, 1024), (512, 1024)], ids=["equal", "unequal"]
)
def test_depth_overlap_coverage(tile_coverage, levels):
    """Weight partial Z bins once when blending the two registered depth tiles."""
    profile = tilefusion.TileFusion._make_1d_profile
    z, y, x = profile(64, 20), profile(588, 600), profile(1900, 400)
    first, second = tile_coverage[-13:], tile_coverage[:13]
    # Coverage is independent of X, so one central column spans all ZY cases.
    shape = (1, *first.shape, 1)
    fused = to_host(xp.zeros(shape, dtype=xp.float32))
    weight = to_host(xp.zeros(shape, dtype=xp.float32))
    present = to_host(xp.ones(1, dtype=bool))
    for level, coverage, wz in (
        (levels[0], first, z[-13:]),
        (levels[1], second, z[:13]),
    ):
        source = to_host(level * coverage[None, ..., None])
        valid_zy = to_host(coverage)
        tilefusion._accumulate_tile_block(
            fused, weight, source, present, valid_zy, wz, y, x[950:951], 0, 0, 0
        )
    tilefusion._normalize_block(fused, weight, fused)
    result = xp.asarray(fused)[0, :, :, 0]
    if levels[0] == levels[1]:
        supported = (first > 0) | (second > 0)
        xp.testing.assert_array_equal(result, xp.where(supported, 1024, 0))
        return

    # Equal feathering at the midpoint leaves a 1:2 ratio for half vs full coverage.
    mid = len(first) // 2
    for first_fraction, second_fraction, expected in (
        (0.5, 1, (512 + 2 * 1024) / 3),
        (1, 0.5, (2 * 512 + 1024) / 3),
    ):
        rows = (first[mid] == first_fraction) & (second[mid] == second_fraction)
        measured = result[mid, rows]
        assert measured.size
        xp.testing.assert_allclose(measured, expected, rtol=xp.finfo(result.dtype).eps)
