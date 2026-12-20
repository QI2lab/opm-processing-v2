"""Geometry and fluorescence of the Cartesian specimens before imaging."""

import pytest

from opm_processing.simulation.backend import ndimage, xp
from opm_processing.simulation.lab_scene import siemens_star

pytestmark = pytest.mark.unit


def _density_at(scene, x, y, z):
    """Read the voxel nearest a physical XYZ landmark in micrometers."""
    zz, yy, xx = scene.axes_zyx_um
    return scene.density[
        xp.argmin(abs(zz - z)), xp.argmin(abs(yy - y)), xp.argmin(abs(xx - x))
    ]


def test_distributed_points_preserve_positions_and_mass(
    simulation_parameters, lab_scene_factory
):
    """Each off-grid emitter has the prescribed centroid and unit integral."""
    scene = lab_scene_factory("points")
    spacing = simulation_parameters["microscope"]["fine_spacing_um"]
    for axis in scene.axes_zyx_um:
        xp.testing.assert_allclose(xp.diff(axis), 0.05)
    z, y, x = scene.axes_zyx_um
    k, j, i = xp.nonzero(scene.density)
    xyz = xp.column_stack((x[i], y[j], z[k]))
    mass = scene.density[k, j, i].astype(float) * spacing**3
    # The stored voxel weights have float32 precision.
    eps = xp.finfo(scene.density.dtype).eps
    centers = scene.centers_xyz_um
    assert len(centers) == simulation_parameters["lab_scenes"]["point_count"]
    xp.testing.assert_allclose(mass.sum(), len(centers), rtol=eps)
    for center in centers:
        nearby = xp.all(xp.abs(xyz - center) < spacing, axis=1)
        xp.testing.assert_allclose(mass[nearby].sum(), 1, rtol=eps)
        centroid = xp.average(xyz[nearby], axis=0, weights=mass[nearby])
        xp.testing.assert_allclose(centroid, center, atol=spacing * eps, rtol=0)


def test_meridian_sphere(lab_scene_factory):
    """Check the hollow center, poles, twelve meridians and 1 µm tube diameter."""
    scene = lab_scene_factory("sphere")
    xp.testing.assert_array_equal(scene.centers_xyz_um, [[0, 0, 0]])
    equator = scene.density[xp.argmin(abs(scene.axes_zyx_um[0]))]
    assert ndimage.label(equator)[1] == 12
    assert _density_at(scene, 0, 0, 0) == 0
    assert _density_at(scene, 0, 0, -5) == 1
    assert _density_at(scene, 0, 0, 5) == 1
    assert _density_at(scene, 5, 0, 0) == 1
    assert _density_at(scene, 5.4, 0, 0) == 1
    assert _density_at(scene, 5.6, 0, 0) == 0
    assert _density_at(scene, 4.4, 0, 0) == 0
    assert _density_at(scene, 5, 0.4, 0) == 1
    assert _density_at(scene, 5, 0.6, 0) == 0
    gap = xp.pi / 12
    assert _density_at(scene, 5 * xp.cos(gap), 5 * xp.sin(gap), 0) == 0


def test_spheres_cover_rois_and_overlaps(lab_scene_factory):
    """Check physical spheres in all ROI interiors, shared strips and intersections."""
    scene = lab_scene_factory("spheres")
    depth, width = scene.roi_size_zx_um
    assert (depth, width) == pytest.approx((14.72, 218.5))
    assert (len(scene.roi_z_um), len(scene.roi_x_um)) == (4, 4)
    xp.testing.assert_allclose(xp.diff(scene.roi_x_um), width * 0.85)
    xp.testing.assert_allclose(xp.diff(scene.roi_z_um), depth * 0.80)
    centers = scene.centers_xyz_um
    assert len(centers) == 16 + 24 + 9
    i, j = xp.triu_indices(len(centers), k=1)
    assert xp.linalg.norm(centers[i] - centers[j], axis=1).min() > 11
    for x, y, z in centers:
        assert _density_at(scene, x + 5, y, z) == 1

    # Sorted ROI edges alternate between exclusive and shared regions.
    z, x = scene.roi_z_um, scene.roi_x_um
    z_edges = xp.sort(xp.r_[z - depth / 2, z + depth / 2])
    x_edges = xp.sort(xp.r_[x - width / 2, x + width / 2])
    counts, _, _ = xp.histogram2d(centers[:, 2], centers[:, 0], (z_edges, x_edges))
    xp.testing.assert_array_equal(counts, 1)

    # An interior sphere must fit in full, including the 0.5 µm tube radius.
    for cz in z:
        for cx in x:
            fits_z = abs(centers[:, 2] - cz) + 5.5 <= depth / 2
            fits_x = abs(centers[:, 0] - cx) + 5.5 <= width / 2
            assert xp.any(fits_z & fits_x)


def test_siemens_target_matches_matlab_angular_pattern(
    simulation_parameters, lab_scene_factory
):
    """Check the half-bright core, angular extrema and finite sheet thickness."""
    scene = lab_scene_factory("siemens-star")
    assert _density_at(scene, 0, 0, 0).item() == pytest.approx(0.5, abs=2e-7)
    assert _density_at(scene, 4, 0, 0).item() == pytest.approx(1, abs=2e-7)
    z = scene.axes_zyx_um[0]
    occupied = scene.density.any(axis=(1, 2))
    xp.testing.assert_array_equal(z[occupied], xp.arange(-3, 4) * 0.05)
    assert _density_at(scene, 4, 0, 0.20).item() == pytest.approx(0, abs=2e-7)

    # The exact angular minimum and midpoint fall between Cartesian voxels.
    features = simulation_parameters["specimens"]["siemens-star"]["features"]
    for phase, expected in ((xp.pi / 100, 0), (xp.pi / 200, 0.5)):
        axes = tuple(
            xp.asarray(v).reshape(1) for v in (0, 4 * xp.sin(phase), 4 * xp.cos(phase))
        )
        assert siemens_star(axes, **features).item() == pytest.approx(
            expected, abs=2e-7
        )


def test_line_pairs(simulation_parameters, lab_scene_factory):
    """Resolve the prescribed pair spacings and integrated line lengths."""
    scene = lab_scene_factory("line-pairs")
    features = simulation_parameters["specimens"]["line-pairs"]["features"]
    z, y, x = scene.axes_zyx_um
    profile = scene.density.sum(axis=(0, 1), dtype=float)
    occupied = x[profile > 0]
    pairs = scene.centers_xyz_um[:, 0].reshape(-1, 2)
    xp.testing.assert_allclose(
        pairs[:, 1] - pairs[:, 0],
        [0.15, 0.23, 0.35, 0.53, 0.8, 1.2],
        rtol=0,
        atol=2e-15,
    )
    xp.testing.assert_allclose(pairs[1:, 0] - pairs[:-1, 1], 1.8, atol=2e-15)
    for center in pairs.ravel():
        assert xp.min(abs(occupied - center)) <= 0.05 / 2
    voxel_volume = xp.prod(xp.stack([axis[1] - axis[0] for axis in (z, y, x)]))
    boundaries = (pairs[:-1, 1] + pairs[1:, 0]) / 2
    masses = xp.stack(
        [
            part.sum() * voxel_volume
            for part in xp.split(profile, xp.searchsorted(x, boundaries).tolist())
        ]
    )
    xp.testing.assert_allclose(masses, 2 * features["length_um"], rtol=1e-6)
    xp.testing.assert_allclose(
        profile.sum() * voxel_volume,
        pairs.size * features["length_um"],
        rtol=xp.finfo(scene.density.dtype).eps,
    )
