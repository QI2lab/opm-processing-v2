"""Geometry and fluorescence of the Cartesian specimens before imaging."""

import numpy as np
import pytest
from scipy.ndimage import label
from scipy.spatial.distance import pdist

from tests.simulation.lab_scene import make_lab_scene, siemens_star

pytestmark = pytest.mark.unit


def _density_at(scene, x, y, z):
    """Read the voxel nearest a physical XYZ landmark in micrometers."""
    zz, yy, xx = scene.axes_zyx_um
    return scene.density[
        np.argmin(abs(zz - z)), np.argmin(abs(yy - y)), np.argmin(abs(xx - x))
    ]


def test_distributed_points_preserve_positions_and_mass(simulation_parameters):
    """Each off-grid emitter has the prescribed centroid and unit integral."""
    scene = make_lab_scene("points", simulation_parameters)
    spacing = simulation_parameters["microscope"]["fine_spacing_um"]
    for axis in scene.axes_zyx_um:
        np.testing.assert_allclose(np.diff(axis), 0.05)
    z, y, x = scene.axes_zyx_um
    k, j, i = np.nonzero(scene.density)
    xyz = np.column_stack((x[i], y[j], z[k]))
    mass = scene.density[k, j, i].astype(float) * spacing**3
    # The stored voxel weights have float32 precision.
    eps = np.finfo(scene.density.dtype).eps
    centers = scene.centers_xyz_um
    assert len(centers) == simulation_parameters["lab_scenes"]["point_count"]
    np.testing.assert_allclose(mass.sum(), len(centers), rtol=eps)
    for center in centers:
        nearby = np.all(np.abs(xyz - center) < spacing, axis=1)
        np.testing.assert_allclose(mass[nearby].sum(), 1, rtol=eps)
        centroid = np.average(xyz[nearby], axis=0, weights=mass[nearby])
        np.testing.assert_allclose(centroid, center, atol=spacing * eps, rtol=0)


def test_meridian_sphere(simulation_parameters):
    """Check the hollow center, poles, twelve meridians and 1 µm tube diameter."""
    scene = make_lab_scene("sphere", simulation_parameters)
    np.testing.assert_array_equal(scene.centers_xyz_um, [[0, 0, 0]])
    equator = scene.density[np.argmin(abs(scene.axes_zyx_um[0]))]
    assert label(equator)[1] == 12
    assert _density_at(scene, 0, 0, 0) == 0
    assert _density_at(scene, 0, 0, -5) == 1
    assert _density_at(scene, 0, 0, 5) == 1
    assert _density_at(scene, 5, 0, 0) == 1
    assert _density_at(scene, 5.4, 0, 0) == 1
    assert _density_at(scene, 5.6, 0, 0) == 0
    assert _density_at(scene, 4.4, 0, 0) == 0
    assert _density_at(scene, 5, 0.4, 0) == 1
    assert _density_at(scene, 5, 0.6, 0) == 0
    gap = np.pi / 12
    assert _density_at(scene, 5 * np.cos(gap), 5 * np.sin(gap), 0) == 0


def test_spheres_cover_rois_and_overlaps(simulation_parameters):
    """Check physical spheres in all ROI interiors, shared strips and intersections."""
    scene = make_lab_scene("spheres", simulation_parameters)
    depth, width = scene.roi_size_zx_um
    assert (depth, width) == pytest.approx((14.72, 218.5))
    assert (len(scene.roi_z_um), len(scene.roi_x_um)) == (4, 4)
    np.testing.assert_allclose(np.diff(scene.roi_x_um), width * 0.85)
    np.testing.assert_allclose(np.diff(scene.roi_z_um), depth * 0.80)
    centers = scene.centers_xyz_um
    assert len(centers) == 16 + 24 + 9
    assert pdist(centers).min() > 11
    for x, y, z in centers:
        assert _density_at(scene, x + 5, y, z) == 1

    # Sorted ROI edges alternate between exclusive and shared regions.
    z, x = scene.roi_z_um, scene.roi_x_um
    z_edges = np.sort(np.r_[z - depth / 2, z + depth / 2])
    x_edges = np.sort(np.r_[x - width / 2, x + width / 2])
    counts, _, _ = np.histogram2d(centers[:, 2], centers[:, 0], (z_edges, x_edges))
    np.testing.assert_array_equal(counts, 1)

    # An interior sphere must fit in full, including the 0.5 µm tube radius.
    for cz in z:
        for cx in x:
            fits_z = abs(centers[:, 2] - cz) + 5.5 <= depth / 2
            fits_x = abs(centers[:, 0] - cx) + 5.5 <= width / 2
            assert np.any(fits_z & fits_x)


def test_siemens_target_matches_matlab_angular_pattern(simulation_parameters):
    """Check the half-bright core, angular extrema and finite sheet thickness."""
    scene = make_lab_scene("siemens-star", simulation_parameters)
    assert _density_at(scene, 0, 0, 0) == pytest.approx(0.5, abs=2e-7)
    assert _density_at(scene, 4, 0, 0) == pytest.approx(1, abs=2e-7)
    assert _density_at(scene, 4, 0, 0.05) == pytest.approx(0, abs=2e-7)

    # The exact angular minimum and midpoint fall between Cartesian voxels.
    features = simulation_parameters["specimens"]["siemens-star"]["features"]
    for phase, expected in ((np.pi / 100, 0), (np.pi / 200, 0.5)):
        axes = tuple(np.array([v]) for v in (0, 4 * np.sin(phase), 4 * np.cos(phase)))
        assert siemens_star(axes, **features).item() == pytest.approx(
            expected, abs=2e-7
        )


def test_line_pairs(simulation_parameters):
    """Resolve the prescribed pair spacings and integrated line lengths."""
    scene = make_lab_scene("line-pairs", simulation_parameters)
    features = simulation_parameters["specimens"]["line-pairs"]["features"]
    z, y, x = scene.axes_zyx_um
    profile = scene.density.sum(axis=(0, 1), dtype=float)
    occupied = x[profile > 0]
    pairs = scene.centers_xyz_um[:, 0].reshape(-1, 2)
    np.testing.assert_allclose(
        pairs[:, 1] - pairs[:, 0],
        [0.15, 0.23, 0.35, 0.53, 0.8, 1.2],
        rtol=0,
        atol=2e-15,
    )
    np.testing.assert_allclose(pairs[1:, 0] - pairs[:-1, 1], 1.8, atol=2e-15)
    for center in pairs.ravel():
        assert min(abs(occupied - center)) <= 0.05 / 2
    voxel_volume = np.prod([axis[1] - axis[0] for axis in (z, y, x)])
    boundaries = (pairs[:-1, 1] + pairs[1:, 0]) / 2
    masses = [
        part.sum() * voxel_volume
        for part in np.split(profile, np.searchsorted(x, boundaries))
    ]
    np.testing.assert_allclose(masses, 2 * features["length_um"], rtol=1e-6)
    np.testing.assert_allclose(
        profile.sum() * voxel_volume,
        pairs.size * features["length_um"],
        rtol=np.finfo(scene.density.dtype).eps,
    )
