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
        xp.testing.assert_allclose(xp.diff(axis), spacing)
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


def test_meridian_sphere(lab_scene_factory, simulation_parameters):
    """Check the hollow center, poles, meridian count and tube boundaries."""
    scene = lab_scene_factory("sphere")
    features = simulation_parameters["specimens"]["sphere"]["features"]
    radius = features["diameter_um"] / 2
    tube = features["tube_diameter_um"] / 2
    margin = 2 * simulation_parameters["microscope"]["fine_spacing_um"]
    inside, outside = tube - margin, tube + margin
    xp.testing.assert_array_equal(scene.centers_xyz_um, [[0, 0, 0]])
    equator = scene.density[xp.argmin(abs(scene.axes_zyx_um[0]))]
    assert ndimage.label(equator)[1] == features["meridians"]
    assert _density_at(scene, 0, 0, 0) == 0
    assert _density_at(scene, 0, 0, -radius) == 1
    assert _density_at(scene, 0, 0, radius) == 1
    assert _density_at(scene, radius, 0, 0) == 1
    assert _density_at(scene, radius + inside, 0, 0) == 1
    assert _density_at(scene, radius + outside, 0, 0) == 0
    assert _density_at(scene, radius - outside, 0, 0) == 0
    assert _density_at(scene, radius, inside, 0) == 1
    assert _density_at(scene, radius, outside, 0) == 0
    gap = xp.pi / features["meridians"]
    assert _density_at(scene, radius * xp.cos(gap), radius * xp.sin(gap), 0) == 0


def test_spheres_cover_rois_and_overlaps(lab_scene_factory, simulation_parameters):
    """Check the meridians in every interior, shared face, edge and corner."""
    scene = lab_scene_factory("spheres")
    p = simulation_parameters["microscope"]
    rows, columns = simulation_parameters["camera_shape_yx"]
    layout = simulation_parameters["lab_scenes"]
    nz, ny, nx = layout["roi_count_zyx"]
    overlap_z, overlap_y, overlap_x = layout["overlap_zyx"]
    sphere = simulation_parameters["specimens"]["sphere"]["features"]
    outer = (sphere["diameter_um"] + sphere["tube_diameter_um"]) / 2

    # Project the physical sensor pitch back to the specimen in whole nanometers.
    lens_ratio = p["o3_focal_length_mm"] / p["o3_tube_lens_mm"]
    index_ratio = p["o2_refractive_index"] / dict(p["psf_parameters"])["ni"]
    pitch = round(1000 * p["sensor_pixel_um"] * lens_ratio * index_ratio) / 1000
    depth, height, width = scene.roi_size_zyx_um
    assert depth == pytest.approx(
        rows * pitch * float(xp.sin(xp.deg2rad(p["angle_deg"])))
    )
    assert height == pytest.approx(rows * pitch)
    assert width == pytest.approx(columns * pitch)
    z, y, x = scene.roi_z_um, scene.roi_y_um, scene.roi_x_um
    assert (len(z), len(y), len(x)) == (nz, ny, nx)
    xp.testing.assert_allclose(xp.diff(x), width * (1 - overlap_x))
    xp.testing.assert_allclose(xp.diff(y), height * (1 - overlap_y))
    xp.testing.assert_allclose(xp.diff(z), depth * (1 - overlap_z))
    centers = scene.centers_xyz_um
    assert len(centers) == (2 * nz - 1) * (2 * ny - 1) * (2 * nx - 1)
    assert len(xp.unique(centers[:, :2], axis=0)) == len(centers)
    i, j = xp.triu_indices(len(centers), k=1)
    assert xp.linalg.norm(centers[i] - centers[j], axis=1).min() > 2 * outer
    radius = sphere["diameter_um"] / 2
    for cx, cy, cz in centers:
        assert _density_at(scene, cx + radius, cy, cz) == 1
        assert _density_at(scene, cx - radius, cy, cz) == 1

    # Sorted ROI edges alternate between exclusive and shared regions.
    z_edges = xp.sort(xp.r_[z - depth / 2, z + depth / 2])
    y_edges = xp.sort(xp.r_[y - height / 2, y + height / 2])
    x_edges = xp.sort(xp.r_[x - width / 2, x + width / 2])
    counts, _ = xp.histogramdd(centers, (x_edges, y_edges, z_edges))
    xp.testing.assert_array_equal(counts, 1)

    # Each internal X boundary passes between opposite fluorescent meridians.
    for edge in x_edges[1:-1]:
        assert xp.any(abs(centers[:, 0] - edge) < radius)

    # An interior sphere must fit in full, including the tube radius.
    for z_idx, y_idx, x_idx in scene.positions:
        fits_z = abs(centers[:, 2] - z[z_idx]) + outer <= depth / 2
        fits_y = abs(centers[:, 1] - y[y_idx]) + outer <= height / 2
        fits_x = abs(centers[:, 0] - x[x_idx]) + outer <= width / 2
        assert xp.any(fits_z & fits_y & fits_x)


def test_siemens_target_matches_matlab_angular_pattern(
    simulation_parameters, lab_scene_factory
):
    """Check the half-bright core, angular extrema and finite sheet thickness."""
    scene = lab_scene_factory("siemens-star")
    features = simulation_parameters["specimens"]["siemens-star"]["features"]
    spacing = simulation_parameters["microscope"]["fine_spacing_um"]
    radius = features["radius_um"] * (1 + features["center_radius_fraction"]) / 2
    outside = int(xp.ceil(features["thickness_um"] / (2 * spacing)))
    assert _density_at(scene, 0, 0, 0).item() == pytest.approx(0.5, abs=2e-7)
    assert _density_at(scene, radius, 0, 0).item() == pytest.approx(1, abs=2e-7)
    z = scene.axes_zyx_um[0]
    occupied = scene.density.any(axis=(1, 2))
    xp.testing.assert_array_equal(
        z[occupied], xp.arange(1 - outside, outside) * spacing
    )
    assert _density_at(scene, radius, 0, outside * spacing).item() == pytest.approx(
        0, abs=2e-7
    )

    # The exact angular minimum and midpoint fall between Cartesian voxels.
    half_cycle = xp.pi / features["cycles"]
    for phase, expected in ((half_cycle, 0), (half_cycle / 2, 0.5)):
        axes = tuple(
            xp.asarray(v).reshape(1)
            for v in (0, radius * xp.sin(phase), radius * xp.cos(phase))
        )
        assert siemens_star(axes, **features).item() == pytest.approx(
            expected, abs=2e-7
        )


def test_line_pairs(simulation_parameters, lab_scene_factory):
    """Resolve the prescribed pair spacings and integrated line lengths."""
    scene = lab_scene_factory("line-pairs")
    features = simulation_parameters["specimens"]["line-pairs"]["features"]
    spacing = simulation_parameters["microscope"]["fine_spacing_um"]
    z, y, x = scene.axes_zyx_um
    profile = scene.density.sum(axis=(0, 1), dtype=float)
    occupied = x[profile > 0]
    pairs = scene.centers_xyz_um[:, 0].reshape(-1, 2)
    xp.testing.assert_allclose(
        pairs[:, 1] - pairs[:, 0],
        xp.asarray(features["gaps_um"]),
        rtol=0,
        atol=2e-15,
    )
    xp.testing.assert_allclose(
        pairs[1:, 0] - pairs[:-1, 1], features["pair_gap_um"], atol=2e-15
    )
    for center in pairs.ravel():
        assert xp.min(abs(occupied - center)) <= spacing / 2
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
