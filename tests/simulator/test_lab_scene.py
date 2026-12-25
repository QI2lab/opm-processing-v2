"""Physical dimensions, positions and fluorescence of the simulator's five scenes."""

import pytest

from opm_processing.simulation.backend import ndimage, xp
from opm_processing.simulation.lab_scene import siemens_star

pytestmark = pytest.mark.unit


def _density_at(scene, x, y, z):
    """Read the nearest Cartesian sample at a known XYZ landmark in µm."""
    indices = tuple(
        xp.argmin(abs(axis - position))
        for axis, position in zip(scene.axes_zyx_um, (z, y, x), strict=True)
    )
    return scene.density[indices]


def _fluorescent_voxels(scene):
    """Read XYZ coordinates and integrated fluorescence of nonzero voxels."""
    z, y, x = scene.axes_zyx_um
    density = xp.asarray(scene.density)
    k, j, i = xp.nonzero(density)
    volume = (x[1] - x[0]) * (y[1] - y[0]) * (z[1] - z[0])
    return xp.column_stack((x[i], y[j], z[k])), density[k, j, i].astype(float) * volume


def test_distributed_points_preserve_positions_and_mass(
    simulation_parameters, lab_scene_factory
):
    """Each deposited point has unit mass and its original subvoxel centroid."""
    scene = lab_scene_factory("points")
    pitch = simulation_parameters["microscope"]["fine_spacing_um"]
    centers = scene.centers_xyz_um
    assert len(centers) == simulation_parameters["lab_scenes"]["point_count"]
    for axis in scene.axes_zyx_um:
        xp.testing.assert_allclose(xp.diff(axis), pitch)

    xyz, mass = _fluorescent_voxels(scene)
    precision = xp.finfo(scene.density.dtype).eps
    xp.testing.assert_allclose(mass.sum(), len(centers), rtol=precision)
    for center in centers:
        neighbors = xp.all(abs(xyz - center) < pitch, axis=1)
        weights = mass[neighbors]
        xp.testing.assert_allclose(weights.sum(), 1, rtol=precision)
        measured = xp.average(xyz[neighbors], axis=0, weights=weights)
        xp.testing.assert_allclose(measured, center, rtol=0, atol=pitch * precision)


def test_meridian_sphere(lab_scene_factory, simulation_parameters):
    """Trace a tube across the equator and check both poles and the hollow core."""
    scene = lab_scene_factory("sphere")
    sphere = simulation_parameters["specimens"]["sphere"]["features"]
    radius = sphere["diameter_um"] / 2
    tube = sphere["tube_diameter_um"] / 2
    margin = 2 * simulation_parameters["microscope"]["fine_spacing_um"]
    xp.testing.assert_array_equal(scene.centers_xyz_um, [[0, 0, 0]])
    assert _density_at(scene, 0, 0, 0) == 0
    for pole in (-radius, radius):
        assert _density_at(scene, 0, 0, pole) == 1

    equator = scene.density[xp.argmin(abs(scene.axes_zyx_um.z))]
    assert ndimage.label(equator)[1] == sphere["meridians"]
    gap_angle = xp.pi / sphere["meridians"]
    gap_x = radius * xp.cos(gap_angle)
    gap_y = radius * xp.sin(gap_angle)
    assert _density_at(scene, gap_x, gap_y, 0) == 0

    assert _density_at(scene, radius, 0, 0) == 1
    for distance, expected in ((tube - margin, 1), (tube + margin, 0)):
        assert _density_at(scene, radius + distance, 0, 0) == expected
        assert _density_at(scene, radius - distance, 0, 0) == expected
        assert _density_at(scene, radius, distance, 0) == expected


def test_spheres_cover_rois_and_overlaps(lab_scene_factory, simulation_parameters):
    """Each ROI contains a complete sphere and each shared region has one center."""
    scene = lab_scene_factory("spheres")
    layout = simulation_parameters["lab_scenes"]
    microscope = simulation_parameters["microscope"]
    rows, columns = simulation_parameters["camera_shape_yx"]
    pitch = microscope["pixel_size_um"]
    height = rows * pitch
    depth = height * float(xp.sin(xp.deg2rad(microscope["angle_deg"])))
    assert scene.roi_size_zyx_um == pytest.approx((depth, height, columns * pitch))

    axes = scene.roi_z_um, scene.roi_y_um, scene.roi_x_um
    sizes = scene.roi_size_zyx_um
    counts = layout["roi_count_zyx"]
    assert tuple(map(len, axes)) == tuple(counts)
    # Sorted tile edges alternate between interiors and shared regions.
    edges = []
    for axis, size, overlap in zip(axes, sizes, layout["overlap_zyx"], strict=True):
        xp.testing.assert_allclose(xp.diff(axis), size * (1 - overlap))
        edges.append(xp.sort(xp.r_[axis - size / 2, axis + size / 2]))

    centers = scene.centers_xyz_um
    nz, ny, nx = counts
    assert len(centers) == (2 * nz - 1) * (2 * ny - 1) * (2 * nx - 1)
    occupancy, _ = xp.histogramdd(centers, edges[::-1])
    xp.testing.assert_array_equal(occupancy, 1)
    assert len(xp.unique(centers[:, :2], axis=0)) == len(centers)

    sphere = simulation_parameters["specimens"]["sphere"]["features"]
    radius = sphere["diameter_um"] / 2
    outer = radius + sphere["tube_diameter_um"] / 2
    i, j = xp.triu_indices(len(centers), k=1)
    assert xp.all(xp.linalg.norm(centers[i] - centers[j], axis=1) > 2 * outer)
    for cx, cy, cz in centers:
        for x in (cx - radius, cx + radius):
            assert _density_at(scene, x, cy, cz) == 1
    for edge in edges[2][1:-1]:
        assert xp.any(abs(centers[:, 0] - edge) < radius)

    for roi in scene.positions:
        origin = xp.stack([axis[i] for axis, i in zip(axes, roi, strict=True)])
        extent = abs(centers[:, ::-1] - origin) + outer
        assert xp.any(xp.all(extent <= xp.asarray(sizes) / 2, axis=1))


def test_siemens_star(lab_scene_factory, simulation_parameters):
    """Sample the core, one angular cycle and the full fluorescent Z extent."""
    scene = lab_scene_factory("siemens-star")
    star = simulation_parameters["specimens"]["siemens-star"]["features"]
    pitch = simulation_parameters["microscope"]["fine_spacing_um"]
    radius = star["radius_um"] * (1 + star["center_radius_fraction"]) / 2
    assert _density_at(scene, 0, 0, 0).item() == pytest.approx(0.5, abs=2e-7)
    assert _density_at(scene, radius, 0, 0).item() == pytest.approx(1, abs=2e-7)

    # Evaluate the exact angles, which generally fall between Cartesian samples.
    for fraction, value in ((0.25, 0.5), (0.5, 0), (0.75, 0.5), (1, 1)):
        angle = fraction * 2 * xp.pi / star["cycles"]
        x, y = radius * xp.cos(angle), radius * xp.sin(angle)
        axes = tuple(xp.atleast_1d(v) for v in (0, y, x))
        assert siemens_star(axes, **star).item() == pytest.approx(value, abs=2e-7)

    first_dark = int(xp.ceil(star["thickness_um"] / (2 * pitch)))
    depths = scene.axes_zyx_um.z[scene.density.any(axis=(1, 2))]
    xp.testing.assert_array_equal(depths, xp.arange(1 - first_dark, first_dark) * pitch)
    assert _density_at(scene, radius, 0, first_dark * pitch).item() == pytest.approx(
        0, abs=2e-7
    )


def test_line_pairs(simulation_parameters, lab_scene_factory):
    """Verify the spacing, physical dimensions and integrated length of the cylinders."""
    scene = lab_scene_factory("line-pairs")
    lines = simulation_parameters["specimens"]["line-pairs"]["features"]
    pitch = simulation_parameters["microscope"]["fine_spacing_um"]
    centers = scene.centers_xyz_um
    pairs = centers[:, 0].reshape(-1, 2)
    xp.testing.assert_allclose(
        pairs[:, 1] - pairs[:, 0], xp.asarray(lines["gaps_um"]), rtol=0, atol=2e-15
    )
    xp.testing.assert_allclose(
        pairs[1:, 0] - pairs[:-1, 1], lines["pair_gap_um"], atol=2e-15
    )

    xyz, mass = _fluorescent_voxels(scene)
    distance = abs(xyz[:, 0, None] - centers[:, 0])
    assert xp.all(distance.min(axis=0) <= pitch / 2)
    nearest = distance.argmin(axis=1)
    length, diameter = lines["length_um"], lines["diameter_um"]
    half_size = xp.asarray([diameter, length, diameter]) / 2
    # A boundary lies within half a voxel plus half a subvoxel of its end sample.
    subpitch = pitch / lines["voxel_samples"]
    for i, center in enumerate(centers):
        points = xyz[nearest == i] - center
        ends = xp.stack((points.min(axis=0), points.max(axis=0)))
        xp.testing.assert_allclose(
            ends, xp.stack((-half_size, half_size)), rtol=0, atol=(pitch + subpitch) / 2
        )

    pair_mass = xp.bincount(nearest // 2, weights=mass, minlength=len(pairs))
    xp.testing.assert_allclose(pair_mass, 2 * length, rtol=1e-6)
    xp.testing.assert_allclose(
        mass.sum(), len(centers) * length, rtol=xp.finfo(scene.density.dtype).eps
    )
