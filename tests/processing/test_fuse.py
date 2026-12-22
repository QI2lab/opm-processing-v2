"""Tile selection for the simulated 4 × 4 sphere mosaic."""

import pytest

from opm_processing.imageprocessing.tilefusion import (
    _select_nearest_registration_pairs,
    _select_registration_pairs,
)
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.lab_scene import _sphere_layout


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

    # Acquisition order advances by one along X and by four along Z.
    lateral = [(i, i + 1) for i in range(16) if i % 4 != 3]
    depth = [(i, i + 4) for i in range(12)]
    diagonals = []
    for i in (0, 1, 2, 4, 5, 6, 8, 9, 10):  # Upper left of each 2 × 2 block.
        diagonals.extend(((i, i + 5), (i + 1, i + 4)))

    assert sorted(overlaps) == sorted(lateral + depth + diagonals)
    assert sorted(nearest) == sorted(lateral + depth)
