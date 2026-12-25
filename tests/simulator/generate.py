"""Generate integration inputs with pytest tests/simulator/generate.py."""

import os
from itertools import product
from pathlib import Path
from typing import get_args

import pytest
from tests.fixtures.optics import (
    CHANNELS_NM,
    EXPOSURES_MS,
    GEOMETRIES,
    PROFILES,
    PROJECTION_EXPOSURES_MS,
    SCAN_STEPS_UM,
    SCENE_POSITIONS,
    acquisition_name,
    check_simulation_metadata,
    position_image,
)
from yaozarrs import open_group

from opm_processing.simulation import (
    clear_simulation_caches,
    projection_step_um,
    simulate_acquisition,
)
from opm_processing.simulation.backend import xp
from opm_processing.simulation.camera import ScanMode


@pytest.fixture
def output_directory():
    """Write to the integration data directory and clear caches between acquisitions."""
    directory = Path(os.environ["OPM_SIMULATION_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    yield directory
    clear_simulation_caches()


@pytest.mark.integration
@pytest.mark.parametrize(
    "target", sorted(GEOMETRIES, key=lambda name: len(SCENE_POSITIONS[name]))
)
@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("nm", CHANNELS_NM)
@pytest.mark.parametrize(
    "step, ms, mode",
    [
        *product(SCAN_STEPS_UM, EXPOSURES_MS, get_args(ScanMode)),
        *((projection_step_um(), ms, "projection") for ms in PROJECTION_EXPOSURES_MS),
    ],
)
def test_generate_acquisition(
    output_directory,
    tmp_path,
    simulation_parameters,
    target,
    profile,
    nm,
    step,
    ms,
    mode,
):
    """Save one full simulation and reopen the recorded camera data for each position."""
    settings = (step, profile, nm)
    path = output_directory / acquisition_name(target, settings, ms, mode)
    store = simulate_acquisition(
        tmp_path / path.name,
        target,
        wavelength_nm=nm,
        profile=profile,
        scan_step_um=step,
        exposure_ms=ms,
        mode=mode,
        config=simulation_parameters,
    )
    store.rename(path)

    root = open_group(path)
    check_simulation_metadata(root, target, settings, ms, mode, simulation_parameters)
    for position in range(root.attrs["opm_v2"]["index_sizes"]["p"]):
        image = position_image(root, position)
        data = image["0"].to_tensorstore()
        assert data.dtype.numpy_dtype == xp.uint16
        assert data.shape[-2:] == simulation_parameters["camera_shape_yx"]
