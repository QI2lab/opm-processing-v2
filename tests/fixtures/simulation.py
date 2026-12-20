"""Share saved simulations and verify their original camera bytes."""

from hashlib import sha256
from pathlib import Path

import pytest


def pytest_addoption(parser):
    """Allow processing tests to reuse a completed simulation run."""
    parser.addoption(
        "--simulation-dir",
        type=Path,
        help="Pytest directory containing saved OPM scans",
    )


@pytest.fixture(scope="module")
def simulation_filename(scene_name, optical_settings, exposure_ms, scan_mode):
    """Identify the acquisition by its complete simulation settings."""
    step, profile, nm = optical_settings
    return (
        f"{scene_name}_{profile}_{nm}nm_{step}um_{exposure_ms}ms_{scan_mode}.ome.zarr"
    )


@pytest.fixture(scope="module")
def simulated_scan_path(request, simulation_filename):
    """Open exactly one existing case or use this run's shared acquisition."""
    directory = request.config.getoption("--simulation-dir")
    if directory is None:
        return request.getfixturevalue("saved_acquisition")[0]
    matches = list(directory.glob(f"simulation[0-9]*/{simulation_filename}"))
    if len(matches) != 1:
        pytest.fail(
            f"Expected one {simulation_filename} under {directory}, found {len(matches)}"
        )
    return matches[0]


@pytest.fixture(scope="session")
def _saved_scans():
    """Share finalized stores and their pixel checksums within one pytest run."""
    return {}


@pytest.fixture(scope="module")
def saved_acquisition(
    tmp_path_factory,
    simulation_filename,
    _saved_scans,
    simulation_parameters,
    scene_name,
    lab_scene_factory,
    optical_settings,
    exposure_ms,
    capture_scan,
    scan_mode,
):
    """Write the exact camera volumes used by the unit tests."""
    from opm_processing.simulation.backend import to_host
    from opm_processing.simulation.saving import save_simulation

    key = scene_name, optical_settings, exposure_ms, scan_mode
    if key in _saved_scans:
        return _saved_scans[key]

    scene = lab_scene_factory(scene_name)
    step, profile, nm = optical_settings
    checksum = sha256()

    def frames():
        """Hash the camera bytes before they reach the acquisition writer."""
        for roi in scene.positions:
            for frame in capture_scan(scene_name, roi, exposure_ms, scan_mode):
                image = to_host(frame)
                checksum.update(image)
                yield image

    path = tmp_path_factory.mktemp("simulation") / simulation_filename
    save_simulation(
        path,
        frames(),
        scene,
        simulation_parameters,
        wavelength_nm=nm,
        profile=profile,
        scan_step_um=step,
        exposure_ms=exposure_ms,
        mode=scan_mode,
    )
    _saved_scans[key] = path, checksum.digest()
    return _saved_scans[key]
