"""Share saved simulations and verify their original camera bytes."""

from hashlib import sha256
from pathlib import Path

import pytest


def pytest_addoption(parser):
    """Allow processing tests to reuse a completed simulation run."""
    parser.addoption(
        "--simulation-dir",
        type=Path,
        help="Pytest directory containing the original OPM scans",
    )
    parser.addoption(
        "--repeat-dir",
        type=Path,
        help="Pytest directory containing independent camera repeats",
    )


@pytest.fixture(scope="module")
def simulation_filename(
    scene_name, optical_settings, exposure_ms, scan_mode, simulation_parameters
):
    """Identify the acquisition by its complete simulation settings."""
    step, profile, nm = optical_settings
    if scene_name == "siemens-star":
        features = simulation_parameters["specimens"][scene_name]["features"]
        scene_name = f"{scene_name}-{features['thickness_um'] * 1000:g}nm"
    return (
        f"{scene_name}_{profile}_{nm}nm_{step}um_{exposure_ms}ms_{scan_mode}.ome.zarr"
    )


def repeat_seed(filename):
    """Give each acquisition a reproducible camera stream distinct from its first draw."""
    return int.from_bytes(sha256(filename.encode()).digest()[:8], "little")


def _stored_scan(directory, filename):
    """Require one matching acquisition in a supplied pytest directory."""
    matches = list(directory.glob(f"simulation[0-9]*/{filename}"))
    if len(matches) != 1:
        pytest.fail(f"Expected one {filename} under {directory}, found {len(matches)}")
    return matches[0]


@pytest.fixture(scope="module")
def simulated_scan_pair(request, simulation_filename):
    """Read each draw from disk, generating only the draws with no supplied run."""
    first = request.config.getoption("--simulation-dir")
    second = request.config.getoption("--repeat-dir")
    original = (
        _stored_scan(first, simulation_filename)
        if first is not None
        else request.getfixturevalue("saved_acquisition")[0]
    )
    repeat = (
        _stored_scan(second, "repeat_" + simulation_filename)
        if second is not None
        else request.getfixturevalue("repeat_acquisition")
    )
    return original, repeat


@pytest.fixture(scope="session")
def _saved_scans():
    """Share finalized stores and their pixel checksums within one pytest run."""
    return {}


@pytest.fixture(scope="module")
def write_acquisition(
    tmp_path_factory,
    simulation_parameters,
    scene_name,
    lab_scene_factory,
    optical_settings,
    exposure_ms,
    scan_mode,
):
    """Use the same opm-v2 writer and acquisition plan for both draws."""
    from opm_processing.simulation.saving import save_simulation

    scene = lab_scene_factory(scene_name)
    step, profile, nm = optical_settings

    def write(filename, frames):
        return save_simulation(
            tmp_path_factory.mktemp("simulation") / filename,
            frames,
            scene,
            simulation_parameters,
            wavelength_nm=nm,
            profile=profile,
            scan_step_um=step,
            exposure_ms=exposure_ms,
            mode=scan_mode,
        )

    return write


@pytest.fixture(scope="module")
def saved_acquisition(
    simulation_filename,
    _saved_scans,
    write_acquisition,
    scene_name,
    lab_scene_factory,
    exposure_ms,
    capture_scan,
    scan_mode,
):
    """Write the exact camera volumes used by the unit tests."""
    from opm_processing.simulation.backend import to_host

    if simulation_filename in _saved_scans:
        return _saved_scans[simulation_filename]

    scene = lab_scene_factory(scene_name)
    checksum = sha256()

    def frames():
        """Hash the camera bytes before they reach the acquisition writer."""
        for roi in scene.positions:
            for frame in capture_scan(scene_name, roi, exposure_ms, scan_mode):
                image = to_host(frame)
                checksum.update(image)
                yield image

    path = write_acquisition(simulation_filename, frames())
    _saved_scans[simulation_filename] = path, checksum.digest()
    return _saved_scans[simulation_filename]


@pytest.fixture(scope="module")
def repeat_acquisition(
    simulation_filename,
    write_acquisition,
    scene_name,
    lab_scene_factory,
    render_scan,
    camera_calibration,
    exposure_ms,
    scan_mode,
):
    """Draw new shot and read noise from the unchanged optical volume."""
    from opm_processing.simulation.backend import to_host
    from opm_processing.simulation.camera import capture_scan

    def frames():
        for roi in lab_scene_factory(scene_name).positions:
            volume = capture_scan(
                render_scan(scene_name, roi),
                camera_calibration,
                exposure_ms=exposure_ms,
                mode=scan_mode,
                roi_zx=roi,
                seed=repeat_seed(simulation_filename),
            )
            yield from to_host(volume)

    return write_acquisition("repeat_" + simulation_filename, frames())
