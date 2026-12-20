"""Camera calibration inputs and independent simulated exposures."""

from collections import defaultdict

import pytest

from opm_processing.simulation.backend import xp


@pytest.fixture(scope="package")
def fluorescent_pixels(
    lab_scene, simulation_parameters, optical_volume, camera_calibration
):
    """Select pixels covering the unblurred point sources before digitization."""
    from opm_processing.simulation.camera import bin_photon_rate, bin_sensor_pixels
    from opm_processing.simulation.optics import _sample

    p = simulation_parameters["microscope"]
    masks, rates = [], []
    for plane in optical_volume:
        grid = xp.atleast_1d(plane.scan_um), plane.row_um, plane.x_um
        specimen = _sample(lab_scene.density, lab_scene.axes_zyx_um, grid, p)[0]
        rate = bin_photon_rate(plane, camera_calibration)
        mask = (bin_sensor_pixels(specimen > 0, camera_calibration) > 0) & (rate > 0)
        masks.append(mask)
        rates.append(rate[mask])
    return xp.stack(masks), xp.concatenate(rates)


@pytest.fixture(scope="module")
def camera_draws(fluorescent_pixels, camera_calibration, exposure_ms):
    """Draw independent exposures of the same features in optical scan order."""
    from opm_processing.simulation.camera import digitize

    _, rates = fluorescent_pixels
    expected = rates * exposure_ms
    # Keep these seeds separate from capture_scan's exposure-based seeds.
    draws = xp.empty((1024, rates.size), dtype=xp.uint16)
    for i in range(len(draws)):
        draws[i] = digitize(expected, camera_calibration, seed=1024 + i)
    return draws


@pytest.fixture(scope="session")
def rms_by_exposure():
    """Compare medians across optical settings separately by unit and exposure."""
    results = defaultdict(list)
    yield results
    for (unit, exposure_ms), pairs in results.items():
        observed, simulated = xp.median(xp.asarray(pairs), axis=0)
        xp.testing.assert_allclose(
            observed, simulated, rtol=0.10, atol=0, err_msg=f"{unit}, {exposure_ms} ms"
        )


@pytest.fixture
def camera_gain_profile():
    """Provide a prescribed nonuniform detector response for calibration tests."""
    return xp.linspace(0.7, 1.3, 1900, dtype=xp.float32)


@pytest.fixture
def camera_codes():
    """All recorded uint16 values for physical gain, offset and saturation checks."""
    return xp.arange(65536, dtype=xp.uint16).reshape(16, 16, 256)
