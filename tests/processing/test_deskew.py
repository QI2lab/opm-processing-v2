"""Compare production deskew with direct Cartesian light-sheet imaging."""

import pytest

from opm_processing.imageprocessing.camera import camera_correct
from opm_processing.imageprocessing.opmpsf import camera_grid_center
from opm_processing.imageprocessing.opmtools import deskew_coverage, orthogonal_deskew
from opm_processing.simulation.backend import signal, to_host, xp
from opm_processing.simulation.camera import capture_scan
from opm_processing.simulation.optics import cartesian_scan

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "scene_roi",
    [("points", (0, 0, 0)), ("sphere", (0, 0, 0))],
    indirect=True,
    ids=["points", "sphere"],
)
@pytest.mark.parametrize(
    "optical_settings", [(0.4, "uniform", 488)], indirect=True, ids=["0.4um-488nm"]
)
@pytest.mark.parametrize("exposure_ms", [10.0], indirect=True, ids=["10ms"])
def test_deskew(
    lab_scene,
    camera_volume,
    camera_calibration,
    optical_settings,
    exposure_ms,
    simulation_parameters,
):
    """Require two-decimal Pearson r >= 0.80 and a zero-lag 3D peak in the shared field."""
    camera = camera_calibration
    microscope = simulation_parameters["microscope"]
    pitch, angle = microscope["pixel_size_um"], microscope["angle_deg"]
    step, _, nm = optical_settings
    height, width = camera.shape_yx

    # Center the Cartesian camera on the nearest rows of the physical output grid.
    cz, cy, _ = camera_grid_center(camera_volume.shape, pitch, step, angle)
    y0 = round(cy / pitch - (height - 1) / 2)
    center_y = (y0 + (height - 1) / 2) * pitch - cy
    # Default deskew averages adjacent Z planes, placing each sample at their midpoint.
    z_um = xp.arange(pitch / 2, 2 * cz, 2 * pitch) - cz
    planes = cartesian_scan(
        lab_scene,
        simulation_parameters,
        wavelength_nm=nm,
        z_um=z_um,
        center_y_um=center_y,
    )
    # Use a separate noise stream from the oblique camera fixture.
    raw = capture_scan(tuple(planes), camera, exposure_ms=exposure_ms, seed=1)
    reference = camera_correct(
        to_host(raw), camera.offset_adu, camera.electrons_per_adu
    )

    corrected = camera_correct(
        to_host(camera_volume), camera.offset_adu, camera.electrons_per_adu
    )
    deskewed = orthogonal_deskew(corrected, angle, step, pitch)
    observed = xp.asarray(deskewed[:, y0 : y0 + height, :width])
    reference = xp.asarray(reference)
    assert observed.shape == reference.shape

    coverage = deskew_coverage(
        corrected.shape,
        reference.shape,
        angle,
        step,
        pitch,
        downsample_factor=2,
        origin_zy=(0, y0),
    )
    covered = xp.asarray(coverage, dtype=bool)
    pearson = xp.corrcoef(observed[covered].ravel(), reference[covered].ravel())
    assert xp.round(pearson[0, 1], 2) >= 0.80

    # Preserve spatial coordinates when excluding unmeasured rows from the FFT.
    observed[~covered] = 0
    reference[~covered] = 0
    correlation = signal.correlate(observed, reference, mode="full", method="fft")
    peak = xp.unravel_index(correlation.argmax(), correlation.shape)
    assert tuple(map(int, peak)) == tuple(n - 1 for n in reference.shape)
