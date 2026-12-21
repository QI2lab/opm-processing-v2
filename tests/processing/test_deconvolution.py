"""Measure resolution on the same simulated point volume before and after RLGC."""

from types import SimpleNamespace

import pytest

from opm_processing.dataio.deconvolution import psf_parameters_from_metadata
from opm_processing.imageprocessing.camera import camera_correct, illumination_correct
from opm_processing.imageprocessing.opmpsf import generate_skewed_psf
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.metrics import (
    isolated_point_windows,
    mean_point_mtf,
    mtf50_areas,
    mtf_profiles,
)
from opm_processing.simulation.optics import illumination_profile

pytestmark = [pytest.mark.unit, pytest.mark.gpu]


@pytest.mark.parametrize(
    "scene_roi", [("points", (0, 0))], indirect=True, ids=["points"]
)
@pytest.mark.parametrize(
    "optical_settings, scan_factor",
    [
        pytest.param((0.4, "uniform", 488), 1, id="0.4um-488nm"),
        pytest.param((0.1, "uniform", 488), 1, id="0.1um-488nm"),
        pytest.param((0.4, "uniform", 488), 4, id="0.4um-488nm-4x"),
        pytest.param((0.8, "uniform", 488), 2, id="0.8um-488nm-2x"),
        pytest.param((0.8, "uniform", 488), 8, id="0.8um-488nm-8x"),
        pytest.param((1.2, "uniform", 488), 3, id="1.2um-488nm-3x"),
        pytest.param((1.2, "uniform", 488), 12, id="1.2um-488nm-12x"),
    ],
    indirect=["optical_settings"],
    scope="session",
)
@pytest.mark.parametrize("exposure_ms", [10.0], indirect=True, ids=["10ms"])
def test_point_mtf(
    camera_volume,
    lab_scene,
    camera_calibration,
    optical_settings,
    scan_factor,
    simulation_parameters,
    request,
):
    """Require RLGC to increase MTF50 on every axis and central area in every cut."""
    from opm_processing.imageprocessing.rlgc import rlgc

    step, profile, nm = optical_settings
    microscope = simulation_parameters["microscope"]
    pitch = microscope["pixel_size_um"]
    reconstruction_step = step / scan_factor

    camera = camera_calibration
    calibrated = camera_correct(
        to_host(camera_volume), camera.offset_adu, camera.electrons_per_adu
    )
    width = camera.shape_yx[1]
    x = (xp.arange(width) - (width - 1) / 2) * pitch
    field = illumination_profile(x, width * pitch, profile, simulation_parameters)
    instrument = illumination_correct(
        calibrated, to_host(xp.broadcast_to(field, camera.shape_yx))
    )

    parameters = psf_parameters_from_metadata(SimpleNamespace(deconvolution=None))
    parameters["lens"] = dict(
        microscope["psf_parameters"], NA=microscope["numerical_aperture"]
    )
    parameters["skewed_depth_um"] = microscope["psf_depth_um"]
    # RLGC blurs on the reconstruction grid and samples only the acquired planes.
    psf = generate_skewed_psf(
        nm / 1000,
        pitch,
        reconstruction_step,
        microscope["angle_deg"],
        parameters=parameters,
    )
    restored = rlgc(
        instrument,
        psf,
        read_noise=camera.read_noise_e,
        scan_upsample_factor=scan_factor,
        boundary="reflect" if scan_factor == 1 else "zero",
        verbose=1,
    )
    planes = (instrument.shape[0] - 1) * scan_factor + 1
    assert restored.shape == (planes, *instrument.shape[1:])

    measurements = {}
    for name, volume, scan_step in (
        ("instrument", instrument, step),
        ("rlgc", restored, reconstruction_step),
    ):
        spacing = (scan_step, pitch, pitch)
        windows = isolated_point_windows(
            lab_scene.centers_xyz_um, volume.shape, spacing, microscope
        )
        assert len(windows) > 1
        request.node.user_properties.append((f"{name}_isolated_points", len(windows)))
        mtf = mean_point_mtf(volume, windows)
        assert xp.isfinite(mtf).all()
        measurements[name] = mtf50_areas(mtf, spacing)
        for plane, area in measurements[name].items():
            request.node.user_properties.append((f"{name}_{plane}_mtf50_area", area))
        for axis, (frequency, curve, half) in mtf_profiles(mtf, spacing).items():
            assert half is not None, f"{name} {axis} has no measured MTF50 crossing"
            measurements[name][axis] = half
            request.node.user_properties.extend(
                [
                    (f"{name}_{axis}_frequency", frequency.tolist()),
                    (f"{name}_{axis}_mtf", curve.tolist()),
                    (f"{name}_{axis}_mtf50", half),
                ]
            )

    for metric in ("x", "row", "scan", "xy", "xz", "yz"):
        assert measurements["rlgc"][metric] > measurements["instrument"][metric], metric
