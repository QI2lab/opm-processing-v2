"""Check RLGC kernel centering and resolution on simulated point sources."""

from functools import cache

import pytest
from tests.fixtures.optics import CHANNELS_NM

from opm_processing.imageprocessing.camera import camera_correct, illumination_correct
from opm_processing.imageprocessing.opmpsf import prepare_rlgc_kernel
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.metrics import (
    isolated_point_windows,
    mean_point_mtf,
    mtf50_areas,
    mtf_profiles,
    point_response_geometry,
)
from opm_processing.simulation.optics import (
    cartesian_point_response,
    illumination_profile,
    point_response,
)

pytestmark = [pytest.mark.unit, pytest.mark.gpu]


@pytest.mark.parametrize("nm", CHANNELS_NM)
@pytest.mark.parametrize("projection", [False, True], ids=["volume", "projection"])
@pytest.mark.parametrize("microscope", ["opm", "cartesian"])
def test_rlgc_kernel_center(simulation_parameters, nm, projection, microscope):
    """The camera's selected central pixel must be the center of an odd RLGC kernel."""
    config = simulation_parameters
    p = config["microscope"]
    if microscope == "opm":
        response = point_response(
            config,
            excitation_nm=nm,
            emission_nm=nm,
            scan_step_um=p["scan_step_um"],
            projection=projection,
        )
    else:
        response = cartesian_point_response(
            config, nm, z_step_um=2 * p["pixel_size_um"], projection=projection
        )
    kernel = xp.asarray(prepare_rlgc_kernel(response))
    assert all(n % 2 for n in kernel.shape)
    assert xp.argmax(kernel) == kernel.size // 2


@pytest.fixture(scope="module")
def point_geometry(lab_scene, simulation_parameters):
    """Share the noiseless window geometry across scan steps at each wavelength."""

    @cache
    def geometry(nm):
        return point_response_geometry(
            lab_scene.centers_xyz_um, simulation_parameters, nm
        )

    return geometry


@pytest.mark.parametrize(
    "scene_roi", [("points", (0, 0, 0))], indirect=True, ids=["points"]
)
@pytest.mark.parametrize(
    "optical_settings, scan_factor",
    [
        pytest.param((0.4, "uniform", 488), 1, id="0.4um-488nm"),
        pytest.param((0.4, "uniform", 488), 4, id="0.4um-488nm-4x"),
        pytest.param((0.8, "uniform", 488), 2, id="0.8um-488nm-2x"),
        pytest.param((0.8, "uniform", 488), 8, id="0.8um-488nm-8x"),
        pytest.param((1.2, "uniform", 488), 3, id="1.2um-488nm-3x"),
        pytest.param((1.2, "uniform", 488), 12, id="1.2um-488nm-12x"),
        pytest.param((0.1, "uniform", 488), 1, id="0.1um-488nm"),
    ],
    indirect=["optical_settings"],
    scope="session",
)
@pytest.mark.parametrize("exposure_ms", [10.0], indirect=True, ids=["10ms"])
def test_point_mtf(
    camera_volume,
    point_geometry,
    camera_calibration,
    optical_settings,
    scan_factor,
    simulation_parameters,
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

    # RLGC blurs on the reconstruction grid and samples only the acquired planes.
    psf = prepare_rlgc_kernel(
        point_response(
            simulation_parameters,
            excitation_nm=nm,
            emission_nm=nm,
            scan_step_um=reconstruction_step,
        )
    )
    restored = rlgc(
        instrument,
        psf,
        read_noise=camera.read_noise_e,
        scan_upsample_factor=scan_factor,
        boundary="zero",
    )
    planes = (instrument.shape[0] - 1) * scan_factor + 1
    assert restored.shape == (planes, *instrument.shape[1:])

    volumes = (
        ("instrument", instrument, (step, pitch, pitch)),
        ("rlgc", restored, (reconstruction_step, pitch, pitch)),
    )
    grids = [(volume.shape, spacing) for _, volume, spacing in volumes]
    paired_windows = isolated_point_windows(*point_geometry(nm), grids)
    measurements = {}
    for (name, volume, spacing), windows in zip(volumes, paired_windows, strict=True):
        assert len(windows) > 1
        mtf = mean_point_mtf(volume, windows)
        assert xp.isfinite(mtf).all()
        measurements[name] = mtf50_areas(mtf, spacing)
        for axis, (_, _, half) in mtf_profiles(mtf, spacing).items():
            assert half is not None, f"{name} {axis} has no measured MTF50 crossing"
            measurements[name][axis] = half

    for metric in ("x", "row", "scan", "xy", "xz", "yz"):
        assert measurements["rlgc"][metric] > measurements["instrument"][metric], metric
