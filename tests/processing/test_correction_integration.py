"""Check the production correction options on saved camera calibration series."""

from dataclasses import replace
from itertools import product, repeat
from typing import get_args

import pytest
from tests.fixtures.optics import PROFILES

from opm_processing.dataio.position_collection import open_position_collection
from opm_processing.imageprocessing.opmtools import deskew_coverage
from opm_processing.process import (
    flatfield_shape,
    load_acquisition_metadata,
    process,
    write_flatfield,
)
from opm_processing.simulation.backend import to_host, xp
from opm_processing.simulation.camera import ScanMode, digitize
from opm_processing.simulation.saving import camera_events, save_acquisition

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def gain_acquisition(
    tmp_path_factory,
    mode,
    profile,
    illumination_fields,
    camera_calibration,
    camera_gain_profile,
    simulation_parameters,
):
    """Save independent calibration and measurement timepoints at the same brightnesses."""
    directory = tmp_path_factory.mktemp("calibration")
    camera = replace(camera_calibration, detector_gain_x=camera_gain_profile)
    microscope = simulation_parameters["microscope"]
    sizes = {"t": 2, "p": 20, "z": 10, "c": 1}
    events = camera_events(
        [(0, 0, 0)] * sizes["p"],
        [488],
        [10.0] * sizes["t"],
        camera,
        microscope,
        mode=mode,
        scan_step_um=microscope["scan_step_um"],
        planes=sizes["z"],
    )
    levels = xp.linspace(24, 240, sizes["p"])
    field = illumination_fields[profile]
    rng = xp.random.default_rng(0)
    frames = (
        to_host(digitize(levels[event.index["p"]] * field, camera, seed=rng))
        for event in events
    )
    path = save_acquisition(
        directory / "calibration.ome.zarr",
        frames,
        events=events,
        index_sizes=sizes,
        acquisition_order=tuple(sizes),
        pixel_size_um=microscope["pixel_size_um"],
        acquisition_metadata={"acq_config": {"opm_mode": mode}},
    )
    acquisition = load_acquisition_metadata(path)
    shape = flatfield_shape(acquisition)
    write_flatfield(
        directory / "calibration_flatfield.ome.tif",
        repeat(to_host(field), shape[0]),
        acquisition.pixel_size_um,
        shape=shape,
    )
    return acquisition, levels.mean()


@pytest.mark.parametrize(
    "flatfield_correction, estimate_detector_gain",
    [
        pytest.param(False, False, id="camera"),
        pytest.param(True, False, id="camera-illumination"),
        pytest.param(False, True, id="camera-illumination-gain"),
    ],
)
@pytest.mark.parametrize(
    "mode, profile", list(product(get_args(ScanMode), PROFILES)), scope="module"
)
def test_process_corrections(
    gain_acquisition,
    profile,
    illumination_fields,
    camera_gain_profile,
    flatfield_correction,
    estimate_detector_gain,
    tmp_path,
):
    """Check each column of timepoint one against the effects left uncorrected."""
    acquisition, expected = gain_acquisition
    # Gain estimation uses timepoint zero and enables illumination correction.
    process(
        acquisition.path,
        output=tmp_path,
        flatfield_correction=flatfield_correction,
        estimate_detector_gain=estimate_detector_gain,
        time_range=(1, 2),
        max_projection=False,
        save_float32=True,
    )
    if not estimate_detector_gain:
        expected = expected * camera_gain_profile
        if not flatfield_correction:
            expected = expected * illumination_fields[profile][0]

    output = open_position_collection(tmp_path / "calibration_deskewed.ome.zarr")
    assert len(output.arrays) == acquisition.tile_count
    pitch, step = acquisition.pixel_size_um, acquisition.scan_axis_step_um
    coverage = deskew_coverage(
        acquisition.shape[-3:],
        output.shape[-3:],
        acquisition.angle_deg,
        step,
        pitch,
        downsample_factor=2,
    )
    # Fully sampled voxels have the 30 degree photon-volume scale.
    expected = expected * (2 * pitch / step)
    covered = xp.asarray(coverage) == 1
    columns = []
    for array in output.arrays:
        image = xp.asarray(array[1, 0].read().result())
        columns.append(image[covered].mean(axis=0, dtype=xp.float64))
    xp.testing.assert_allclose(xp.stack(columns).mean(axis=0), expected, rtol=0.01)
