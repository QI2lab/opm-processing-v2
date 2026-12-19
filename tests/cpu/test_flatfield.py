"""Illumination correction units against known detector response."""

import hashlib

import numpy as np
import pytest
import tensorstore as ts

from opm_processing.imageprocessing.camera import (
    camera_correct,
    illumination_correct,
)
from opm_processing.imageprocessing.flatfield import (
    _flatfield_sample_indices,
    estimate_illuminations,
)


@pytest.mark.unit
def test_flatfield_reuse_requires_matching_detector_gain(tmp_path):
    """Reuse durable calibrated fields only under the same detector response."""
    from opm_processing import process

    gain = np.linspace(0.7, 1.3, 8, dtype=np.float32)
    software = (
        process.FLATFIELD_SOFTWARE
        + "; detector_gain_sha256="
        + hashlib.sha256(gain.tobytes()).hexdigest()
    )
    field = np.ones((1, 1, 4, 8), np.float32)
    path = tmp_path / "illumination.ome.tif"
    process.write_flatfield(path, field, 0.115, software=software)
    raw = ts.array(np.full((1, 1, 1, 3, 4, 8), 110, np.uint16))
    actual = process.load_or_estimate_flatfield(
        path,
        raw,
        100,
        0.24,
        0.115,
        np.zeros((1, 3)),
        detector_gain_x=gain,
        signal_threshold=None,
        minimum_signal_fraction=0.01,
        signal_mask=None,
    )
    np.testing.assert_array_equal(actual, field)
    assert process.read_current_flatfield(path, field.shape) is None
    assert (
        process.read_current_flatfield(path, field.shape, software=software + "changed")
        is None
    )


@pytest.mark.unit
def test_stage_z_groups_use_repeated_xy_depth_not_absolute_tilted_z():
    """Repeated XY visits define depth despite coverslip-dependent absolute Z."""
    from opm_processing.imageprocessing.coordinates import stage_z_level_indices

    indices = stage_z_level_indices(
        np.asarray(
            [
                [10.0, 0.0, 0.0],
                [11.0, 1.0, 0.0],
                [12.5, 0.0, 0.0],
                [13.5, 1.0, 0.0],
                [15.0, 0.0, 0.0],
                [16.0, 1.0, 0.0],
            ]
        ),
    )

    np.testing.assert_array_equal(indices, (0, 0, 1, 1, 2, 2))


@pytest.mark.unit
def test_flatfield_tiles_are_evenly_subsampled_within_each_depth():
    """Large depth levels use a bounded, deterministic span of tiles."""
    samples = _flatfield_sample_indices(tuple(range(100)), 12, max_tiles_per_level=8)
    selected = [position for position, _planes in samples]

    assert len(selected) == 8
    assert selected[0] == 0
    assert selected[-1] == 99
    assert len(set(selected)) == 8
    assert set(np.diff(selected)) <= {14, 15}
    assert samples == _flatfield_sample_indices(
        tuple(range(100)), 12, max_tiles_per_level=8
    )
    for _position, planes in samples:
        assert len(planes) == len(set(planes)) == 10
        assert 0 <= min(planes) <= max(planes) < 12


@pytest.mark.unit
def test_signal_selection_excludes_empty_channels_and_positions():
    """The full-volume TPC mask limits each channel before tile subsampling."""
    from opm_processing import process as process_module

    raw = np.full((1, 4, 2, 3, 4, 8), 100, dtype=np.uint16)
    raw[0, 0, 0, :, :, :4] = 130
    raw[0, 2, 0, :, :, :4] = 130
    datastore = ts.array(raw)
    signal_decisions = process_module.build_illumination_signal_decisions(
        datastore,
        np.zeros(4, dtype=np.int64),
        camera_offset=100.0,
        camera_conversion=1.0,
        threshold=20.0,
        min_signal_fraction=0.01,
        detector_gain_x=None,
    )

    assert signal_decisions is not None
    np.testing.assert_array_equal(
        signal_decisions,
        np.asarray([[[1, 0], [0, 0], [1, 0], [0, 0]]], dtype=np.int8),
    )


@pytest.mark.unit
def test_illumination_signal_check_stops_after_32_nonempty_candidates():
    """Dense acquisitions avoid a full-position signal pre-scan."""
    from opm_processing import process as process_module

    raw = np.full((1, 40, 1, 2, 3, 4), 130, dtype=np.uint16)
    decisions = process_module.build_illumination_signal_decisions(
        ts.array(raw),
        np.zeros(40, dtype=np.int64),
        camera_offset=100.0,
        camera_conversion=1.0,
        threshold=20.0,
        min_signal_fraction=0.01,
        detector_gain_x=None,
    )

    assert decisions is not None
    assert np.count_nonzero(decisions == 1) == 32
    assert np.count_nonzero(decisions == -1) == 8
    unchecked_position = int(np.flatnonzero(decisions[0, :, 0] == -1)[0])
    assert not process_module.tile_is_empty(
        decisions,
        0,
        unchecked_position,
        0,
        np.full((2, 3, 4), 30.0, dtype=np.float32),
        20.0,
        0.01,
    )
    assert decisions[0, unchecked_position, 0] == 1

    mirror_decisions = process_module.build_illumination_signal_decisions(
        ts.array(raw),
        np.zeros(40, dtype=np.int64),
        100,
        1,
        20,
        0.01,
        detector_gain_x=None,
        per_mirror_position=True,
    )
    np.testing.assert_array_equal(mirror_decisions, np.ones(raw.shape[:3], np.int8))


@pytest.mark.unit
def test_disabled_empty_check_does_not_prescan_tiles():
    """Observe actual TensorStore reads and require none when filtering is disabled."""
    from opm_processing.process import build_illumination_signal_decisions

    source = ts.array(np.full((1, 2, 3, 4, 5, 6), 100, np.uint16))
    reads = []

    def observe_read(domain, array, _parameters):
        """Serve real source pixels while recording upstream storage requests."""
        reads.append(domain)
        array[...] = source[domain].read().result()

    datastore = ts.virtual_chunked(observe_read, dtype=source.dtype, shape=source.shape)
    assert (
        build_illumination_signal_decisions(
            datastore, np.zeros(2, np.int64), 100, 1, None, 0.01, detector_gain_x=None
        )
        is None
    )
    assert reads == []


@pytest.mark.unit
def test_processing_contract_uses_uint16_raw_float32_intermediates_and_final_cast(
    camera_gain_profile,
):
    """Camera, nonlinear gain, illumination, and output boundaries are explicit."""
    from opm_processing.process import format_processed_output

    raw = np.full((2, 3, 1900), 110, dtype=np.uint16)
    camera_corrected = camera_correct(
        raw,
        100.0,
        1.0,
        detector_gain_x=camera_gain_profile,
    )
    assert camera_corrected.dtype == np.float32
    np.testing.assert_allclose(
        camera_corrected[..., 100], 10.0 / camera_gain_profile[100]
    )
    np.testing.assert_allclose(
        camera_corrected[..., 1079],
        10.0 / camera_gain_profile[1079],
    )

    illumination = np.full((3, 1900), 2.0, dtype=np.float32)
    corrected = illumination_correct(camera_corrected, illumination)
    assert corrected.dtype == np.float32
    np.testing.assert_allclose(corrected, camera_corrected / 2)
    boundary = np.array([-1, 0, 0.24, 5.9, 65535, 70000], dtype=np.float32)
    integers = format_processed_output(boundary, False)
    assert integers.dtype == np.uint16
    np.testing.assert_array_equal(integers, [0, 0, 0, 5, 65535, 65535])
    floats = format_processed_output(boundary, True)
    assert floats.dtype == np.float32
    np.testing.assert_array_equal(floats, boundary)


@pytest.mark.unit
@pytest.mark.parametrize("selected", (False, True), ids=("excluded", "one-image"))
def test_empty_or_insufficient_samples_are_handled_before_fitting(
    selected, camera_calibration
):
    """Explicitly excluded channels use unity. One noisy exposure cannot constrain a fit."""
    from tests.simulation.camera import digitize

    raw = digitize(np.full((1, 1, 1, 1, 32, 48), 2000), camera_calibration)
    args = (raw, camera_calibration.offset_adu, camera_calibration.electrons_per_adu)
    mask = np.full((1, 1, 1), selected)
    if not selected:
        np.testing.assert_array_equal(
            estimate_illuminations(*args, signal_mask=mask), np.ones((1, 32, 48))
        )
    else:
        with pytest.raises(ValueError, match="at least two nonempty"):
            estimate_illuminations(*args, signal_mask=mask)


@pytest.mark.unit
@pytest.mark.parametrize(
    "option,value",
    [
        ("camera_conversion", 0),
        ("camera_offset", np.nan),
        ("stage_positions_zxy", np.zeros((2, 3))),
        ("signal_mask", np.ones((1, 1, 2))),
    ],
)
def test_invalid_illumination_calibration_is_rejected(option, value):
    """Reject inconsistent acquisition metadata before loading samples or fitting."""
    options = {"camera_offset": 100, "camera_conversion": 1, option: value}
    with pytest.raises(ValueError):
        estimate_illuminations(np.full((1, 1, 1, 3, 5, 7), 120, np.uint16), **options)
