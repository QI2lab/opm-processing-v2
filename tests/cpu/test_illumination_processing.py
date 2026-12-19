"""Flatfield storage and cache validation."""

from pathlib import Path

import numpy as np
import pytest
import tensorstore as ts


@pytest.mark.unit
@pytest.mark.parametrize("channels", [1, 3])
def test_shared_flatfield_round_trips_and_is_reused_at_multiple_depths(
    tmp_path: Path, channels
):
    """The saved shared field is reused unchanged for every stage depth."""
    from opm_processing.process import (
        load_or_estimate_flatfield,
        read_current_flatfield,
        write_flatfield,
    )

    path = tmp_path / "flatfield.ome.tif"
    flatfields = np.linspace(0.5, 1.5, channels * 8 * 12, dtype=np.float32).reshape(
        1, channels, 8, 12
    )
    write_flatfield(path, flatfields, 0.115)
    actual = read_current_flatfield(path, flatfields.shape)
    assert actual is not None
    np.testing.assert_array_equal(actual, flatfields)
    actual = load_or_estimate_flatfield(
        path,
        ts.array(np.zeros((1, 2, channels, 4, 8, 12), dtype=np.uint16)),
        100,
        0.25,
        0.115,
        np.asarray(((10, 20, 30), (0, 20, 30))),
        detector_gain_x=None,
        signal_threshold=None,
        minimum_signal_fraction=0.01,
        signal_mask=None,
    )
    np.testing.assert_array_equal(actual, flatfields)


@pytest.mark.unit
@pytest.mark.parametrize(
    "software,depths",
    [
        ("opm-processing/basicpy-stage-depth-camera-contract-v10", 2),
        ("opm-processing/basicpy-stage-z-max-camera-contract-v12", 1),
        ("opm-processing/basicpy-shared-depth-camera-contract-v13", 1),
        (
            "opm-processing/basicpy-shared-depth-camera-contract-v13; per_mirror_position",
            2,
        ),
    ],
)
def test_obsolete_flatfield_estimators_are_not_reused(tmp_path, software, depths):
    """Refresh depth-specific and maximum-of-depth-fits calibration caches."""
    from tifffile import imwrite

    from opm_processing.process import read_current_flatfield

    path = tmp_path / "old-flatfield.ome.tif"
    imwrite(
        path,
        np.ones((depths, 1, 8, 12), dtype=np.float32),
        photometric="minisblack",
        metadata={"axes": "ZCYX"},
        software=software,
    )
    assert read_current_flatfield(path, (1, 1, 8, 12)) is None
    assert read_current_flatfield(path, (depths, 1, 8, 12)) is None


@pytest.mark.unit
@pytest.mark.parametrize("level", (0, -1, np.nan))
def test_invalid_cached_fields_are_not_reused(tmp_path, level):
    """Reject invalid fields at write time and refresh invalid existing caches."""
    from tifffile import imwrite

    from opm_processing.process import (
        FLATFIELD_SOFTWARE,
        read_current_flatfield,
        write_flatfield,
    )

    path = tmp_path / "invalid.ome.tif"
    field = np.full((1, 1, 5, 7), level, np.float32)
    with pytest.raises(ValueError, match="finite and positive"):
        write_flatfield(path, field, 0.115)
    assert not path.exists()
    imwrite(
        path,
        field,
        photometric="minisblack",
        metadata={"axes": "ZCYX"},
        software=FLATFIELD_SOFTWARE,
    )
    assert read_current_flatfield(path, field.shape) is None
