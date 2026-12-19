"""Read deconvolution metadata and pixels from unmodified opm-v2 writer output."""

import numpy as np
import pytest
from yaozarrs import open_group

from opm_processing.dataio.acquisition import (
    ChannelMetadata,
    inspect_acquisition,
    open_acquisition_datastore,
)
from opm_processing.dataio.deconvolution import (
    emission_wavelengths_from_metadata,
    scan_upsample_from_metadata,
)


@pytest.mark.unit
def test_writer_preserves_pixels_and_acquisition_metadata(
    microscope_parameters, opm_v2_acquisition_factory
):
    """Read scan spacing and channel labels directly from the raw acquisition."""
    microscope = microscope_parameters
    pixels = np.arange(17 * 32 * 36, dtype=np.uint16).reshape(1, 1, 1, 17, 32, 36)
    dataset = opm_v2_acquisition_factory(
        pixels,
        channels=(ChannelMetadata(0, "561 + 637", None, 10.0, 10.0),),
        scan_axis_step_um=1.2,
        camera_offset=microscope.camera.offset_adu,
        camera_conversion=microscope.camera.electrons_per_adu,
    )
    attributes = dict(open_group(dataset.path).attrs)
    assert "opm_processing" not in attributes
    assert attributes["opm_v2"]["storage_backend"] == "tensorstore"
    metadata = inspect_acquisition(dataset.path)
    assert not metadata.deconvolution
    assert metadata.channel_names == ("561 + 637",)
    assert scan_upsample_from_metadata(metadata) == 3
    assert emission_wavelengths_from_metadata(metadata) == (0.637,)
    np.testing.assert_array_equal(
        open_acquisition_datastore(metadata).read().result(), dataset.raw_data
    )
    assert dict(open_group(dataset.path).attrs) == attributes
