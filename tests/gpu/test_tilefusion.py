"""Registration channel selection before overlap reads."""

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("cupy_gpu")]


def test_zero_registration_channel_is_excluded_before_patch_reads(
    tile_fusion, monkeypatch
):
    """Reject absent channels before scheduling any actual overlap reads."""
    fusion = tile_fusion(
        [np.ones((1, 4, 4, 4), np.uint16), np.zeros((1, 4, 4, 4), np.uint16)],
        [(0, 0, 0), (0, 0, 2)],
        threshold=0,
        max_registration_shift_zyx=(2, 2, 2),
    )
    assert fusion._tile_channel_nonzero == {(0, 0): True, (1, 0): False}
    reads = []
    read = fusion._read_registration_patch

    def observe_read(*args, **kwargs):
        """Record patch requests while executing the unchanged reader."""
        reads.append(args)
        return read(*args, **kwargs)

    monkeypatch.setattr(fusion, "_read_registration_patch", observe_read)
    fusion.refine_tile_positions_with_cross_correlation(ch_idx=0)
    assert reads == []
    assert fusion.pairwise_metrics == {}
