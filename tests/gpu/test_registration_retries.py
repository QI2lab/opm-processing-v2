"""Real CuPy/cuCIM pair measurements and adaptive registration retries."""

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("cupy_gpu")]


@pytest.mark.unit
@pytest.mark.parametrize("failed_retry", [False, True])
def test_selective_registration_reads_only_target_pair_and_preserves_raw_outliers(
    tile_fusion, aperiodic_registration_object, monkeypatch, failed_retry
):
    """Read selected pairs while preserving raw links outside the selection."""
    specimen = aperiodic_registration_object((1, 16, 16), seed=481)[None].astype(
        np.float32
    )
    source_tiles = [specimen.copy() for _ in range(6)]
    if failed_retry:
        source_tiles[5] = aperiodic_registration_object((1, 16, 16), seed=482)[
            None
        ].astype(np.float32)
    raw = {
        (0, 1): (0, 2, 3, 0.99),
        (3, 4): (0, 1, 2, 0.99),
        (3, 5): (0, 7, 1, 0.8),  # A prior global outlier remains available.
        (4, 5): (0, 8, 8, 0.99),  # This stale target must be replaced or removed.
    }
    fusion = tile_fusion(
        source_tiles,
        [(0, 0, 0)] * 6,
        time_indices=(0, 0, 0, 1, 1, 1),
        downsample_factors=(1, 1, 1),
        ssim_window=3,
        threshold=0.7,
        max_registration_shift_zyx=(0, 8, 8),
    )
    fusion._tile_support_zy = [np.ones((1, 16), np.float32)] * 6
    fusion.pairwise_metrics = raw.copy()
    fusion.optimized_pairwise_metrics = {(0, 1): raw[0, 1], (3, 4): raw[3, 4]}
    fusion._rejected_registration_links = {(0, 2): ((0, 10, 0), (0, 8, 8), 0.6)}
    fusion._registration_pair_sampling = {(0, 1): (1, 2, 2)}
    reads = []
    read_patch = fusion._read_registration_patch

    def read(tile, *args):
        """Record which source tiles are read for a selective retry."""
        reads.append(tile)
        assert tile in (4, 5)
        return read_patch(tile, *args)

    monkeypatch.setattr(fusion, "_read_registration_patch", read)
    fusion.refine_tile_positions_with_cross_correlation(pairs_to_register={(4, 5)})
    assert sorted(reads) == [4, 5]
    assert {
        pair: value for pair, value in fusion.pairwise_metrics.items() if pair != (4, 5)
    } == {pair: value for pair, value in raw.items() if pair != (4, 5)}
    assert fusion._registration_pair_sampling[0, 1] == (1, 2, 2)
    assert fusion._rejected_registration_links[0, 2][2] == 0.6
    if failed_retry:
        assert (4, 5) not in fusion.pairwise_metrics
    else:
        np.testing.assert_allclose(
            fusion.pairwise_metrics[4, 5][:3], (0, 0, 0), atol=1e-6
        )
        assert fusion.pairwise_metrics[4, 5][3] == pytest.approx(1)
